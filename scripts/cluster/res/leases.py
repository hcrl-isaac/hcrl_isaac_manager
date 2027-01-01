"""Card leases: who holds which GPU, kept alive by its holder's activity on the card and released when it stops.

Reservations give one holder priority on cards (named ones, or N of a pool) from an ETA: others may lease the cards
meanwhile, and those leases yield (move to the priority holder) when it claims them. A reservation ends at its time
box, or once its holder has claimed under it and holds none of its cards any more (the prioritized run is done).

A CPU lease (`pls run --cpus N`) holds cores of an ssh box and no card: its card is ``<host>:cpu``, it never blocks
a card claim nor yields to a reservation, and it ends with its run (checked on the box), not by idling.
"""

from __future__ import annotations

import errno
import fcntl
import getpass
import json
import os
import sys
import time
import uuid
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from probe import HELD_UTIL, Card, Report

# One store per OS user and machine; flock needs a local filesystem (an NFS home may not honour it).
STORE = Path.home() / ".local" / "state" / "hcrl_res" / "leases.json"
# Beside the leases, in its own file, so a res that predates reservations still reads the lease store.
RESERVATIONS = "reservations.json"
LOCK_WAIT_S = 10
CPU_KEY = "cpu:"  # key prefix of a CPU lease (cpu:<host>:<id>); no card key starts with it
CPU_START_S = 3600  # a CPU lease whose run never recorded a stage is released after this long
# Defaults for compute.toml's [leases] grace_min / idle_min. 30 min covers the ~15 min stall watchdog plus a
# relaunch and Kit boot, so a crashed run's relaunch keeps its card; a design choice, not a measurement.
GRACE_MIN = 30
IDLE_MIN = 30


def lapses_in(lease: Lease, windows: dict[str, float], now: float | None = None) -> float | None:
    """Seconds until an idle lease lapses (``release_idle``'s rule), or None while it is not idle."""
    if not lease.idle_since or lease.cpus:
        return None
    window = windows["idle_min" if lease.last_active else "grace_min"] * 60
    return max(0.0, lease.idle_since + window - (time.time() if now is None else now))


class LeaseStoreError(Exception):
    """The lease store could not be read or locked; callers must not act on an empty lease list."""


@dataclass
class Lease:
    """A claim on one card.

    Args:
        id: Short lease id.
        key: Unique card key (uuid, or host:job:index when the card has none).
        card: Card shown to people, `host:gpu` (plus `job` on SLURM).
        report: Probe report the card was seen in (pool, host or SLURM login group).
        holder: Who holds it (project, or project/thread).
        owner: OS user whose processes count as the holder's ("" = cannot attribute, e.g. Ray).
        job: SLURM job id of the card's allocation ("" elsewhere).
        note: What it is for.
        created: Unix time of the claim.
        last_active: Last time the holder's activity was seen on the card (0 = never).
        idle_since: First idle observation since the last activity (0 = not idle).
        expires: Hard end for time-boxed leases (0 = none).
        conflict: The card's processes belong to someone else.
        missing_since: First probe that no longer listed the card (0 = listed).
        run: The run the lease covers (W&B id, job.step, ...), when known.
        previous: Holder the lease came from (transfer) or the run was adopted from.
        yield_to: Id of the reservation this lease gives way to ("" = none).
        stage: Stage dir of the detached `pls run` holding the card, which `pls run --stop` stops ("" = none); a
            CPU lease records it for attached runs too, since its run's end on the box is what releases it.
        stages: Stage dirs of every detached `pls run` started on the lease, oldest first (``stage`` is the newest);
            `pls run --stop` stops them all.
        cpus: Cores a CPU-only run holds (``pls run --cpus``; 0 for a card lease).
        cores: The box's cores that run is pinned to, as a taskset list (e.g. ``40-63``).
        batch_pid: Local process of the `pls run --jobs` batch working through the lease (0 = none).
        runner_pid: Local `pls run` process whose run is on the lease's card (0 = none): a card reads free while that
            run stages and boots, so this, not the card, says the lease is in use.
        shared: Claimed with ``--share`` on a card other processes use: theirs are no conflict, and only the
            holder's own processes keep the lease alive.
        neighbors: PIDs on a shared card at the claim: another holder's run under the same login is no activity.
        open: The holder lets other holders ``--share`` the card beside its runs (``pls res open``); each of them
            takes a lease of its own there.
        joined: Local `pls run` processes that run on the lease beside the one that claimed it (``--share`` on the
            holder's own card); the lease stays held while any of them lives.
        recorder: The lease runs a recorder (``video_recorder.py``/``video_logger.py``); only these share a card
            with ``--share-recorders``.
    """

    id: str
    key: str
    card: str
    report: str
    holder: str
    owner: str = ""
    job: str = ""
    note: str = ""
    created: float = field(default_factory=time.time)
    last_active: float = 0.0
    idle_since: float = 0.0
    expires: float = 0.0
    conflict: bool = False
    missing_since: float = 0.0
    run: str = ""
    previous: str = ""
    yield_to: str = ""
    stage: str = ""
    cpus: int = 0
    cores: str = ""
    stages: list[str] = field(default_factory=list)
    batch_pid: int = 0
    runner_pid: int = 0
    shared: bool = False
    neighbors: list[str] = field(default_factory=list)
    open: bool = False
    joined: list[int] = field(default_factory=list)
    recorder: bool = False


def by_card(leases: list[Lease]) -> dict[str, Lease]:
    """Each leased card's deciding lease: one not open to sharing when there is one, so a card is open only if all are."""
    out: dict[str, Lease] = {}
    for lease in leases:
        if lease.key not in out or out[lease.key].open:
            out[lease.key] = lease
    return out


def is_cpu(lease: Lease) -> bool:
    """True for a CPU lease: cores of a box, no card."""
    return lease.key.startswith(CPU_KEY)


def batch_live(lease: Lease) -> bool:
    """True while the lease's `pls run --jobs` batch runs; a killed batch's pid, even reused, does not count."""
    if not lease.batch_pid:
        return False
    try:
        argv = Path(f"/proc/{lease.batch_pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(a == b"--jobs" or a.startswith(b"--jobs=") for a in argv)


def pls_run_live(pid: int) -> bool:
    """True while ``pid`` is a live `pls run`; a dead or reused pid does not count."""
    if not pid:
        return False
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(a.endswith(b"evaluate.py") for a in argv)


def runner_live(lease: Lease) -> bool:
    """True while the `pls run` that started a run on the lease is alive."""
    return pls_run_live(lease.runner_pid)


def joiners_live(lease: Lease, but: int = 0) -> list[int]:
    """The live `pls run` processes that joined the lease, other than ``but``."""
    return [p for p in lease.joined if p != but and pls_run_live(p)]


def in_use(lease: Lease) -> bool:
    """True when a run may be on the lease: a live `pls run` or batch, or a detached run's recorded stage."""
    return runner_live(lease) or batch_live(lease) or bool(lease.stage or lease.stages) or bool(joiners_live(lease))


def card_occupied(lease: Lease, card: Card, alive: Collection[str], guests: Collection[Lease] = ()) -> bool:
    """True while the leased card is not free for the holder's next run: one runs, stages, boots or has yet to drain.

    Args:
        lease: The holder's lease.
        card: Its card, as just probed.
        alive: Ids of leases whose detached run still runs; a recorded stage alone may be a finished run's.
        guests: Other holders' leases on the card, which the holder opened to them: their processes do not count.
    """
    if lease.id in alive or runner_live(lease) or joiners_live(lease):
        return True
    if batch_live(lease) and lease.batch_pid != os.getppid():  # a batch's own job is not in its own way
        return True
    if lease.shared and card.state in ("busy", "held") and not card.unusable:  # the card's other users do not count
        return bool(_activity(lease, card))
    if guests and card.procs and card.state in ("busy", "held") and not card.unusable:
        # one login may run both: a process on the card before every guest came is the holder's, a later one a guest's
        return any(p.user == lease.owner and all(str(p.pid) in g.neighbors for g in guests) for p in card.procs)
    return card.state != "free"


@dataclass
class Reservation:
    """Priority on cards for one holder, from an ETA window until its time box.

    Args:
        id: Short reservation id.
        holder: Who has priority (project, or project/thread).
        keys: Comma-separated card keys of the named cards ("" for a pool reservation).
        cards: The named cards as people read them (``host:gpu``, comma-separated).
        pool: Pool-name prefix of a pool reservation ("" for named cards).
        count: Cards the holder needs in the pool (pool reservations).
        eta_lo: Earliest the holder needs the cards (Unix time).
        eta_hi: Latest the holder expects to need them.
        expires: Hard end of the priority (Unix time).
        note: What it is for (and who granted it).
        created: Unix time of the reservation.
        used: The holder has claimed cards under it; holding none of them again ends it.
    """

    id: str
    holder: str
    keys: str = ""
    cards: str = ""
    pool: str = ""
    count: int = 0
    eta_lo: float = 0.0
    eta_hi: float = 0.0
    expires: float = 0.0
    note: str = ""
    created: float = field(default_factory=time.time)
    used: bool = False

    def scope(self) -> str:
        return f"{self.count} of {self.pool}" if self.pool else self.cards


def report_pools(label: str) -> set[str]:
    """The pool names behind a report label: ``pool/host``, or ``site (pool, pool)`` for a SLURM login."""
    if "(" in label:
        return {name.strip() for name in label.split("(", 1)[1].split(")", 1)[0].split(",")}
    return {label.split("/", 1)[0]}


def covers(res: Reservation, key: str, report_label: str) -> bool:
    """True if the reservation covers the card ``key``, seen in the report ``report_label``; never a CPU lease."""
    if key.startswith(CPU_KEY):
        return False
    if res.pool:
        return any(name.startswith(res.pool) for name in report_pools(report_label))
    return key in res.keys.split(",")


def covering(reservations: list[Reservation], key: str, report_label: str) -> Reservation | None:
    """The reservation covering a card (the soonest needed if several do)."""
    hits = [r for r in reservations if covers(r, key, report_label)]
    return min(hits, key=lambda r: r.eta_lo) if hits else None


def parse_eta(text: str, now: float | None = None) -> tuple[float, float]:
    """``now``, ``30m`` or ``10m-60m`` as an absolute (earliest, latest) window; durations as parse_duration reads.

    Args:
        text: The ETA from now.
        now: Current Unix time (tests inject it).

    Returns:
        (earliest, latest) Unix times; raises ValueError for anything else.
    """
    now = time.time() if now is None else now
    if text == "now":
        return now, now
    lo, _, hi = text.partition("-")
    lo_s, hi_s = parse_duration(lo), parse_duration(hi or lo)
    if hi_s < lo_s:
        raise ValueError(f"ETA window ends before it starts: {text}")
    return now + lo_s, now + hi_s


def eta_text(res: Reservation, now: float | None = None) -> str:
    """When the holder needs the cards, from now: ``now``, ``in 25m`` or ``in 10-60m``."""
    now = time.time() if now is None else now
    lo, hi = max(0, round((res.eta_lo - now) / 60)), max(0, round((res.eta_hi - now) / 60))
    if hi == 0:
        return "now"
    return f"in {lo}m" if lo == hi else f"in {lo}-{hi}m"


def mark_yields(res: Reservation, leases: list[Lease]) -> list[Lease]:
    """Mark other holders' leases on the reservation's cards as yielding to it; return every yielding lease."""
    out = []
    for lease in leases:
        if lease.holder != res.holder and covers(res, lease.key, lease.report):
            lease.yield_to = lease.yield_to or res.id
            if lease.yield_to == res.id:
                out.append(lease)
    return out


def settle(
    reservations: list[Reservation], leases: list[Lease], now: float | None = None
) -> list[tuple[Reservation, str]]:
    """End reservations past their time box, or used ones whose holder holds none of their cards; their leases stop
    yielding.

    Args:
        reservations: Reservations from locked_state(), changed in place.
        leases: The current leases, whose yield marks are cleared for ended reservations.
        now: Current Unix time (tests inject it).

    Returns:
        The ended reservations with the reason for each.
    """
    now = time.time() if now is None else now
    ended = []
    for res in list(reservations):
        if now >= res.expires:
            ended.append((res, "time box ended"))
        elif res.used and not any(x.holder == res.holder and covers(res, x.key, x.report) for x in leases):
            ended.append((res, "its holder used the cards and released them"))
    for res, _ in ended:
        reservations.remove(res)
        for lease in leases:
            if lease.yield_to == res.id:
                lease.yield_to = ""
    return ended


def my_logins(pools: list) -> set[str]:
    """This user's logins: this machine's and every pool's."""
    return {getpass.getuser(), *(str(p.settings["user"]) for p in pools if p.settings.get("user"))}


def check_holder(holder: str, pools: list) -> None:
    """Exit when ``holder`` is a login (this machine's, or a pool's) rather than a holder name."""
    logins = my_logins(pools)
    if holder.strip().lower() in {x.lower() for x in logins}:
        sys.exit(f"[res] --holder {holder!r} is a login: name the project (or project/thread) that holds the card")


def card_key(card: Card) -> str:
    """Unique key of a card: its uuid, or host:job:index (SLURM jobs on one node can share an index)."""
    return card.uuid or f"{card.host}:{card.job}:{card.index}"


def card_label(card: Card) -> str:
    """`host:gpu` for people, with the SLURM job when there is one."""
    return f"{card.host}:{card.index}" + (f" (job {card.job})" if card.job else "")


_TYPES = {"str": str, "float": (int, float), "bool": bool, "int": int, "list[str]": list, "list[int]": list}


def _lease(d: dict, cls: type = Lease) -> Lease:
    """Lease (or ``cls``) from stored data; unknown fields are ignored, wrong types raise TypeError."""
    values = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        val, want = d[f.name], _TYPES[f.type]
        if not isinstance(val, want) or (f.type == "float" and isinstance(val, bool)):
            raise TypeError(f"{f.name} has type {type(val).__name__}")
        if f.type == "list[str]" and not all(isinstance(x, str) for x in val):
            raise TypeError(f"{f.name} holds a non-string")
        if f.type == "list[int]" and not all(isinstance(x, int) and not isinstance(x, bool) for x in val):
            raise TypeError(f"{f.name} holds a non-integer")
        values[f.name] = val
    return cls(**values)


def _load(path: Path, cls: type = Lease) -> list:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, list) or not all(isinstance(d, dict) for d in data):
            raise TypeError("not a list of leases")
        return [_lease(d, cls) for d in data]
    except (ValueError, TypeError) as exc:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        aside = path.with_name(f"{path.name}.corrupt-{time.time_ns()}")
        path.rename(aside)
        raise LeaseStoreError(f"lease store was unreadable ({exc}); moved to {aside}") from exc


@contextmanager
def locked_store() -> Iterator[list[Lease]]:
    """Yield the lease list under an exclusive lock; write it back only if the block changed it and finished.

    Raises LeaseStoreError when the lock is not free within LOCK_WAIT_S or the store cannot be read or written.
    """
    with locked_state() as (leases, _):
        yield leases


def _write(path: Path, rows: list) -> None:
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=1))
        tmp.replace(path)
    except OSError as exc:
        raise LeaseStoreError(f"cannot write the lease store ({exc})") from exc


@contextmanager
def locked_state() -> Iterator[tuple[list[Lease], list[Reservation]]]:
    """Yield the leases and the reservations under the store's lock; each is written back only if changed."""
    try:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        lock = open(STORE.with_suffix(".lock"), "w")  # noqa: SIM115 - closed by the with below
    except OSError as exc:
        raise LeaseStoreError(f"cannot open the lease store ({exc})") from exc
    with lock:
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES) or time.monotonic() > deadline:
                    raise LeaseStoreError(f"lease store is locked by another res call ({exc})") from exc
                time.sleep(0.1)
        rpath = STORE.with_name(RESERVATIONS)
        try:
            leases, reservations = _load(STORE), _load(rpath, Reservation)
        except OSError as exc:
            raise LeaseStoreError(f"cannot read the lease store ({exc})") from exc
        before = [asdict(x) for x in leases], [asdict(x) for x in reservations]
        yield leases, reservations
        after = [asdict(x) for x in leases], [asdict(x) for x in reservations]
        if after[0] != before[0]:
            _write(STORE, after[0])
        if after[1] != before[1]:
            _write(rpath, after[1])


def _uncertain(reports: list[Report]) -> tuple[set[str], set[tuple[str, str]]]:
    """Reports that listed all their cards, and (report, job) pairs a failed SLURM sub-report left unknown."""
    ok = {r.pool for r in reports if not r.error and not r.partial}
    jobs = set()
    for r in reports:
        if r.error and " job " in r.pool:
            label, _, job = r.pool.rpartition(" job ")
            jobs.add((label, job))
    return ok, jobs


def _site_complete(lease: Lease, reports: list[Report], ok: set[str]) -> bool:
    """True if a lease's out-of-date SLURM label names a site whose reports all listed every card, none failing."""
    if " (" not in lease.report:
        return False
    site = lease.report.split(" (")[0] + " ("
    mine = [r.pool for r in reports if r.pool.startswith(site) and " job " not in r.pool]
    failed = [r.pool for r in reports if r.pool.startswith(site) and " job " in r.pool]
    return bool(mine) and all(m in ok for m in mine) and not failed


def _activity(lease: Lease, card: Card) -> bool | None:
    """True if the holder's activity shows on the card, False if it is idle, None if it cannot be told."""
    if card.state == "unknown":
        return None
    if lease.shared:  # the card's other users keep it busy: only the holder's own processes are its activity
        lease.conflict = False
        return any(p.user == lease.owner and str(p.pid) not in lease.neighbors for p in card.procs)
    if card.procs:
        # only attributable processes can show a conflict; unattributed ones (Ray, "?") are not evidence
        users = {p.user for p in card.procs} - {"?"}
        lease.conflict = bool(lease.owner) and bool(users) and lease.owner not in users
        return not lease.conflict
    lease.conflict = False
    # busy without a listed process: in use but unattributable (Ray). Retained memory with no process and no
    # utilization is a finished run holding VRAM, not work.
    return card.state == "busy" or (card.state == "held" and card.util >= HELD_UTIL)


def keep_cut_runs(released: list[tuple[Lease, str]]) -> None:
    """Hand released SLURM leases' detached runs to the resume table, so `pls run --watch` still resumes a cut one.

    Args:
        released: The released leases with the reason for each, as `reconcile` returns them.
    """
    rows = {}
    for lease, _ in released:
        host, _, gpu = lease.card.split(" ")[0].partition(":")
        profile = lease.report.partition("(")[2].rstrip(")").split(",")[0].strip()
        if not lease.job or not gpu.isdigit() or not profile:
            continue
        card = {"holder": lease.holder, "pool": profile, "host": host, "gpu": int(gpu), "job": lease.job,
                "uuid": lease.key if ":" not in lease.key else "", "report": lease.report}  # fmt: skip
        rows.update({d: card for d in dict.fromkeys([*lease.stages, lease.stage]) if d})
    if not rows:
        return
    table_path = STORE.parent / "replacements.json"  # resume.py's table, under its lock
    with (STORE.parent / "replacements.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        table = json.loads(table_path.read_text()) if table_path.is_file() else {}
        for d, card in rows.items():
            table.setdefault("pending", {}).setdefault(d, card)
        table_path.write_text(json.dumps(table))


def reconcile(
    leases: list[Lease],
    reports: list[Report],
    now: float | None = None,
    grace_min: float = GRACE_MIN,
    idle_min: float = IDLE_MIN,
    alive: Collection[str] = (),
) -> list[tuple[Lease, str]]:
    """Apply one probe to the leases: renew on the holder's activity, release time-boxed, vanished or idle ones.

    Idle time runs from the first idle observation, so a lease is only released after two observations at least
    the window apart (grace before any activity was seen, idle after). Cards that could not be read are left alone.
    CPU leases hold no card, so only their time box applies here; reap_cpu ends them with their run.

    Args:
        leases: Lease list from locked_store(), changed in place.
        reports: Probe results.
        now: Current Unix time (tests inject it).
        grace_min: Window for a lease whose activity was never seen.
        idle_min: Window for a lease that was active.
        alive: Ids of card leases whose detached run still runs on its box; they stay active whatever the card shows
            (as does a lease a live `pls run --jobs` batch works through).

    Returns:
        The released leases with the reason for each.
    """
    now = time.time() if now is None else now
    cards = {card_key(c): c for r in reports for c in r.cards}
    seen_in = {card_key(c): r.pool for r in reports for c in r.cards}
    ok, uncertain_jobs = _uncertain(reports)
    labels = {r.pool for r in reports}
    released = []
    for lease in list(leases):
        card = cards.get(lease.key)
        if lease.expires and now >= lease.expires:
            why = "time box ended"
            if card is not None and card.state in ("busy", "held"):
                run = f" --run {lease.run}" if lease.run else ""
                why += (
                    f"; its run still holds the card: take it back with `pls res claim {lease.card.split(' ')[0]}"
                    f' --adopt{run} --holder "{lease.holder}"`, or extend the box first (`pls res extend`)'
                )
            released.append((lease, why))
            continue
        if is_cpu(lease):
            continue
        if card is None:
            if lease.report not in labels and _site_complete(lease, reports, ok):
                lease.report = next(r for r in sorted(ok) if r.startswith(lease.report.split(" (")[0] + " ("))
            if lease.report in ok and (lease.report, lease.job) not in uncertain_jobs:
                # like idle: gone on two complete probes at least the idle window apart
                if not lease.missing_since:
                    lease.missing_since = now
                elif now - lease.missing_since >= idle_min * 60:
                    released.append((lease, "card no longer exists"))
            continue
        if lease.job and card.job and lease.job != card.job:
            # a card keeps its UUID across jobs: another job holding it means the lease's job, and its run, ended
            released.append((lease, f"job {lease.job} ended (the card is job {card.job}'s now)"))
            continue
        lease.missing_since = 0.0
        lease.report = seen_in[lease.key]  # a label from before reports were split by partition follows its card
        active = _activity(lease, card)
        if lease.id in alive or batch_live(lease):  # a CPU-bound run, or a batch waiting to launch, idles its card
            active = True
        if active is None:
            continue
        if active:
            lease.last_active, lease.idle_since = now, 0.0
            continue
        if not lease.idle_since:
            lease.idle_since = now
            continue
        window = (idle_min if lease.last_active else grace_min) * 60
        if now - lease.idle_since >= window:
            what = "idle" if lease.last_active else "unused"
            released.append((lease, f"{what} for {int((now - lease.idle_since) // 60)} min"))
    for lease, _ in released:
        leases.remove(lease)
    return released


def new_lease(
    card: Card,
    report: Report,
    holder: str,
    note: str,
    for_s: float,
    run: str = "",
    previous: str = "",
    shared: bool = False,
) -> Lease:
    """Lease on a card, held by `holder` (attributed to the report's OS user); a card already in use (adopted) starts
    active, so its run renews the lease and its end releases it. A shared lease starts unused: the card's use is
    someone else's."""
    now = time.time()
    return Lease(
        id=uuid.uuid4().hex[:6],
        key=card_key(card),
        card=card_label(card),
        report=report.pool,
        holder=holder,
        owner=report.owner,
        job=card.job,
        note=note,
        created=now,
        expires=now + for_s if for_s else 0.0,
        last_active=now if card.state in ("busy", "held") and not shared else 0.0,
        run=run,
        previous=previous,
        shared=shared,
        neighbors=[str(p.pid) for p in card.procs] if shared else [],
    )


def new_cpu_lease(
    report: str, host: str, owner: str, holder: str, note: str, cpus: int, cores: str, run: str = ""
) -> Lease:
    """Lease on ``cpus`` cores of an ssh box (``cores``, a taskset list), for a run that needs no card.

    Args:
        report: The box's report label, ``<pool>/<host>``.
        host: The box.
        owner: The ssh user the run runs as.
        holder: Who holds it (project, or project/thread).
        note: What it is for.
        cpus: How many cores.
        cores: Which cores.
        run: The run the lease covers, when known.
    """
    lease_id = uuid.uuid4().hex[:6]
    now = time.time()
    return Lease(
        id=lease_id,
        key=f"{CPU_KEY}{host}:{lease_id}",
        card=f"{host}:cpu",
        report=report,
        holder=holder,
        owner=owner,
        note=note,
        created=now,
        last_active=now,
        run=run,
        cpus=cpus,
        cores=cores,
    )


def reap_cpu(leases: list[Lease], report: str, ended: set[str], now: float | None = None) -> list[tuple[Lease, str]]:
    """Release the CPU leases of one box whose run ended there, or that never recorded a stage within CPU_START_S.

    Args:
        leases: Lease list from locked_store(), changed in place.
        report: The box's report label, ``<pool>/<host>``.
        ended: Stage dirs on the box whose run is gone (probe.box_cpu_state).
        now: Current Unix time (tests inject it).

    Returns:
        The released leases with the reason for each.
    """
    now = time.time() if now is None else now
    released = []
    for lease in list(leases):
        if not is_cpu(lease) or lease.report != report:
            continue
        if lease.stage in ended:
            released.append((lease, "its run ended"))
        elif not lease.stage and now - lease.created >= CPU_START_S:
            released.append((lease, f"no run started in {CPU_START_S // 60} min"))
    for lease, _ in released:
        leases.remove(lease)
    return released


def parse_cores(text: str) -> set[int]:
    """Core numbers of a taskset list like ``0-3,8``."""
    out: set[int] = set()
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def format_cores(cores: list[int]) -> str:
    """Sorted core numbers as a taskset list (``[0, 1, 2, 8]`` -> ``0-2,8``)."""
    runs: list[list[int]] = []
    for c in sorted(cores):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in runs)


def pick_cores(nproc: int, count: int, pinned: set[int]) -> str:
    """``count`` of a box's ``nproc`` cores as a taskset list: the highest-numbered ones no other CPU run is pinned
    to, else (too few left) the last ``count``."""
    free = [c for c in range(nproc - 1, -1, -1) if c not in pinned]
    chosen = free[:count] if len(free) >= count else list(range(nproc - count, nproc))
    return format_cores(chosen)


def cpu_budget(setting: object, nproc: int) -> int:
    """Cores one user's CPU runs may hold on a box at once: the pool's ``cpu_budget``, else half of ``nproc``.

    Raises:
        ValueError: when the setting is not a positive integer.
    """
    if setting is None:
        return max(1, nproc // 2)
    if isinstance(setting, bool) or not isinstance(setting, int) or setting < 1:
        raise ValueError(f"cpu_budget must be a positive number of cores, not {setting!r}")
    return setting


def parse_duration(text: str) -> float:
    """Parse a positive `90s`, `30m`, `2h`, `1d` (bare numbers are minutes) into seconds.

    Args:
        text: The duration.

    Returns:
        Seconds; raises ValueError for anything else.
    """
    unit = {"s": 1, "m": 60, "h": 3600, "d": 86400}.get(text[-1:])
    seconds = float(text[:-1]) * unit if unit else float(text) * 60
    if seconds <= 0:
        raise ValueError(f"duration must be positive: {text}")
    return seconds
