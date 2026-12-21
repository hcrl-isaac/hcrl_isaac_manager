"""Resume a detached SLURM train run its hold's end cut short (walltime, node failure, preemption).

The run's watch calls :func:`after_cut` once the run stops logging. When sacct says the hold ended under it, the
cut hold gets one replacement hold (queued by the first of its runs to notice), and each cut run relaunches on the
same card of the new node from its newest W&B checkpoint, with its recorded launch, code and remaining budget, as
`pls run --move` relaunches. A run stopped on purpose, finished, or crashed on a live hold is never resumed.
"""

from __future__ import annotations

import fcntl
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import evaluate as ev
import leases as ls
import move
import notify
import res
from probe import MASTER_OPTS, SSH_OPTS, label_profiles
from sshslot import SSH

CUT_STATES = ("TIMEOUT", "NODE_FAIL", "PREEMPTED")  # sacct states a hold ends in without anyone asking
MAX_RESUMES = 3  # per run chain, so a run its node keeps killing cannot loop
PENDING_NOTE_S = 6 * 3600  # a replacement hold still queued this long gets one note with its queue reason
POLL_S = 60.0
FREED_POLLS = 5  # polls between looks for a free card on another hold while a replacement queues
VERIFY_S = 2400.0  # a relaunch boots Kit and loads its checkpoint before its first iteration
EVENTS = ls.STORE.parent / "events.jsonl"
REPLACEMENTS = ls.STORE.parent / "replacements.json"
NO_RESUME = "--no-resume"
SUBMITTED = re.compile(r"Submitted sentinel job (\d+)")  # cluster_dev.sh's line for the hold it queued


def event(**row: object) -> None:
    """Append one line to the event log `pls res events` prints."""
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a") as f:
        f.write(json.dumps({"ts": int(time.time()), **row}) + "\n")


@contextmanager
def _locked() -> Iterator[dict]:
    """``holds`` (``<cut job>:<holder>`` -> replacement job id), ``owners`` (``<pool>:<job>`` -> the hold's holder) and
    ``pending`` (stage dir -> card), under a file lock."""
    REPLACEMENTS.parent.mkdir(parents=True, exist_ok=True)
    with (REPLACEMENTS.parent / "replacements.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        table = json.loads(REPLACEMENTS.read_text()) if REPLACEMENTS.is_file() else {}
        table.setdefault("holds", {})
        table.setdefault("owners", {})
        table.setdefault("pending", {})
        table.setdefault("resumed", {})
        table.setdefault("picks", {})
        _key_holds_by_holder(table)
        yield table
        REPLACEMENTS.write_text(json.dumps(table))


def _key_holds_by_holder(table: dict) -> None:
    """Rekey replacement records from the cut job alone to ``<job>:<holder>``, by the holder of its pending rows.

    A record no pending row names is dropped; one several holders' rows name stays bare (unread) and is reported.
    """
    for job in [k for k in table["holds"] if ":" not in k]:
        holders = {str(r.get("holder")) for r in table["pending"].values() if str(r.get("job")) == job}
        if len(holders) == 1:
            table["holds"][f"{job}:{holders.pop()}"] = table["holds"].pop(job)
        elif not holders:
            table["holds"].pop(job)
        else:
            print(f"[resume] replacement {table['holds'][job]} of cut job {job} has runs of {sorted(holders)};"
                  " left unassigned, so each holder's next resume queues its own", file=sys.stderr)  # fmt: skip


def pending_stages(holder: str, pools: list) -> list[tuple[str, ev.Stage]]:
    """``holder``'s cut runs whose resume a watch began and never ended, as (label, stage) for `pls run --watch`."""
    with _locked() as table:
        rows = [(d, r) for d, r in table["pending"].items() if r["holder"] == holder]
    by_name = {p.name: p for p in pools}
    out = []
    for d, r in rows:
        pool = by_name.get(r["pool"]) or next(iter(label_profiles(r.get("report", ""), pools)), None)
        if pool is not None:
            stage = ev.Stage(ev.make_target(pool, r["host"], r["gpu"], r["job"], r["uuid"]))
            stage.dir = d
            out.append((f"resume:{r['job']}", stage))
    return out


RUN_CARD = re.compile(r"res-eval/([^\s/'\"]+?)-gpu(\d+)")  # a SLURM run.sh's per-card Kit cache names its card
RUN_UUID = re.compile(r"CUDA_VISIBLE_DEVICES='?(GPU-[\w-]+)")
RUN_JOB = re.compile(r"another step of job (\d+)")


def adopt(on: str, stage_ids: list[str], holder: str, pools: list, job: str = "") -> list[tuple[str, ev.Stage]]:
    """Put cut runs no watch will resume back in the resume table; returns them as (label, stage) to watch.

    Args:
        on: The SLURM cluster the runs' stages are on.
        stage_ids: Stage dirs, or their last components.
        holder: The caller, whom each run's recorded launch must name.
        job: The hold that cut them; read from each run.sh when empty.
    """
    pool = next((p for p in pools if p.name == on and p.kind == "slurm"), None)
    if pool is None:
        sys.exit(f"[resume] --adopt takes --on <a SLURM cluster>, not {on!r}")
    login = ev.make_target(pool, "login", 0, "-", "-")
    with ls.locked_store() as leases:
        recorded = [d for x in leases for d in (*x.stages, x.stage) if d]
    out = []
    for sid in stage_ids:
        name = sid.rstrip("/").rsplit("/", 1)[-1]
        stage = ev.Stage(login)
        stage.dir = sid.rstrip("/") if sid.startswith("/") else f"{login.scratch}/res-eval/{name}"
        if any(d.rstrip("/").endswith("/" + name) for d in recorded):
            sys.exit(f"[resume] a lease still records stage {name}: `pls run --watch --holder {holder}` watches it")
        argv = json.loads(move.read_stage(stage, "pls_argv.json") or "[]")
        if next((b for a, b in itertools.pairwise(argv) if a == "--holder"), "") != holder:
            sys.exit(f"[resume] stage {name} has no recorded launch by {holder}")
        run_sh = move.read_stage(stage, "run.sh") or ""
        card, uuid = RUN_CARD.search(run_sh), RUN_UUID.search(run_sh)
        cut = job or ((m := RUN_JOB.search(run_sh)) and m[1]) or ""
        if not card or not uuid or not cut:
            missing = "its hold (pass --job)" if card and uuid else "its card in run.sh"
            sys.exit(f"[resume] stage {name}: cannot tell {missing}")
        if (got := move.progress(move.read_stage(stage, "log") or "")) and (
            other := continued_by(login, stage.dir, got[0])
        ):
            _mark_resumed(stage.dir, other)
            sys.exit(f"[resume] stage {name} was already continued: stage {other} loads its W&B run {got[0]}")
        with _locked() as table:
            if done := table["resumed"].get(stage.dir):
                sys.exit(f"[resume] stage {name} was already resumed as {done}")
            pid = int((table["pending"].get(stage.dir) or {}).get("pid") or 0)
            if pid and _alive(pid):
                sys.exit(f"[resume] stage {name} is being resumed by a watch (pid {pid})")
            table["pending"][stage.dir] = {"holder": holder, "pool": pool.name, "host": card[1], "gpu": int(card[2]),
                                           "job": cut, "uuid": uuid[1], "pid": 0}  # fmt: skip
        st = ev.Stage(ev.make_target(pool, card[1], int(card[2]), cut, uuid[1]))
        st.dir = stage.dir
        print(f"[resume] stage {name}: back in the resume table (cut by hold {cut})", file=sys.stderr)
        out.append((f"resume:{cut}", st))
    return out


def cut_runs(holder: str) -> list[tuple[str, dict]]:
    """``holder``'s cut runs in the resume table, as (stage dir, row with its replacement ``hold``), by cut hold."""
    with _locked() as table:
        rows = [(d, {**r, "hold": table["holds"].get(f"{r['job']}:{holder}") or r.get("failed") or ""})
                for d, r in table["pending"].items() if r["holder"] == holder]  # fmt: skip
    return sorted(rows, key=lambda x: str(x[1]["job"]))


BY_HAND = "by hand"  # the resumed record of a run its holder resumed (or gave up) outside a watch


def mark_resumed(stage_ids: list[str], holder: str, new: str = "") -> list[tuple[str, str]]:
    """Record ``holder``'s cut runs as resumed outside a watch, so no watch adopts or relaunches them again.

    Args:
        stage_ids: The cut runs' stage dirs, or (for runs in the resume table) their last components.
        new: The stage that continues them ("" when none does, or it is unknown).

    Returns:
        (cluster, job) of each replacement hold no cut run in the table waits on and no lease runs on yet.
    """
    with ls.locked_state() as (store, _):
        leased = {str(x.job) for x in store}
    with _locked() as table:
        dirs = []
        for sid in stage_ids:
            name = sid.rstrip("/").rsplit("/", 1)[-1]
            full = sid.startswith("/")
            rows = [d for d in table["pending"] if (d == sid.rstrip("/") if full else d.endswith("/" + name))]
            if len(rows) > 1:
                sys.exit(f"[resume] stage {name} names {len(rows)} cut runs ({', '.join(rows)}): pass its full dir")
            if not rows and not full:
                sys.exit(f"[resume] no cut run in the resume table is stage {name}: pass its full stage dir")
            d = rows[0] if rows else sid.rstrip("/")
            if (owner := (table["pending"].get(d) or {}).get("holder", holder)) != holder:
                sys.exit(f"[resume] stage {name} is {owner}'s cut run, not {holder}'s")
            dirs.append(d)
        cut = {}
        for d in dirs:
            table["resumed"][d] = new or BY_HAND
            if row := table["pending"].pop(d, None):
                cut[str(row["job"])] = row["pool"]
            event(kind="resumed_by_hand", stage=d, new_stage=new, holder=holder)
        waiting = {str(r["job"]) for r in table["pending"].values() if r["holder"] == holder}
        unused = []
        for job, pool in cut.items():
            # kept: a sibling run whose watch has not claimed it yet still joins this hold
            rid = table["holds"].get(f"{job}:{holder}")
            if rid and job not in waiting and rid not in leased:
                unused.append((pool, rid))
    return unused


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(stage: ev.Stage, holder: str) -> str:
    """Claim the resume of ``stage``'s run for this watch; "" when claimed, else why another watch has it.

    Two watches on one run (a re-arm beside a live watch) would each relaunch it: the first to claim resumes it, a
    claim whose watch died passes to the next, and a run already relaunched is never relaunched again.
    """
    t = stage.t
    with _locked() as table:
        if done := table["resumed"].get(stage.dir):
            return f"already resumed as {done}"
        row = table["pending"].get(stage.dir) or {}
        pid = int(row.get("pid") or 0)
        if pid and pid != os.getpid() and _alive(pid):
            return f"another watch (pid {pid}) is resuming it"
        table["pending"][stage.dir] = {"holder": holder, "pool": t.pool, "host": t.host, "gpu": t.gpu,
                                       "job": t.job, "uuid": t.uuid, "pid": os.getpid()}  # fmt: skip
    return ""


def _release(stage: ev.Stage) -> None:
    """Drop ``stage``'s pending row once this watch decided it; a row another live watch claimed stays theirs."""
    with _locked() as table:
        row = table["pending"].get(stage.dir) or {}
        pid = int(row.get("pid") or 0)
        left_here = row.get("failed_by") == os.getpid()  # this watch's failed resume stays for the next watch
        if not left_here and (not pid or pid == os.getpid() or not _alive(pid)):
            table["pending"].pop(stage.dir, None)


def _leave_pending(stage: ev.Stage, new_job: str) -> None:
    """Keep ``stage``'s row after its resume failed, unclaimed, so `pls run --watch --holder` adopts the run."""
    with _locked() as table:
        if row := table["pending"].get(stage.dir):
            row.update(pid=0, failed=new_job, failed_by=os.getpid())


def _mark_resumed(old_dir: str, new_dir: str) -> None:
    with _locked() as table:
        table["resumed"][old_dir] = new_dir


def _login(t: ev.Target, cmd: str, timeout: float = 60) -> str:
    """What ``cmd`` prints on the cluster's login node ("" when it fails)."""
    try:
        out = subprocess.run(
            [SSH, *MASTER_OPTS, *SSH_OPTS, t.ssh, cmd], capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return ""
    return out.stdout if out.returncode == 0 else ""


def hold_end(t: ev.Target) -> dict[str, str]:
    """The hold job's sacct record: State, Partition, Timelimit, NodeList (empty when sacct cannot say)."""
    out = _login(t, f"sacct -j {shlex.quote(t.job)} -X -n -P -o State,Partition,Timelimit,NodeList")
    line = next((x for x in out.splitlines() if x.strip()), "")
    keys = ("state", "partition", "timelimit", "nodes")
    vals = line.split("|") + [""] * len(keys)
    rec = dict(zip(keys, vals[: len(keys)], strict=True))
    rec["state"] = rec["state"].split()[0] if rec["state"] else ""  # "CANCELLED by 123" -> CANCELLED
    return rec


def verdict(stage_files: dict[str, str | None], hold_state: str) -> str:
    """``cut`` when the hold's end killed a run still short of its target, else why the run is left alone.

    Args:
        stage_files: The stage's ``status``, ``stop`` and ``pls_argv.json`` contents (None when absent).
        hold_state: The hold job's sacct state.
    """
    if stage_files.get("stop") is not None:
        return "stopped on purpose"
    status = (stage_files.get("status") or "").strip()
    if status == "0":
        return "finished"
    if hold_state not in CUT_STATES:
        return f"not cut (hold {hold_state or 'state unknown'})"
    argv = stage_files.get("pls_argv.json")
    if argv is None:
        return "launched before --move: no recorded launch to resume"
    if NO_RESUME in json.loads(argv):
        return "launched with --no-resume"
    return "cut"


def replacement(t: ev.Target, rec: dict[str, str], holder: str) -> str:
    """The job id of the hold that replaces ``t.job`` for ``holder``: queued here unless their other cut run did."""
    with _locked() as table:
        if (queued := table["holds"].get(f"{t.job}:{holder}")) is not None:
            return queued
        args = ["start", "--no-stage"]
        if rec.get("partition"):
            args += ["--partition", rec["partition"]]
        if rec.get("timelimit"):
            args += ["--time", rec["timelimit"]]
        cmd, env = ev.cluster_dev_cmd(t.pool, "", *args)
        # a hold changes the shared sentinel state, which only the main checkout's cluster_dev.sh may write
        cmd[1] = str(Path(ev.local_workspace()) / "scripts" / "cluster" / "cluster_dev" / "cluster_dev.sh")
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        sys.stderr.write(out.stderr)
        found = SUBMITTED.search(out.stdout + out.stderr)
        if out.returncode != 0 or not found:
            raise SystemExit(f"[resume] could not queue a hold to replace job {t.job} on {t.pool}")
        table["holds"][f"{t.job}:{holder}"] = found[1]
        table["owners"][f"{t.pool}:{found[1]}"] = holder
        event(kind="hold_queued", cut_job=t.job, new_job=found[1], cluster=t.pool, holder=holder, **rec)
        print(f"[resume] queued hold {found[1]} on {t.pool} to replace job {t.job}", file=sys.stderr)
        return found[1]


def own(pool: str, job: str, holder: str, force: bool = False) -> str:
    """Record ``pool``'s hold ``job`` as ``holder``'s; returns the holder it was recorded for before ("" if none).

    Raises:
        SystemExit: Without ``force``, when another holder owns it or (unrecorded) leases cards on it.
    """
    pools = [p for p in res.load_pools() if p.name == pool]
    with ls.locked_state() as (store, _):
        leases = list(store)
    others = sorted({
        x.holder for x in leases if x.job == job and x.holder != holder and res.pool_for_label(x.report, pools)
    })
    with _locked() as table:
        before = table["owners"].get(f"{pool}:{job}", "")
        if before and before != holder and not force:
            raise SystemExit(f"[res] hold {job} is {before}'s; pass --force to record it as {holder}'s")
        if not before and others and not force:
            raise SystemExit(
                f"[res] {', '.join(others)} also lease on hold {job}; recording it as {holder}'s lets your resumes"
                " take its free cards, so agree with them and pass --force"
            )
        table["owners"][f"{pool}:{job}"] = holder
        return before


def owners(pool: str) -> dict[str, str]:
    """``pool``'s hold job id -> the holder recorded for it (``pls res own``, or the resume that queued it)."""
    with _locked() as table:
        return {k.split(":", 1)[1]: v for k, v in table["owners"].items() if k.split(":", 1)[0] == pool}


def prune_owners(t: ev.Target) -> None:
    """Drop ownership records of ``t.pool``'s holds that sacct reports ended (kept when sacct cannot say)."""
    jobs = sorted(owners(t.pool))
    if not jobs:
        return
    out = _login(t, f"sacct -j {shlex.quote(','.join(jobs))} -X -n -P -o JobID,State")
    ended = {
        jid for jid, _, state in (x.partition("|") for x in out.splitlines() if "|" in x)
        if state.split()[0] not in SLURM_LIVE
    }  # fmt: skip
    if ended:
        with _locked() as table:
            for job in ended:
                table["owners"].pop(f"{t.pool}:{job}", None)


PICK_S = 600  # a resume's card pick keeps other resumes off the card until its claim shows as a lease


def pick_card(t: ev.Target, holder: str, stage_dir: str, job: str = "", prefer: int = -1) -> str:
    """A :func:`free_own_card` no other resume picked in the last ``PICK_S`` seconds, recorded as this stage's.

    Runs cut together resume at once: without the record each would find the same free card.
    """
    for _ in range(8):
        with _locked() as table:
            now = time.time()
            table["picks"] = {c: p for c, p in table["picks"].items() if now - p[1] < PICK_S}
            skip = frozenset(c for c, p in table["picks"].items() if p[0] != stage_dir)
        card = free_own_card(t, holder, job, prefer, skip)
        if not card:
            return ""
        with _locked() as table:
            if table["picks"].get(card, [stage_dir])[0] == stage_dir:
                table["picks"][card] = [stage_dir, time.time()]
                return card
    return ""


def free_own_card(
    t: ev.Target, holder: str, job: str = "", prefer: int = -1, skip: frozenset[str] = frozenset()
) -> str:
    """``node:job:gpu`` of a free, unleased, unreserved card on another running hold of ``holder``'s, or "".

    A hold is ``holder``'s when it is recorded as theirs, whoever else leases cards on it. An unrecorded hold is
    theirs only when every lease on it is, since another holder's free cards there may be that holder's plan.

    Args:
        t: The cut run's target.
        holder: The holder resuming it.
        job: Only this hold (the run's replacement), when given.
        prefer: The card index to take when it is free there.
        skip: Cards (``node:job:gpu``) other resumes picked, to leave alone.
    """
    pools = [p for p in res.load_pools() if p.name == t.pool]
    if not pools:
        return ""
    with ls.locked_state() as (store, reserved):
        leases, reservations = list(store), list(reserved)
    holders: dict[str, set[str]] = {}
    for x in leases:
        if x.job and res.pool_for_label(x.report, pools):
            holders.setdefault(x.job, set()).add(x.holder)
    prune_owners(t)
    recorded = owners(t.pool)
    unrecorded = {job for job, who in holders.items() if who == {holder} and job not in recorded}
    mine = {job} if job else ({j for j, who in recorded.items() if who == holder} | unrecorded) - {t.job}
    taken = ls.by_card(leases)
    found = []
    for r in res.probe_all(pools):
        if r.error:
            continue
        for c in r.cards:
            key = ls.card_key(c)
            if c.job not in mine or c.state != "free" or c.unusable or key in taken:
                continue
            if f"{c.host}:{c.job}:{c.index}" in skip:
                continue
            if (claim := ls.covering(reservations, key, r.pool)) is None or claim.holder == holder:
                found.append(c)
    found.sort(key=lambda c: c.index != prefer)
    return f"{found[0].host}:{found[0].job}:{found[0].index}" if found else ""


def _resumed(stage_dir: str) -> bool:
    return bool(_resumed_as(stage_dir))


def _resumed_as(stage_dir: str) -> str:
    """The stage that continues ``stage_dir``'s run (or ``BY_HAND``); "" while it is not resumed."""
    with _locked() as table:
        return str(table["resumed"].get(stage_dir) or "")


def forget(cut_job: str, holder: str) -> None:
    """Drop ``holder``'s replacement record for the cut job, so the next resume of their runs queues a fresh hold."""
    with _locked() as table:
        table["holds"].pop(f"{cut_job}:{holder}", None)


SLURM_LIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD", "RESIZING"}
"""sacct states of a job that has not ended: squeue failing to list one says nothing about it."""


class Freed(Exception):  # noqa: N818 (a signal that ends a wait, not an error)
    """A card freed on another running hold of the holder's while the replacement hold queued."""


def wait_running(
    t: ev.Target,
    job: str,
    holder: str,
    sleep: Callable = time.sleep,
    freed: Callable[[], str] | None = None,
    given_up: Callable[[], bool] | None = None,
) -> str:
    """The node of ``job`` once it runs ("" once ``given_up``); notes a long queue once, exits if the job ends unrun.

    Every ``FREED_POLLS`` polls it asks ``freed`` for a card that is free now, and raises :class:`Freed` with it.
    """
    start, noted, polls = time.monotonic(), False, 0
    while True:
        if given_up is not None and given_up():
            return ""
        out = _login(t, f"squeue -j {shlex.quote(job)} -h -o '%T|%N|%r'").strip()
        state, node, reason = ([*out.split("|"), "", ""])[:3] if out else ("", "", "")
        if state == "RUNNING" and node:
            return node
        # an empty squeue is also a failed call: only sacct's record of an end means the hold is gone
        acct = _login(t, f"sacct -j {shlex.quote(job)} -X -n -P -o State").split() if not out else []
        if acct and acct[0] not in SLURM_LIVE:
            raise SystemExit(f"[resume] replacement hold {job} ended {acct[0]} before it ran")
        if not noted and time.monotonic() - start > PENDING_NOTE_S:
            note = (f"[resume] hold {job} still {state or 'queued'} after 6 h ({reason}); a shorter --time or another"
                    " partition or cluster (pls res status) would start sooner")  # fmt: skip
            print(note, file=sys.stderr)
            event(kind="hold_pending", job=job, cluster=t.pool, reason=reason, holder=holder)
            noted = True
        polls += 1
        if freed is not None and polls % FREED_POLLS == 0 and (card := freed()):
            raise Freed(card)
        sleep(POLL_S)


def chain_count(stage: ev.Stage) -> int:
    """How many times this run's chain was already resumed (the stage's ``resumes`` file)."""
    raw = move.read_stage(stage, "resumes")
    return int(raw.strip()) if raw and raw.strip().isdigit() else 0


def continued_by(t: ev.Target, stage_dir: str, url: str) -> str:
    """Another stage on ``t``'s cluster that trained from ``url``'s W&B run (its launch loads it), or "".

    A run resumed by hand (or by a watch on another machine) is not in this machine's resume table; its stage is.
    """
    rid = re.search(r"/runs/(\w+)", url)
    if not rid:
        return ""
    q = shlex.quote
    root = f"{t.scratch}/res-eval"
    # a relaunch that never trained continues nothing: the run still needs its resume
    out = _login(t, f"for f in $(grep -l -F -- {q('/runs/' + rid[1])} {q(root)}/*/pls_argv.json 2>/dev/null); do"
                    ' grep -q "Learning iteration" "${f%/*}/log" 2>/dev/null && { echo "== $f"; cat "$f"; echo; };'
                    " done; true")  # fmt: skip
    for block in out.split("== ")[1:]:
        path, _, raw = block.partition("\n")
        d = path.strip().rsplit("/", 1)[0]
        try:
            argv = json.loads(raw.strip() or "[]")
        except ValueError:
            continue
        loads = [b for a, b in itertools.pairwise(argv) if a == "--load_run"]
        loads += [a.split("=", 1)[1] for a in argv if a.startswith("--load_run=")]
        if d != stage_dir and any(re.search(rf"/runs/{rid[1]}/?$", x) for x in loads):
            return d
    return ""


def after_cut(stage: ev.Stage, holder: str, label: str) -> ev.Stage | None:
    """Resume ``stage``'s run if its hold's end cut it; returns the resumed run's stage, else None (said why)."""
    try:
        return _after_cut(stage, holder, label)
    finally:
        _release(stage)  # decided; a watch that dies mid-resume never gets here, so its claim stays


def _after_cut(stage: ev.Stage, holder: str, label: str) -> ev.Stage | None:
    rec = hold_end(stage.t)
    files = {name: move.read_stage(stage, name) for name in ("status", "stop", "pls_argv.json")}
    why = verdict(files, rec.get("state", ""))
    if why != "cut":
        print(f"[resume] {label}: not resumed: {why}", file=sys.stderr)
        _announce_end(stage, holder, label, why)
        return None
    done = chain_count(stage)
    if done >= MAX_RESUMES:
        print(f"[resume] {label}: not resumed: already resumed {done} times", file=sys.stderr)
        event(kind="resume_refused", label=label, holder=holder, why=f"{done} resumes")
        _failed(stage, holder, label, f"already resumed {done} times (at most {MAX_RESUMES})", rec)
        return None
    opts, script, args = move.split_launch(json.loads(files["pls_argv.json"] or "[]"))
    state = move.progress(move.read_stage(stage, "log") or "")
    if state is None:
        print(f"[resume] {label}: not resumed: the run logged no W&B run and iteration to resume from", file=sys.stderr)
        _failed(stage, holder, label, "its log names no W&B run and iteration to resume from", rec)
        return None
    url, _, total = state
    if other := continued_by(stage.t, stage.dir, url):
        print(f"[resume] {label}: not resumed: stage {other} already loads {url}", file=sys.stderr)
        event(kind="resume_refused", label=label, holder=holder, why=f"continued by {other}", url=url)
        _mark_resumed(stage.dir, other)
        notify.milestone("continued", stage, holder, label, wandb=url, continued_by=other)
        return None
    have = move.wandb_checkpoints(url)
    if not have:
        print(f"[resume] {label}: not resumed: no checkpoint on {url} yet", file=sys.stderr)
        _failed(stage, holder, label, f"no checkpoint on {url} yet", rec)
        return None
    ckpt = max(have)
    print(f"[resume] {label}: hold {stage.t.job} ended {rec['state']} at checkpoint {ckpt}/{total}", file=sys.stderr)
    # the claim is left in place by a watch that dies mid-resume, for `pls run --watch` to pick up
    if taken := claim(stage, holder):
        print(f"[resume] {label}: not resumed here: {taken}", file=sys.stderr)
        return None
    notify.milestone("cut", stage, holder, label, hold_end=rec.get("state"), checkpoint=f"{ckpt}/{total}", wandb=url)
    return _resume(stage, holder, label, rec, done, (opts, script, args), state, ckpt)


def _announce_end(stage: ev.Stage, holder: str, label: str, why: str) -> None:
    """Announce a run the watch saw end that no resume picks up (a stop is no news)."""
    import follow

    if why != "stopped on purpose":
        follow.announce_end(stage, 0 if why == "finished" else 1, label, holder, why=why)


def _failed(stage: ev.Stage, holder: str, label: str, why: str, rec: dict[str, str], **more: object) -> None:
    notify.milestone("resume_failed", stage, holder, label, why=why, hold_end=rec.get("state"), **more)


def _resume(
    stage: ev.Stage,
    holder: str,
    label: str,
    rec: dict[str, str],
    done: int,
    launch: tuple[list[str], str, list[str]],
    state: tuple[str, int, int],
    ckpt: int,
) -> ev.Stage | None:
    opts = launch[0]
    gpus = int(move.launch_value(opts, "--gpus") or 1)
    # a card free now beats a hold that may queue
    if gpus == 1 and (card := pick_card(stage.t, holder, stage.dir)):
        print(f"[resume] {label}: resuming on free card {card} of a running hold of {holder}'s", file=sys.stderr)
        new = _pinned(stage, holder, label, rec, done, launch, state, ckpt, card.split(":")[1], card, gpus, False)
        if new is not None or _resumed(stage.dir):
            return new
        print(f"[resume] {label}: falling back to a replacement hold", file=sys.stderr)
    new_job = replacement(stage.t, rec, holder)
    print(f"[resume] {label}: waiting for {holder}'s hold {new_job} on {stage.t.pool} to start", file=sys.stderr)
    tried: set[str] = set()
    node = ""

    def freed() -> str:  # a card a failed relaunch was tried on is not offered again
        card = pick_card(stage.t, holder, stage.dir)
        return "" if card in tried else card

    try:
        while True:
            try:
                node = wait_running(stage.t, new_job, holder, freed=freed if gpus == 1 else None,
                                    given_up=lambda: _resumed(stage.dir))  # fmt: skip
                break
            except Freed as f:  # a card free now beats the hold still queued
                card = str(f)
                if move.read_stage(stage, "stop") is not None:
                    break
                print(f"[resume] {label}: card {card} freed on a running hold of {holder}'s while hold {new_job}"
                      " queued; resuming there", file=sys.stderr)  # fmt: skip
                new = _pinned(stage, holder, label, rec, done, launch, state, ckpt, card.split(":")[1], card, 1, False)
                if new is not None or _resumed(stage.dir):
                    return new
                tried.add(card)
                print(f"[resume] {label}: still waiting for hold {new_job}", file=sys.stderr)
    except SystemExit as e:
        forget(stage.t.job, holder)
        _leave_pending(stage, new_job)
        event(kind="resume_failed", label=label, holder=holder, cut_job=stage.t.job, new_job=new_job, why=str(e))
        print(f"{e}; `pls run --watch --holder {holder}` on the run queues a fresh one", file=sys.stderr)
        _failed(stage, holder, label, str(e), rec, replacement_hold=new_job)
        return None
    # a run its holder resumed by hand while the hold queued (`pls res resumed`) is not relaunched again
    if done_as := _resumed_as(stage.dir):
        print(f"[resume] {label}: not resumed: marked resumed ({done_as}) while hold {new_job} queued",
              file=sys.stderr)  # fmt: skip
        event(kind="resume_refused", label=label, holder=holder, new_job=new_job, why=f"resumed {done_as}")
        return None
    # a hold can queue for hours: a run stopped meanwhile (`pls run --stop`) stays stopped
    if move.read_stage(stage, "stop") is not None:
        print(f"[resume] {label}: not resumed: stopped on purpose while hold {new_job} queued", file=sys.stderr)
        event(kind="resume_refused", label=label, holder=holder, new_job=new_job, why="stopped while its hold queued")
        return None
    # runs cut together share one replacement hold: each takes a card no other run there leases yet
    picked = "" if gpus > 1 else pick_card(stage.t, holder, stage.dir, job=new_job, prefer=stage.t.gpu)
    on = f"{node}:{new_job}" if gpus > 1 else picked or f"{node}:{new_job}:{stage.t.gpu}"
    new = _pinned(stage, holder, label, rec, done, launch, state, ckpt, new_job, on, gpus, True)
    if new is None and not _resumed(stage.dir):  # never relaunched: the next `pls run --watch` tries again
        _leave_pending(stage, new_job)
        print(f"[resume] {label}: left for `pls run --watch --holder {holder}` to resume", file=sys.stderr)
        _failed(stage, holder, label, f"the relaunch on {on} failed; `pls run --watch --holder {holder}` retries it",
                rec, replacement_hold=new_job)  # fmt: skip
    return new


def _pinned(
    stage: ev.Stage,
    holder: str,
    label: str,
    rec: dict[str, str],
    done: int,
    launch: tuple[list[str], str, list[str]],
    state: tuple[str, int, int],
    ckpt: int,
    new_job: str,
    on: str,
    gpus: int,
    own_hold: bool,
) -> ev.Stage | None:
    """Relaunch from the run's recorded code, pinned for the relaunch and its recorder."""
    if done_as := _resumed_as(stage.dir):
        print(f"[resume] {label}: not relaunched: marked resumed ({done_as})", file=sys.stderr)
        return None
    try:  # sibling runs cut in the same second each need their own set name
        tag = f"resume-{stage.t.job}-{Path(stage.dir).name}-{int(time.time())}"
        wt, made = move.pin_code(stage, tag)
    except SystemExit as e:
        print(f"[resume] {label}: cannot rebuild the run's code for the relaunch: {e}", file=sys.stderr)
        event(kind="resume_failed", label=label, holder=holder, cut_job=stage.t.job, new_job=new_job, why=str(e))
        return None
    try:  # the pinned code stays until the resumed run's recorder is armed from it
        return _relaunch(stage, holder, label, rec, done, launch, state, ckpt, new_job, on, gpus, wt, own_hold)
    finally:
        move.unpin(made)


def _relaunch(
    stage: ev.Stage,
    holder: str,
    label: str,
    rec: dict[str, str],
    done: int,
    launch: tuple[list[str], str, list[str]],
    state: tuple[str, int, int],
    ckpt: int,
    new_job: str,
    on: str,
    gpus: int,
    wt: str,
    own_hold: bool = True,
) -> ev.Stage | None:
    opts, script, args = launch
    opts = move.as_it_ran(opts, stage)
    url, _, total = state
    drop = f"pls res drop --on {stage.t.pool} {new_job}"
    resume = ["--load_run", move.load_run_url(url), "--checkpoint", f"model_{ckpt}.pt",
              "--max_iterations", str(total - ckpt)]  # fmt: skip
    where = ["--on", on, *(["--gpus", str(gpus), "--wait", "10m"] if gpus > 1 else [])]
    kept = [*move.drop_card_selection(_drop_holder(opts)), *(["--wt", wt] if wt else [])]
    argv = [*kept, *where, "--holder", holder]
    argv += ["--detach", "--no-watch", script, "--", *move.keep_physics(move.drop_resume(args), url), *resume]
    if _resumed(stage.dir):  # marked resumed by hand while its code was pinned
        return None
    out = subprocess.run([sys.executable, ev.__file__, *argv], capture_output=True, text=True)
    sys.stderr.write(out.stderr)
    found = move.STARTED.findall(out.stderr)
    if out.returncode != 0 or not found:
        event(kind="resume_failed", label=label, holder=holder, cut_job=stage.t.job, new_job=new_job, ckpt=ckpt,
              drop=drop)  # fmt: skip
        if not own_hold:  # a hold that already ran other runs: never suggest dropping it
            print(f"[resume] {label}: the relaunch on card {on} failed (its output above)", file=sys.stderr)
            return None
        print(f"[resume] {label}: the relaunch on hold {new_job} failed (its output above); hold {new_job} stays held"
              f" for the next `pls run --watch --holder {holder}` to relaunch it (`{drop}` releases it)",
              file=sys.stderr)  # fmt: skip
        return None
    new = ev.Stage(ev.make_target(*_card(found[-1], holder)))
    new.dir = found[-1]
    _mark_resumed(stage.dir, new.dir)  # relaunched, confirmed or not: no other watch relaunches it again
    # its milestones go where the cut run's went
    _write(new, {"resumes": str(done + 1), notify.PROJECT_FILE: notify.owner(stage, holder)})
    verdict_new = move.confirm(new, ckpt, time.monotonic() + VERIFY_S)
    moved = move.progress(move.read_stage(new, "log") or "")
    new_url = moved[0] if moved else ""
    event(kind="resumed" if verdict_new == "ok" else "resume_unconfirmed", label=label, holder=holder,
          cut_job=stage.t.job, cut_state=rec["state"], new_job=new_job, card=on, ckpt=ckpt, url=new_url,
          stage=new.dir)  # fmt: skip
    notify.milestone("resumed" if verdict_new == "ok" else "resume_unconfirmed", stage, holder, label,
                     why=None if verdict_new == "ok" else verdict_new, cut=f"hold {stage.t.job} {rec['state']}",
                     checkpoint=ckpt, wandb_before=url, wandb=new_url, new_hold=new_job, new_card=on,
                     new_stage=new.dir, resumes=done + 1)  # fmt: skip
    if verdict_new.startswith("restarted"):  # a fresh run under the resumed name: stop it rather than let it train
        stopped = ev.cmd_stop_stage(stage.t.pool, new.dir, holder, res.load_pools()) == 0
        print(f"[resume] {label}: NOT resumed: the relaunch on card {on} {verdict_new}; "
              + ("stopped it" if stopped else f"stop it by hand (`pls run --stop --stage {new.dir} --on {stage.t.pool}`)")
              + f"; resume by hand from model_{ckpt}.pt of {url}", file=sys.stderr)  # fmt: skip
        return None
    state_word = "resumed" if verdict_new == "ok" else f"relaunched, NOT yet confirmed ({verdict_new})"
    print(f"[resume] {label}: cut at iter {ckpt} (hold {stage.t.job} {rec['state']}); {state_word} on hold {new_job},"
          f" card {on}" + (f", as {new_url}" if new_url else ""), file=sys.stderr)  # fmt: skip
    if verdict_new != "ok":
        return None
    move.arm_moved_recorder(new, holder, wt, opts, args, res.load_pools())  # its new W&B run, as its launch's had
    return new


def _drop_holder(opts: list[str]) -> list[str]:
    """The launch options without ``--holder``, which the resume passes as the watching session's."""
    out, skip = [], False
    for a in opts:
        if skip:
            skip = False
        elif a == "--holder":
            skip = True
        elif not a.startswith("--holder="):
            out.append(a)
    return out


def _card(stage_dir: str, holder: str) -> tuple:
    """The make_target arguments of the card the relaunch leased: (pool, host, gpu, job, uuid)."""
    return ev._lease_card(move.recording_lease(stage_dir), holder, res.load_pools())


def _write(stage: ev.Stage, files: dict[str, str]) -> None:
    q = shlex.quote
    move.follow._probe(stage, "; ".join(f"echo {q(text)} > {q(stage.dir)}/{rel}" for rel, text in files.items()))


def print_events(follow: bool = False, sleep: Callable = time.sleep) -> None:
    """`pls res events [--follow]`: every resume and replacement hold, one JSON line each."""
    seen = 0
    while True:
        lines = EVENTS.read_text().splitlines() if EVENTS.is_file() else []
        for line in lines[seen:]:
            print(line, flush=True)
        seen = len(lines)
        if not follow:
            return
        sleep(5)
