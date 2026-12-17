"""What `pls run --detach` does once a train run starts: confirm it trains, arm its async recorder, then watch it.

The launch stays in the foreground on the watch (scripts/tools/watch_run.sh), so a session that runs it in the
background is woken when the run finishes, stalls, dies, fails or goes unreadable. Stopping the watch leaves the run.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import IO, TYPE_CHECKING

from sshslot import SSH

if TYPE_CHECKING:
    import argparse

    from evaluate import Stage

HERE = Path(__file__).resolve().parent
WATCH = HERE.parents[1] / "tools" / "watch_run.sh"
ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
WANDB_RUN = re.compile(r"https://\S+?/([^\s/]+)/([^\s/]+)/runs/(\w+)")
START_S = 2400  # a first .sif copy, Kit's boot and asset imports all come before the first iteration
POLL_S = 20
RECORDER_GB = 12  # free memory one recorder's render worker (one env, RTX) needs on a shared card
RECORDER = "hcrl_isaaclab:scripts/video_recorder.py"
RECORDER_KIT = "--kit_args=--/renderer/multiGpu/enabled=false"
RECORDER_START_S = 300  # the recorder's runner starts no Kit: its first W&B sweep comes within a minute or two
RECORDER_FILE = "recorder"  # in a train run's stage: "pending" until a recorder is confirmed, then "<pool> <stage>"
QUEUE_POLL_S = 300.0  # between a queued recorder's tries for a card
FAULT_POLL_S = 3600.0  # the wait after a try that failed for more than a lack of cards: an SSH outage passes
QUEUE_S = 7 * 86400.0
MAX_FAULTS = 3  # failures other than a lack of cards before a queue drops a pool
NOTE_TRIES = 3  # writes of the stage note before a started recorder goes unnoted there
NOTE_WAIT_S = 10.0  # between those writes, so a short SSH drop does not take all of them
MAX_UNREAD = 12  # tries in a row W&B gives no format before a queue that only has viser pools gives up
FULL = "every recorder card is taken"
NO_POOL = "no pool that can record it sets recorder_root"
# a viser pool is the only kind left, but W&B gave no format to say a viser run may use it
UNREAD = "W&B did not say whether the run films viser, so the pools without RTX wait"
NOTE_POLL_S = 60.0  # between a watch's looks for a recorder that gave up
SWEPT = re.compile(r"\[recorder\] (Sweeping|No runs tagged|Skipping)")
RECORDER_STARTED = re.compile(r"started detached on (\S+?):gpu(\d+) \(stage (\S+)\)")


def _probe(stage: Stage, cmd: str) -> str:
    """What a shell command prints on the stage's host ("" when it fails or the host does not answer)."""
    if stage.t.kind == "local":
        out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    else:
        out = subprocess.run([SSH, *stage.t.ssh_opts, stage.t.ssh, cmd], capture_output=True, text=True)
    return out.stdout


def started(
    stage: Stage,
    deadline_s: float = START_S,
    poll_s: float = POLL_S,
    clock: Callable = time.monotonic,
    sleep: Callable = time.sleep,
) -> tuple[str, int] | None:
    """The run's W&B run (``entity/project/id``, "" without one) and final iteration once it logs a first iteration.

    Returns:
        None when the run ended (a ``status``, a dead runner, a SLURM heartbeat 2 min old) or logged no iteration
        within ``deadline_s``.
    """
    d = shlex.quote(stage.dir)
    # a preflight refusal exits before any status is written, so a runner that is gone counts as ended too
    if stage.t.kind == "slurm":
        gone = f"[ -e {d}/heartbeat ] && [ $(( $(date +%s) - $(stat -c %Y {d}/heartbeat) )) -gt 120 ]"
    else:
        gone = f'p=$(cat {d}/pid 2>/dev/null) && [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null'
    cmd = (
        f"grep -m1 -oE 'Learning iteration [0-9]+/[0-9]+' {d}/log; grep -m1 -oE 'https://[^ ]+/runs/[A-Za-z0-9]+'"
        f" {d}/log; {{ [ -e {d}/status ] || {{ {gone}; }}; }} && echo __ENDED__"
    )
    end = clock() + deadline_s
    while True:
        out = _probe(stage, cmd)
        if it := ITERATION.search(out):
            run = WANDB_RUN.search(out)
            return ("/".join(run.groups()) if run else ""), int(it.group(2))
        if "__ENDED__" in out or clock() >= end:
            return None
        sleep(poll_s)


def eval_mode(script_args: list[str]) -> str:
    """How train.py records its evals and videos: ``--eval``, else ``--video``, else its default ``on``."""

    def value(flag: str) -> str | None:
        for i, a in enumerate(script_args):
            if a == flag and i + 1 < len(script_args):
                return script_args[i + 1]
            if a.startswith(flag + "="):
                return a.split("=", 1)[1]
        return None

    return value("--eval") or value("--video") or "on"


def recorder_alive(stage: Stage, deadline_s: float = RECORDER_START_S, poll_s: float = 10.0,
                   clock: Callable = time.monotonic, sleep: Callable = time.sleep) -> str:  # fmt: skip
    """``ok`` once a just-started recorder logs its first W&B sweep, else why not (the tail of its log)."""
    d = shlex.quote(stage.dir)
    end = clock() + deadline_s
    while True:
        out = _probe(stage, f"grep -m1 -E '\\[recorder\\] (Sweeping|No runs tagged|Skipping)' {d}/log;"
                            f" [ -e {d}/status ] && echo __ENDED__ && tail -n 6 {d}/log")  # fmt: skip
        if SWEPT.search(out):
            return "ok"
        if "__ENDED__" in out:
            return "it exited before its first sweep:\n" + out.split("__ENDED__", 1)[1].strip()
        if clock() >= end:
            return f"no first sweep in {deadline_s / 60:g} min:\n" + _probe(stage, f"tail -n 6 {d}/log").strip()
        sleep(poll_s)


def films_viser(run: str) -> bool | None:
    """Whether the W&B run's task is set to record viser states (``RecordingCfg.format``); None when unreadable."""
    import wandb

    try:
        env_cfg = wandb.Api().run(run).config.get("env_cfg") or {}
        return (env_cfg.get("recording") or {}).get("format") == "viser"
    except Exception as e:  # W&B down or the run gone: viser is never a guess
        print(f"[res] cannot read {run}'s recording format ({e}); trying RTX pools only", file=sys.stderr)
        return None


def arm_recorder(
    run: str,
    holder: str,
    wt: str,
    pools: list,
    launch: Callable = subprocess.run,
    alive: Callable = recorder_alive,
    faults: dict[str, int] | None = None,
) -> tuple[str, str]:
    """Start an async recorder that follows ``run`` into W&B on a shared card of a pool with ``recorder_root``.

    Only a run whose task records viser may go to a pool without RTX, tried first; any other run needs a render pool.

    Args:
        run: The W&B run, ``entity/project/id``.
        holder: Who holds the recorder's card.
        wt: The worktree set the recorder runs ("" for the main checkouts).
        pools: The pools to try.
        launch: Runs evaluate.py (tests stub it).
        alive: Waits for the recorder's first sweep (tests stub it).
        faults: Failures per pool other than a lack of cards, counted up here; a pool at ``MAX_FAULTS`` is not tried.

    Returns:
        ``(pool, stage dir)`` of one that started and swept W&B once, or ``("", why)`` when none did: ``FULL`` when
        every pool only lacked a card, ``NO_POOL`` when there was none to try, ``UNREAD`` as that constant says.
    """
    from evaluate import Stage, make_target
    from res import NO_FREE_CARD

    entity, project, run_id = run.split("/")
    faults = {} if faults is None else faults
    read = films_viser(run)
    viser = read is True
    recording = [p for p in pools if p.settings.get("recorder_root")]
    rooted = [p for p in recording if (viser or p.settings.get("render")) and faults.get(p.name, 0) < MAX_FAULTS]
    unread = read is None and not any(p.settings.get("render") for p in recording) and recording
    why = FULL if rooted else UNREAD if unread else NO_POOL
    video = ["--video_format", "viser"] if viser else [RECORDER_KIT]
    for pool in sorted(rooted, key=lambda p: bool(p.settings.get("render"))):  # viser leaves the RTX cards free
        cmd = [
            sys.executable,
            str(HERE / "evaluate.py"),
            "--any",
            "--pool",
            pool.name,
            "--share-recorders",
            "--min-free-gb",
        ]
        cmd += [str(RECORDER_GB), "--root", pool.settings["recorder_root"], "--holder", holder, "--detach"]
        cmd += [*(["--wt", wt] if wt else []), RECORDER, "--", "--mode", "async", "--follow", "--only_run", run_id]
        cmd += ["--wandb_project", f"{entity}/{project}", "--device", "{DEVICE}", *video]
        out = launch(cmd, capture_output=True, text=True)
        err = out.stderr or ""
        sys.stderr.write(err)
        found = RECORDER_STARTED.findall(err)
        if out.returncode != 0 or not found:
            if NO_FREE_CARD in err:
                continue
            why = f"its launch on {pool.name} failed: {' | '.join(err.strip().splitlines()[-3:]) or 'no output'}"
        else:
            host, gpu, stage_dir = found[-1]
            stage = Stage(make_target(pool, host, int(gpu)))
            stage.dir = stage_dir
            verdict = alive(stage)
            if verdict == "ok":
                return pool.name, stage_dir
            why = f"the one started on {host}:gpu{gpu} (stage {stage_dir}) died: {verdict}"
        faults[pool.name] = faults.get(pool.name, 0) + 1
        print(f"[res] RECORDER FAILED on {pool.name}: {why}", file=sys.stderr)
    return "", why


@contextlib.contextmanager
def recorder_turn(run: str) -> Iterator[IO | None]:
    """The run's recorder queue log, locked: one process at a time arms ``run``; None while another one does."""
    import leases as ls

    d = ls.STORE.parent / "recorders"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / (run.replace("/", "_") + ".log"), "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        yield f


def recorder_event(kind: str, run: str, holder: str, **row: object) -> None:
    """Log a queued recorder's step (``recorder_queued``, ``recorder_started``, ``recorder_gave_up``)."""
    import resume

    resume.event(kind=kind, run=run, holder=holder, **row)


def recorder_state(run: str) -> dict:
    """The last recorder event of ``run`` ({} when its recorder never had to wait)."""
    import resume

    rows = resume.EVENTS.read_text().splitlines() if run and resume.EVENTS.is_file() else []
    mine = (json.loads(x) for x in reversed(rows) if run in x and '"recorder_' in x)
    return next((r for r in mine if r.get("run") == run), {})


def recorder_note(run: str) -> str:
    """What a watch says about a recorder that has not started: ``NO RECORDER ...``, or it still waits ("" otherwise)."""
    last = recorder_state(run)
    if last.get("kind") == "recorder_queued":
        with recorder_turn(run) as free:
            if free is None:
                return f"{run}'s recorder still waits: {last.get('why') or FULL}"
            last = recorder_state(run)  # a queue logs its outcome before its lock goes
    if last.get("kind") not in ("recorder_queued", "recorder_gave_up"):
        return ""
    gone = "its queue process is gone (killed, or a reboot)"
    why = last.get("why") if last["kind"] == "recorder_gave_up" else gone
    return f"NO RECORDER for {run}, so its evals and videos are missing: {why}"


def _arm_once(
    stage: Stage,
    run: str,
    holder: str,
    wt: str,
    pools: list,
    faults: dict[str, int] | None = None,
    sleep: Callable = time.sleep,
) -> tuple[bool, str]:
    """Try every recorder pool once and note a recorder that started in the run's stage; (armed, where or why not)."""
    on, where = arm_recorder(run, holder, wt, pools, faults=faults)
    if not on:
        return False, where
    note, path = f"{on} {where}", f"{shlex.quote(stage.dir)}/{RECORDER_FILE}"
    noted = False
    for i in range(NOTE_TRIES):  # a lost note leaves "pending", which would arm the run a second recorder
        if i:
            sleep(NOTE_WAIT_S)
        if noted := _probe(stage, f"echo {shlex.quote(note)} > {path} && cat {path}").strip() == note:
            break
    if not noted:
        print(f"[res] could not note {run}'s recorder in its stage; its started event says it runs", file=sys.stderr)
    print(f"[res] armed an async recorder for {run} on {on} (stage {where}); it swept W&B", file=sys.stderr)
    if recorder_state(run) or not noted:
        recorder_event("recorder_started", run, holder, pool=on, stage=where)
    return True, where


def _pin_for_queue(stage: Stage, run: str) -> tuple[str, list]:
    """A worktree set at the run's recorded commits for its queue alone (the launch's set may move or go); exits if none."""
    import evaluate
    import move

    tag = f"recorder-{run.split('/')[-1]}"
    stale = Path(evaluate.local_workspace(), "resources").glob(f"*/worktrees/{tag}")
    move.unpin([(str(p.parents[1]), str(p)) for p in stale])  # a killed queue's: this process holds the run's turn
    wt, made = move.pin_code(stage, tag)
    if not wt:
        sys.exit("a --tree run's code has no worktree set to wait with")
    return wt, made


def _set_gone(wt: str) -> bool:
    """Whether no repo of this workspace has worktree set ``wt`` any more."""
    import evaluate

    return not any(Path(evaluate.local_workspace(), "resources").glob(f"*/worktrees/{wt}"))


def arm_for(stage: Stage, run: str, holder: str, wt: str, pools: list, spawn: Callable = subprocess.Popen) -> bool:
    """Arm ``stage``'s run a recorder, or queue one for the next recorder card that frees; True when one started."""
    with recorder_turn(run) as log:
        if log is None:
            print(f"[res] {run}'s recorder is already queued for a card", file=sys.stderr)
            return False
        if recorder_state(run).get("kind") == "recorder_started":
            print(f"[res] {run}'s queued recorder already started", file=sys.stderr)
            return False
        made: list = []
        rebuilt = bool(wt) and _set_gone(wt)
        if rebuilt:  # a resume's set goes once its relaunch is in: rebuild the code the run ran
            try:
                wt, made = _pin_for_queue(stage, run)
            except SystemExit as e:
                recorder_event("recorder_gave_up", run, holder, why=f"its code set {wt} is gone: {e}")
                print(f"[res] NO RECORDER for {run}: its code set {wt} is gone: {e}", file=sys.stderr)
                return False
        armed, why = _arm_once(stage, run, holder, wt, pools)
        if armed:
            import move

            move.unpin(made)  # the recorder runs from its staged copy
            return True
        try:
            if why == NO_POOL:
                sys.exit("there is no pool to queue for")
            pinned, made = (wt, made) if rebuilt else _pin_for_queue(stage, run)
            job = {"kind": stage.t.kind, "ssh": stage.t.ssh, "ssh_opts": list(stage.t.ssh_opts), "dir": stage.dir}
            job |= {"run": run, "holder": holder, "wt": pinned, "made": made}
            recorder_event("recorder_queued", run, holder, why=why, log=log.name)
            # its own session, so it outlives this launch and the training run; its output file carries the lock over
            spawn([sys.executable, str(HERE / "follow.py"), json.dumps(job)], stdin=subprocess.DEVNULL, stdout=log,
                  stderr=log, start_new_session=True)  # fmt: skip
        except (SystemExit, OSError) as e:
            import move

            move.unpin(made)
            recorder_event("recorder_gave_up", run, holder, why=f"{why}, and none is queued: {e}")
            print(f"[res] NO RECORDER: {why}, and none is queued: {e}. Its evals and videos stay unrecorded until one"
                  f" runs; `pls run --watch --holder {shlex.quote(holder)}` tries again", file=sys.stderr)  # fmt: skip
            return False
        print(f"[res] RECORDER QUEUED: {why}. It starts once a recorder card frees, also after training ends, and"
              f" scores the checkpoints it missed (log {log.name})", file=sys.stderr)  # fmt: skip
    return False


_STOP = {"launching": False, "asked": False}


def _stop(*_: object) -> None:
    """End a queue at once, or after a launch it is in, so no claim or start is cut off untracked."""
    _STOP["asked"] = True
    if not _STOP["launching"]:
        sys.exit(1)


def queue_recorder(job: dict, sleep: Callable = time.sleep, clock: Callable = time.monotonic) -> int:
    """Try the recorder pools until a recorder for ``job``'s run starts, then drop the code set pinned for it.

    `arm_for` runs this in its own process, which holds the run's turn through its output file.

    Returns:
        0 once one started, 1 when every pool failed ``MAX_FAULTS`` times or ``QUEUE_S`` passed.
    """
    import move
    from inventory import load_pools

    t = SimpleNamespace(kind=job["kind"], ssh=job["ssh"], ssh_opts=job["ssh_opts"])
    stage = SimpleNamespace(t=t, dir=job["dir"])
    end, last, unread = clock() + QUEUE_S, FULL, 0
    faults: dict[str, int] = {}
    try:
        while True:
            before = sum(faults.values())
            _STOP["launching"] = True
            try:
                armed, why = _arm_once(stage, job["run"], job["holder"], job["wt"], load_pools(), faults, sleep)
            finally:
                _STOP["launching"] = False
            if armed:
                return 0
            if _STOP["asked"]:
                sys.exit(1)
            unread = unread + 1 if why == UNREAD else 0
            # a pool dropped for its faults leaves NO_POOL: its last fault is the reason, unless none failed
            last = last if why == FULL or (why == NO_POOL and last != FULL) else why
            if why == NO_POOL or unread >= MAX_UNREAD or clock() >= end:
                recorder_event("recorder_gave_up", job["run"], job["holder"], why=" | ".join(last.splitlines()))
                print(f"[res] NO RECORDER for {job['run']}: {last}; gave up", file=sys.stderr, flush=True)
                return 1
            sleep(FAULT_POLL_S if sum(faults.values()) > before else QUEUE_POLL_S)
    finally:
        move.unpin(job["made"])


def wants_recorder(stage: Stage) -> bool:
    """The run asked for an async recorder at launch and none has been confirmed since."""
    return _probe(stage, f"cat {shlex.quote(stage.dir)}/{RECORDER_FILE} 2>/dev/null").strip() == "pending"


def _control_path(ssh_opts: list[str]) -> str:
    """The ControlPath a SLURM login is reached over, so the watch reuses its master instead of a 2FA login."""
    return next((o.split("=", 1)[1] for o in ssh_opts if o.startswith("ControlPath=")), "")


def watch(stage: Stage, run: str, target: int, label: str, launch: Callable | None = None, holder: str = "") -> int:
    """Watch the run's log to its end with watch_run.sh and return its exit status (0 only once it finished).

    A SLURM run its hold's end cut short (walltime, node failure) is resumed on a replacement hold and watched on.
    """
    launch = launch or run_teed
    return resume_cut(stage, _watch_once(stage, run, target, label, launch), label, launch, holder)


def resume_cut(stage: Stage, rc: int, label: str, launch: Callable, holder: str) -> int:
    """Resume a SLURM run that ended with ``rc`` if its hold's end cut it, and watch the resumed run on.

    Its project hears of the end (finished, cut, resumed, ended early) through :mod:`notify`.
    """
    while rc != 0 and holder and stage.t.kind == "slurm":
        import resume

        new = resume.after_cut(stage, holder, label)  # it announces what it decided
        if new is None:
            return rc
        got = started(new)
        if got is None:
            return rc
        stage, (run, target) = new, got
        rc = _watch_once(stage, run, target, label, launch)
    announce_end(stage, rc, label, holder)
    return rc


def announce_end(stage: Stage, rc: int, label: str, holder: str, why: str = "") -> None:
    """Tell the run's project it finished, ended early, or is no longer watched; a run stopped on purpose is no news.

    A run whose runner still lives (a stall, or a watch that lost its log) is announced as unwatched, not ended.
    """
    import notify

    if not holder:
        return
    d = shlex.quote(stage.dir)
    if stage.t.kind == "slurm":
        gone = f"[ -e {d}/heartbeat ] && [ $(( $(date +%s) - $(stat -c %Y {d}/heartbeat) )) -gt 120 ]"
    else:
        gone = f'p=$(cat {d}/pid 2>/dev/null) && [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null'
    out = _probe(stage, f"[ -e {d}/stop ] && echo stop; {gone} && echo gone; cat {d}/status 2>/dev/null").split()
    if "stop" in out:
        return
    status = next((x for x in out if x not in ("stop", "gone")), "")
    if rc == 0 or status == "0":
        kind, why = "finished", ""
    elif status or "gone" in out:
        kind, why = "ended", why or (f"the run exited {status}" if status else "its runner is gone")
    else:
        kind = "unwatched"
    notify.milestone(kind, stage, holder, label, why=why or None, watch=VERDICTS.get(stage.dir), **notify.facts(stage))


VERDICTS: dict[str, str] = {}  # stage dir -> the last line its watch printed (FINISHED, STALLED, DEAD, ...)


def run_teed(cmd: list[str], env: dict) -> subprocess.CompletedProcess:
    """Run ``cmd`` with its output passed through, keeping its last line as the ``stdout`` of the result."""
    last = ""
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True, bufsize=1) as p:
        for line in p.stdout or ():
            sys.stdout.write(line)
            sys.stdout.flush()
            last = line.strip() or last
    return subprocess.CompletedProcess(cmd, p.returncode, stdout=last)


def _watch_once(stage: Stage, run: str, target: int, label: str, launch: Callable) -> int:
    log = f"{stage.dir}/log" if stage.t.kind == "local" else f"{stage.t.ssh}:{stage.dir}/log"
    status = ["--status", f"{stage.dir}/status"]  # the runner's exit code, on the log's host
    env = dict(os.environ)
    if path := _control_path(stage.t.ssh_opts if stage.t.kind == "slurm" else []):
        env["WATCH_RUN_CONTROL_PATH"] = path
    cmd = ["bash", str(WATCH), *(["--wandb", run] if run else []), *status, label, log, str(target)]
    ended = threading.Event()

    def say_gave_up() -> None:  # at once, not only when training ends
        while not ended.wait(NOTE_POLL_S):
            if (note := recorder_note(run)).startswith("NO RECORDER"):
                print(f"[res] {label}: {note}", file=sys.stderr, flush=True)
                return

    threading.Thread(target=say_gave_up, daemon=True).start()
    try:
        done = launch(cmd, env=env)
        rc = done.returncode
        if isinstance(getattr(done, "stdout", None), str):
            VERDICTS[stage.dir] = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    finally:
        ended.set()
    if note := recorder_note(run):
        print(f"[res] {label}: the watch ended ({'finished' if rc == 0 else f'exit {rc}'}); {note}", file=sys.stderr)
    return rc


def _run_name(script_args: list[str], fallback: str) -> str:
    for i, a in enumerate(script_args):
        if a == "--run_name" and i + 1 < len(script_args):
            return script_args[i + 1]
        if a.startswith("--run_name="):
            return a.split("=", 1)[1]
    return fallback


REWATCH_STAGGER_S = 5.0  # between re-armed watches' first probes, so their ssh calls do not start in one burst


def detached_stages(leases: list, holder: str, only: list[str]) -> list[tuple[str, str]]:
    """(lease id, stage dir) of each detached run ``holder``'s leases carry, once per stage, oldest lease first.

    Args:
        leases: The lease store.
        holder: Whose leases.
        only: Lease ids to keep (all of the holder's when empty).
    """
    out, seen = [], set()
    for lease in sorted(leases, key=lambda x: x.created):
        if lease.holder != holder or (only and lease.id not in only):
            continue
        for d in lease.stages or ([lease.stage] if lease.stage else []):
            if d not in seen:  # a --gpus run's cards all record its one stage
                seen.add(d)
                out.append((lease.id, d))
    return out


def rewatch(
    stages: list[tuple[str, Stage]],
    launch: Callable | None = None,
    arm: Callable | None = None,
    holder: str = "",
) -> int:
    """Watch already-running detached runs to their ends, one watch each, from this one call.

    Args:
        stages: (lease id, stage) per run.
        launch: Runs watch_run.sh (tests stub it).
        arm: Arms a recorder for ``(stage, run)``; called for a run still waiting on the one its launch asked for.
        holder: The runs' holder, who may resume a run its hold's end cut short.

    Returns:
        0 once every run finished; otherwise the worst watch's exit status.
    """
    codes: dict[str, int] = {}
    launch = launch or run_teed

    def one(lease_id: str, stage: Stage, delay: float) -> None:
        time.sleep(delay)
        label = f"{lease_id}/{os.path.basename(stage.dir)}"
        got = started(stage)  # an ended run returns at once; a booting one gets the launch's own wait
        if got is None:
            print(f"[res] {label}: no live training run there (ended, or never trained); not watched", file=sys.stderr)
            codes[label] = resume_cut(stage, 1, label, launch, holder)  # a run its hold's end cut while unwatched
            return
        run, target = got
        print(f"[res] {label}: watching toward iteration {target}" + (f" (W&B {run})" if run else ""), file=sys.stderr)
        if arm is not None and run and wants_recorder(stage):
            print(f"[res] {label}: its launch armed no recorder yet; arming one", file=sys.stderr)
            arm(stage, run)
        codes[label] = watch(stage, run, target, label, launch=launch, holder=holder)

    threads = [
        threading.Thread(target=one, args=(lid, st, i * REWATCH_STAGGER_S), daemon=True)
        for i, (lid, st) in enumerate(stages)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for label, rc in sorted(codes.items()):
        print(f"[res] {label}: {'finished' if rc == 0 else f'exit {rc}'}", file=sys.stderr)
    return max(codes.values(), default=0)


def rearm(stages: list[tuple[str, Stage]], arm: Callable) -> int:
    """Arm a recorder for each run still waiting on the one its launch asked for, live or ended, without a watch.

    Returns:
        0 once every such run has a recorder started or queued, else 1.
    """
    rc, waiting = 0, 0
    for lease_id, stage in stages:
        label = f"{lease_id}/{os.path.basename(stage.dir)}"
        if not wants_recorder(stage):
            continue
        waiting += 1
        got = started(stage, deadline_s=0)  # the W&B run of any run that logged an iteration, ended or not
        if not got or not got[0]:
            print(f"[res] {label}: no W&B run read from its log (none logged, or its host did not answer)",
                  file=sys.stderr)  # fmt: skip
            rc = 1
            continue
        print(f"[res] {label}: arming a recorder for {got[0]}", file=sys.stderr)
        arm(stage, got[0])
        if not wants_recorder(stage) or recorder_state(got[0]).get("kind") in ("recorder_queued", "recorder_started"):
            continue
        rc = 1
    print(f"[res] {waiting} of {len(stages)} run(s) waited on a recorder", file=sys.stderr)
    return rc


def after_launch(stage: Stage, args: argparse.Namespace, script_args: list[str], pools: list) -> int:
    """Confirm the detached train run trains, arm its recorder when it records async, and watch it to its end.

    Returns:
        The launch's exit status: watch_run.sh's, or 1 when the run never logged an iteration.
    """
    where = stage.t.ssh or stage.t.host
    print("[res] waiting for its first training iteration (--no-watch returns at launch)", file=sys.stderr)
    got = started(stage)
    if got is None:
        print(f"[res] FAILED: the run logged no training iteration; log at {where}:{stage.dir}/log", file=sys.stderr)
        sys.stderr.write(_probe(stage, f"tail -n 8 {shlex.quote(stage.dir)}/log"))
        return 1
    run, target = got
    print(f"[res] training toward iteration {target}" + (f" (W&B {run})" if run else ""), file=sys.stderr)
    if eval_mode(script_args) == "async" and not getattr(args, "no_recorder", False):
        if run:
            arm_for(stage, run, args.holder, args.wt, pools)
        else:
            print("[res] NO RECORDER: the run logs to no W&B run, so none can follow it", file=sys.stderr)
    print("[res] watching it to its end (stopping this watch leaves the run running)", file=sys.stderr)
    return watch(stage, run, target, _run_name(script_args, os.path.basename(stage.dir)), holder=args.holder)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)  # a stopped queue still removes its pinned code
    sys.exit(queue_recorder(json.loads(sys.argv[1])))
