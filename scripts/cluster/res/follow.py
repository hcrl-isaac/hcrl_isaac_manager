"""What `pls run --detach` does once a train run starts: confirm it trains, arm its async recorder, then watch it.

The launch stays in the foreground on the watch (scripts/tools/watch_run.sh), so a session that runs it in the
background is woken when the run finishes, stalls, dies, fails or goes unreadable. Stopping the watch leaves the run.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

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
OWN_RECORDER_GB = 6  # free memory a viser recorder needs beside the run it follows: twice the largest seen (2.7)
RECORDER = "hcrl_isaaclab:scripts/video_recorder.py"
RECORDER_KIT = "--kit_args=--/renderer/multiGpu/enabled=false"
RECORDER_START_S = 300  # the recorder's runner starts no Kit: its first W&B sweep comes within a minute or two
RECORDER_FILE = "recorder"  # in a train run's stage: "pending" until a recorder is confirmed, then "<pool> <stage>"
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


def arm_recorder(
    run: str,
    holder: str,
    wt: str,
    pools: list,
    launch: Callable = subprocess.run,
    alive: Callable = recorder_alive,
    own: Stage | None = None,
) -> tuple[str, str]:
    """Start an async recorder that follows ``run`` into W&B on a shared card of a pool with ``recorder_root``.

    Render pools film with RTX; when none can start one, a pool without RTX records viser states, which score alike.
    When no pool can, a SLURM run's recorder rides the run's own card (``own``, its stage), recording viser states.

    Returns:
        ``(pool, stage dir)`` of one that started and swept W&B once, or ``("", why)`` when none did.
    """
    from evaluate import Stage, make_target

    entity, project, run_id = run.split("/")
    why = "no pool with recorder_root could start one"
    rooted = [p for p in pools if p.settings.get("recorder_root")]
    for pool in sorted(rooted, key=lambda p: not p.settings.get("render")):
        video = [RECORDER_KIT] if pool.settings.get("render") else ["--video_format", "viser"]
        cmd = [sys.executable, str(HERE / "evaluate.py"), "--any", "--pool", pool.name, "--share-mine", "--min-free-gb"]
        cmd += [str(RECORDER_GB), "--root", pool.settings["recorder_root"], "--holder", holder, "--detach"]
        cmd += [*(["--wt", wt] if wt else []), RECORDER, "--", "--mode", "async", "--follow", "--only_run", run_id]
        cmd += ["--wandb_project", f"{entity}/{project}", "--device", "{DEVICE}", *video]
        out = launch(cmd, capture_output=True, text=True)
        sys.stderr.write(out.stderr or "")
        found = RECORDER_STARTED.findall(out.stderr or "")
        if out.returncode != 0 or not found:
            continue
        host, gpu, stage_dir = found[-1]
        stage = Stage(make_target(pool, host, int(gpu)))
        stage.dir = stage_dir
        verdict = alive(stage)
        if verdict == "ok":
            return pool.name, stage_dir
        why = f"the one started on {host}:gpu{gpu} (stage {stage_dir}) died: {verdict}"
        print(f"[res] RECORDER FAILED on {pool.name}: {why}", file=sys.stderr)
    lease = _stage_lease(own.dir, holder) if own is not None and own.t.kind == "slurm" else ""
    if lease:  # an out-of-memory card would take the training run down with the recorder: check its room first
        floor = next((p.settings.get("recorder_own_gb") for p in pools if p.name == own.t.pool), None)
        need, free = float(floor or OWN_RECORDER_GB), free_gb(own, pools)
        if free < need:
            got = "could not be read" if free < 0 else f"has {free:.1f} GB free"
            why = f"{why}, and its own card {got}, under the {need:g} GB a recorder needs beside the run"
            lease = ""
    if lease:  # no pool had room: the run's own card has, and a viser recorder there needs no RTX
        cmd = [sys.executable, str(HERE / "evaluate.py"), "--lease", lease, "--holder", holder, "--detach"]
        cmd += [*(["--wt", wt] if wt else []), RECORDER, "--", "--mode", "async", "--follow", "--only_run", run_id]
        cmd += ["--wandb_project", f"{entity}/{project}", "--device", "{DEVICE}", "--video_format", "viser"]
        out = launch(cmd, capture_output=True, text=True)
        sys.stderr.write(out.stderr or "")
        found = RECORDER_STARTED.findall(out.stderr or "")
        if out.returncode == 0 and found:
            rec = Stage(own.t)
            rec.dir = found[-1][2]
            verdict = alive(rec)
            if verdict == "ok":
                return f"its own card ({own.t.host}:gpu{own.t.gpu}, lease {lease})", rec.dir
            why = f"the one started on its own card (stage {rec.dir}) died: {verdict}"
            print(f"[res] RECORDER FAILED on the run's own card: {why}", file=sys.stderr)
    return "", why


def free_gb(stage: Stage, pools: list) -> float:
    """Free GB on the card ``stage``'s run is on, from a fresh probe of its pool (-1 when the card is not listed)."""
    import res

    t = stage.t
    for r in res.probe_all([p for p in pools if p.name == t.pool]):
        for c in r.cards:
            if c.host == t.host and c.index == t.gpu and (not t.job or c.job == t.job):
                return (c.mem_total - c.mem_used) / 1024
    return -1.0


def _stage_lease(stage_dir: str, holder: str) -> str:
    """The id of ``holder``'s lease that records the detached run in ``stage_dir``, else ""."""
    import leases as ls

    with ls.locked_store() as leases:
        return next((x.id for x in leases if x.holder == holder and stage_dir in (*x.stages, x.stage)), "")


def arm_for(stage: Stage, run: str, holder: str, wt: str, pools: list) -> bool:
    """Arm ``stage``'s run a recorder and note it in the stage; say loudly when none starts."""
    on, where = arm_recorder(run, holder, wt, pools, own=stage)
    if on:
        _probe(stage, f"echo {shlex.quote(f'{on} {where}')} > {shlex.quote(stage.dir)}/{RECORDER_FILE}")
        print(f"[res] armed an async recorder for {run} on {on} (stage {where}); it swept W&B", file=sys.stderr)
        return True
    print(f"[res] NO RECORDER: {where}; its evals and videos stay unrecorded until one runs. `pls run --watch"
          f" --holder {shlex.quote(holder)}` tries again", file=sys.stderr)  # fmt: skip
    return False


def wants_recorder(stage: Stage) -> bool:
    """The run asked for an async recorder at launch and none has been confirmed since."""
    return _probe(stage, f"cat {shlex.quote(stage.dir)}/{RECORDER_FILE} 2>/dev/null").strip() == "pending"


def _control_path(ssh_opts: list[str]) -> str:
    """The ControlPath a SLURM login is reached over, so the watch reuses its master instead of a 2FA login."""
    return next((o.split("=", 1)[1] for o in ssh_opts if o.startswith("ControlPath=")), "")


def watch(stage: Stage, run: str, target: int, label: str, launch: Callable = subprocess.run, holder: str = "") -> int:
    """Watch the run's log to its end with watch_run.sh and return its exit status (0 only once it finished).

    A SLURM run its hold's end cut short (walltime, node failure) is resumed on a replacement hold and watched on.
    """
    return resume_cut(stage, _watch_once(stage, run, target, label, launch), label, launch, holder)


def resume_cut(stage: Stage, rc: int, label: str, launch: Callable, holder: str) -> int:
    """Resume a SLURM run that ended with ``rc`` if its hold's end cut it, and watch the resumed run on."""
    while rc != 0 and holder and stage.t.kind == "slurm":
        import resume

        new = resume.after_cut(stage, holder, label)
        if new is None:
            return rc
        got = started(new)
        if got is None:
            return rc
        stage, (run, target) = new, got
        rc = _watch_once(stage, run, target, label, launch)
    return rc


def _watch_once(stage: Stage, run: str, target: int, label: str, launch: Callable) -> int:
    log = f"{stage.dir}/log" if stage.t.kind == "local" else f"{stage.t.ssh}:{stage.dir}/log"
    status = ["--status", f"{stage.dir}/status"]  # the runner's exit code, on the log's host
    env = dict(os.environ)
    if path := _control_path(stage.t.ssh_opts if stage.t.kind == "slurm" else []):
        env["WATCH_RUN_CONTROL_PATH"] = path
    cmd = ["bash", str(WATCH), *(["--wandb", run] if run else []), *status, label, log, str(target)]
    return launch(cmd, env=env).returncode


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
    launch: Callable = subprocess.run,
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
