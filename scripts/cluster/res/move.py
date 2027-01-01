"""`pls run --move <lease>`: carry a detached train.py run to another card from its next checkpoint.

The run must have been launched by a `pls run` that records its argv in the stage (``pls_argv.json``). The relaunch
trains the code the run ran: worktrees at its recorded commits, whatever the checkouts hold now. The move claims the
target first, waits for a checkpoint newer than any already on W&B, stops the run (keeping the lease when the card
stays the same), relaunches it detached from that checkpoint with the remaining iteration budget, and confirms it
trains past it.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import evaluate as ev
import follow
import leases as ls
import physics_guard
from inventory import MANAGER_DIR, Pool

TRAIN = "scripts/train.py"
RESUME_FLAGS = ("--load_run", "--checkpoint", "--max_iterations", "--resume")
POLL_S = 30.0
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# any W&B host (wandb.ai, or a dedicated one such as forge.coreweave.com/wandb): .../<entity>/<project>/runs/<id>
WANDB_URL = re.compile(r"https://\S+?/[^\s/]+/[^\s/]+/runs/\w+")
ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
STARTED = re.compile(r"started detached on .* \(stage (\S+)\)")
FAILURES = (
    "Traceback",
    "There was an error running python",
    "Could not override",
    "CUDA out of memory",
    "Segmentation fault",
    "Killed",
    "srun: error",
)


def read_stage(stage: ev.Stage, rel: str) -> str | None:
    """A text file of the stage, or None when it is missing."""
    if stage.t.kind == "local":
        path = Path(stage.dir, rel)
        return path.read_text() if path.is_file() else None
    out = stage._ssh(f"cat {shlex.quote(f'{stage.dir}/{rel}')} 2>/dev/null", capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def split_launch(argv: list[str]) -> tuple[list[str], str, list[str]]:
    """The backend options, the script (the last word before ``--``, where `pls run` puts it) and its arguments."""
    i = argv.index("--") if "--" in argv else len(argv)
    if i == 0:
        raise ValueError("the recorded launch names no script")
    old = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    old.add_argument("--project")  # recorded launches can hold this option, which `pls run` no longer takes
    return old.parse_known_args(argv[: i - 1])[1], argv[i - 1], argv[i + 1 :]


def drop_card_selection(opts: list[str]) -> list[str]:
    """The launch options without the card selection, --wt and --detach, which the move sets itself."""
    sel = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("--on", "--lease", "--min-free-gb", "--gpus", "--wt"):
        sel.add_argument(flag)
    sel.add_argument("--pool", action="append")
    sel.add_argument("--wait", nargs="?", const="")
    for flag in ("--any", "--share", "--detach"):
        sel.add_argument(flag, action="store_true")
    return sel.parse_known_args(opts)[1]


def as_it_ran(opts: list[str], stage: ev.Stage) -> list[str]:
    """``opts`` for a relaunch that keeps the run's own data: the cluster's shared data repos are never refused, and a
    run whose launch recorded no robot repo takes the cluster's copy again rather than this workspace's."""
    old = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    old.add_argument("--known-differs", action="append")
    for flag in ("--keep-cluster-data", "--cluster-assets"):
        old.add_argument(flag, action="store_true")
    out = [*old.parse_known_args(opts)[1], "--keep-cluster-data"]
    refs = json.loads(read_stage(stage, "wandb_config.yaml") or "{}").get("pls_refs", {}).get("value", {})
    for repo in (refs.get("shared_data") or {}).values():
        for path in repo.get("cluster_differs") or []:
            out += ["--known-differs", path]
    if not any(repo.endswith("_robots") for repo in refs.get("repos") or {}):
        out.append("--cluster-assets")
    return out


def launch_value(opts: list[str], flag: str) -> str:
    """The value the recorded launch gave ``flag`` ("" when it gave none)."""
    for i, a in enumerate(opts):
        if a == flag and i + 1 < len(opts):
            return opts[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return ""


def load_run_url(url: str) -> str:
    """``url`` as ``https://wandb.ai/<entity>/<project>/runs/<id>``, the form every staged tree's train.py loads from.

    An older tree recognizes only the wandb.ai host, and given another (e.g. forge.coreweave.com/wandb) it trains
    from scratch instead of resuming.
    """
    found = re.search(r"/([^\s/]+)/([^\s/]+)/runs/(\w+)", url)
    return f"https://wandb.ai/{found[1]}/{found[2]}/runs/{found[3]}" if found else url


def drop_resume(args: list[str]) -> list[str]:
    """The script arguments without a previous resume (each of RESUME_FLAGS takes a value)."""
    out, skip = [], False
    for arg in args:
        if skip:
            skip = False
            continue
        flag, eq, _ = arg.partition("=")
        if flag in RESUME_FLAGS:
            skip = not eq
            continue
        out.append(arg)
    return out


def progress(log: str) -> tuple[str, int, int] | None:
    """The run's W&B URL and its last ``Learning iteration k/N`` (k, N), or None before it trains."""
    text = ANSI.sub("", log)
    urls, its = WANDB_URL.findall(text), ITERATION.findall(text)
    if not urls or not its:
        return None
    return urls[-1], int(its[-1][0]), int(its[-1][1])


def unpin(made: list[tuple[str, str]]) -> None:
    """Remove the worktrees :func:`pin_code` made."""
    for main, path in made:
        subprocess.run(["git", "-C", main, "worktree", "remove", "--force", path], capture_output=True)


def pin_code(stage: ev.Stage, tag: str) -> tuple[str, list[tuple[str, str]]]:
    """A worktree set named ``tag`` at the commits the run ran ("" for a --tree run, which reuses its tree).

    Returns:
        The set's name and the (main checkout, worktree) pairs made; exits when the run shipped uncommitted changes
        or a commit is not here, since then its code cannot be rebuilt.
    """
    raw = read_stage(stage, "wandb_config.yaml")
    if raw is None:
        sys.exit("[move] the run recorded no code refs (wandb_config.yaml), so its code cannot be rebuilt")
    refs = json.loads(raw)["pls_refs"]["value"]
    # only a --tree launch reuses its tree (the relaunch keeps --tree); a --wt launch is staged into a tree too, so a
    # recorded tree name alone would relaunch on the default tree, not the run's own code
    launch = json.loads(read_stage(stage, "pls_argv.json") or "[]")
    head = launch[: launch.index("--")] if "--" in launch else launch
    if any(a == "--tree" or a.startswith("--tree=") for a in head):
        return "", []
    if not refs.get("repos"):
        sys.exit("[move] the run recorded no code commits (pls_refs.repos), so its code cannot be rebuilt")
    workspace = ev.local_workspace()
    try:
        code = ev.local_code(workspace, refs.get("wt") or "")
    except SystemExit:  # its set is gone (a resume's pinned set): the recorded commits still rebuild every repo
        code = ev.local_code(workspace, "")
    # local_code has these only while the set has their worktree, which may be gone since the run
    code = {**dict.fromkeys(ev._worktree_env().WT_ONLY_REPOS, ""), **code}
    made: list[tuple[str, str]] = []
    for recorded, ran in refs.get("repos", {}).items():
        repo = _current_repo(recorded)
        if repo not in code and not repo.endswith("_robots"):  # data repos are the cluster's shared copy
            continue
        main = str(Path(workspace, "resources", repo))
        path = str(Path(main, "worktrees", tag))
        if ran.get("dirty"):
            unpin(made)
            sys.exit(f"[move] the run shipped uncommitted changes in {repo}, so its code cannot be rebuilt")
        out = subprocess.run(["git", "-C", main, "worktree", "add", "--detach", path, str(ran.get("commit"))],
                             capture_output=True, text=True)  # fmt: skip
        if out.returncode != 0:
            unpin(made)
            sys.exit(f"[move] cannot check out {repo} at {str(ran.get('commit'))[:8]}: {out.stderr.strip()}")
        made.append((main, path))
    return tag, made


def _current_repo(name: str) -> str:
    """The current name of a recorded ``<project>_tasks`` repo; a renamed repo keeps its history, so old commits check out."""
    if str(MANAGER_DIR / "scripts") not in sys.path:
        sys.path.insert(0, str(MANAGER_DIR / "scripts"))
    from renamed_projects import RENAMED_PROJECTS

    old = name.removesuffix("_tasks")
    return f"{RENAMED_PROJECTS[old]}_tasks" if name.endswith("_tasks") and old in RENAMED_PROJECTS else name


def wandb_checkpoints(url: str) -> dict[int, int]:
    """Iteration -> size of each ``model_<it>.pt`` the W&B run holds."""
    import wandb

    head, _, run_id = url.partition("/runs/")
    entity, project = head.rstrip("/").split("/")[-2:]
    run = wandb.Api().run(f"{entity}/{project}/{run_id.split('/')[0]}")
    found = {}
    for f in run.files():
        if m := re.fullmatch(r"model_(\d+)\.pt", f.name):
            found[int(m.group(1))] = int(f.size or 0)
    return found


def resume_warmup(url: str) -> int:
    """Iterations an off-policy resume of the run collects before it updates (its cfg's resume warm-up), else 0."""
    import wandb

    head, _, run_id = url.partition("/runs/")
    entity, project = head.rstrip("/").split("/")[-2:]
    cfg = wandb.Api().run(f"{entity}/{project}/{run_id.split('/')[0]}").config.get("train_cfg", {})
    if not str(cfg.get("class_name", "")).endswith("OffPolicyRunner"):
        return 0
    return int(cfg.get("resume_warmup_steps_per_env") or 0)


def keep_physics(args: list[str], url: str) -> list[str]:
    """``args`` naming the physics backend the W&B run trained with, so its relaunch keeps it on any code line."""
    if any(arg.startswith("physics=") for arg in args):
        return args
    import wandb

    head, _, run_id = url.partition("/runs/")
    entity, project = head.rstrip("/").split("/")[-2:]
    env_cfg = wandb.Api().run(f"{entity}/{project}/{run_id.split('/')[0]}").config.get("env_cfg", {})
    preset = physics_guard.preset_of(env_cfg)
    return [*args, f"physics={preset}"] if preset else args


def wait_checkpoint(url: str, after: int, deadline: float, poll_s: float = POLL_S) -> int | None:
    """The first checkpoint past ``after`` whose upload finished (its size held over one poll), or None."""
    seen: dict[int, int] = {}
    while time.monotonic() < deadline:
        newer = {k: s for k, s in wandb_checkpoints(url).items() if k > after and s > 0}
        for k in sorted(newer, reverse=True):
            if seen.get(k) == newer[k]:
                return k
        seen = newer
        time.sleep(poll_s)
    return None


def target_lease(to: str, lease_id: str, holder: str, pools: list[Pool]) -> str:
    """The lease the run moves onto: its own (``same``), one the holder has (``lease:<id>``), or a new claim."""
    if to == "same":
        return lease_id
    if to.startswith("lease:"):
        ev._lease_card(to.removeprefix("lease:"), holder, pools)  # exits unless the holder has it
        return to.removeprefix("lease:")
    import res

    ns = argparse.Namespace(
        cards=[to], any=False, count=1, min_free_gb=0, pool=None, holder=holder,
        note=f"move target of {lease_id}", for_=0.0,
    )  # fmt: skip
    (lease, _, _), *_ = res.claim(ns, pools)[0]
    print(f"[move] leased {lease.id}: {lease.card} for the move", file=sys.stderr)
    return lease.id


def target_node(to: str, node: str, gpus: int, lease_id: str, holder: str, pools: list[Pool]) -> str:
    """The node a ``--gpus`` run moves onto: its own (``same``, whose leases the stop keeps) or another one held,
    whose ``gpus`` cards are claimed first so the run never stops without somewhere to go."""
    if to == "same":
        return node
    if to.startswith("lease:"):
        sys.exit(f"[move] a --gpus {gpus} run moves to a node (host:job, as --on takes it), not to one lease")
    import res

    ns = argparse.Namespace(
        cards=[], any=True, count=gpus, within=ev.resolve_on(to, pools), one_host=True, min_free_gb=0, share=False,
        pool=None, holder=holder, note=f"move target of {lease_id}", for_=0.0, wait=None,
    )  # fmt: skip
    for lease, _, _ in res.claim(ns, [p for p in pools if p.kind in ev.SUPPORTED])[0]:
        print(f"[move] leased {lease.id}: {lease.card} for the move", file=sys.stderr)
    return to


def refuse_full_disk(target: str, where: str, holder: str, pools: list[Pool]) -> None:
    """Exit while the run still trains when lease ``target``'s disk has no room to relaunch it."""
    pool, host, gpu, job, uuid = ev._lease_card(target, holder, pools)
    t = ev.make_target(pool, host, gpu, job, uuid)
    if t.kind == "slurm":  # its launches check no disk
        return
    try:
        ev.check_free_disk(t, pool)
    except SystemExit as exc:
        sys.exit(f"{exc}; the run keeps going and {where} stays held")


def recording_lease(stage_dir: str) -> str:
    """A lease that records ``stage_dir`` (each card of a ``--gpus`` run's does)."""
    with ls.locked_store() as leases:
        return next((x.id for x in leases if stage_dir in x.stages or x.stage == stage_dir), "")


def relaunch(
    opts: list[str], script: str, args: list[str], lease_id: str, wt: str, on: str = "", gpus: int = 1
) -> tuple[int, str]:
    """Start the run detached on ``lease_id``, or a ``--gpus`` run on ``on``'s cards (from worktree set ``wt``),
    through `pls run`'s own path; its status and new stage dir."""
    pinned = ["--wt", wt] if wt else []
    # the stopped run's cards may still be draining: a --gpus claim waits for them to free
    where = ["--on", on, "--gpus", str(gpus), "--wait", "10m"] if gpus > 1 else ["--lease", lease_id]
    argv = [*drop_card_selection(opts), *pinned, *where, "--detach", "--no-watch", script, "--", *args]
    out = subprocess.run([sys.executable, ev.__file__, *argv], capture_output=True, text=True)
    sys.stderr.write(out.stderr)
    found = STARTED.findall(out.stderr)
    return out.returncode, found[-1] if found else ""


def confirm(stage: ev.Stage, past: int, deadline: float, poll_s: float = POLL_S) -> str:
    """``ok`` once the relaunched run logs an iteration past ``past``, else the failure or ``timeout``.

    A relaunch whose first iteration is below ``past`` did not load its checkpoint: it is reported, not awaited.
    """
    while time.monotonic() < deadline:
        log = ANSI.sub("", read_stage(stage, "log") or "")
        its = [int(k) for k, _ in ITERATION.findall(log)]
        if its and its[0] < past:
            return f"restarted from iteration {its[0]}: model_{past}.pt was not loaded"
        if any(k > past for k in its):
            return "ok"
        if bad := next((f for f in FAILURES if f in log), None):
            return bad
        time.sleep(poll_s)
    return "timeout"


def manual_steps(lease_id: str, holder: str, state: tuple[str, int, int] | None) -> str:
    """The refusal for a run that records no launch, with the by-hand move its log allows."""
    head = "[move] the run records no launch (pls_argv.json): it predates --move; move it by hand this once:"
    if state is None:
        resume = "--load_run <its W&B run> --checkpoint model_<k>.pt --max_iterations <total - k>"
    else:
        url, _, total = state
        resume = f"--load_run {url} --checkpoint model_<k>.pt --max_iterations {total}-<k>"
    return (
        f"{head}\n  1. once model_<k>.pt is on its W&B run: pls run --stop {lease_id} --holder {shlex.quote(holder)}"
        f" --keep-lease\n  2. pls run --on lease:{lease_id} --detach -- train <its own arguments> {resume}\n"
        "     run 2 in the background: a detached train launch stays on its watch until the run ends (--no-watch"
        " returns at once, with no watch)"
    )


def drop_ended(lease_id: str, t: ev.Target) -> None:
    """Forget the stages of ``lease_id`` whose run already ended, on every lease recording them, so a lease that ran
    an earlier run before its current one still moves."""
    with ls.locked_store() as leases:
        lease = next(x for x in leases if x.id == lease_id)
        stages = list(lease.stages) or ([lease.stage] if lease.stage else [])
    if len(stages) < 2:  # nothing to choose between: the one-run checks below decide
        return
    probe, q = ev.Stage(t), shlex.quote
    # ended: its status is written, its stage was removed, or (SLURM) its runner's heartbeat went stale
    stale = '|| [ -n "$(find {d}/heartbeat -mmin +2 2>/dev/null)" ]' if t.kind == "slurm" else ""
    ended = [d for d in stages if probe.sh(f"[ -f {q(d)}/status ] || [ ! -d {q(d)} ] {stale.format(d=q(d))}") == 0]
    if not ended or len(ended) == len(stages):
        return
    with ls.locked_store() as leases:
        for x in leases:
            if set(x.stages) & set(ended) or x.stage in ended:
                x.stages = [d for d in x.stages if d not in ended]
                x.stage = x.stages[-1] if x.stages else ""
    names = ", ".join(d.rstrip("/").rsplit("/", 1)[-1] for d in ended)
    print(f"[move] lease {lease_id}: dropped the record of runs that already ended ({names})", file=sys.stderr)


def cmd_move(
    lease_id: str, holder: str, to: str, wait_s: float, verify_s: float, pools: list[Pool], watch: bool = True
) -> int:
    """Move the detached train.py run on ``lease_id`` to ``to`` from its next checkpoint, then watch it there.

    Args:
        lease_id: The lease the run holds (its id, or ``lease:<id>``).
        holder: The caller, who must hold it.
        to: ``same`` (the run's own card or cards), ``lease:<id>`` (a card the holder holds) or a card to claim; for
            a ``--gpus`` run, ``same`` or a held node (``host:job``) whose cards are claimed.
        wait_s: How long to wait for the next checkpoint before giving up (the run keeps going).
        verify_s: How long the relaunch has to train past that checkpoint.
        pools: Configured pools.
        watch: Watch the moved run to its end, as a `pls run --detach` launch does.

    Returns:
        The watch's verdict (0 once the moved run finished), or with no watch 0 once the relaunch trains past the
        checkpoint; 1 when it does not (each step says what was left).
    """
    lease_id = lease_id.removeprefix("lease:")
    pool, host, gpu, job, uuid_ = ev._lease_card(lease_id, holder, pools)
    drop_ended(lease_id, ev.make_target(pool, host, gpu, job, uuid_))
    with ls.locked_store() as leases:
        lease = next(x for x in leases if x.id == lease_id)
        recorded = {x.id: list(x.stages) or ([x.stage] if x.stage else []) for x in leases}
        stages = recorded[lease_id]
        group = [i for i, s in recorded.items() if s == stages]  # a --gpus run's cards all record its one stage
        others = [i for i, s in recorded.items() if i not in group and set(s) & set(stages)]
    if len(stages) != 1 or others or ls.is_cpu(lease):
        sys.exit("[move] --move takes a lease with one detached run (not --cpus, or several runs on its cards)")
    stage = ev.Stage(ev.make_target(pool, host, gpu, job, uuid_))
    stage.dir = stages[0]
    raw = read_stage(stage, "pls_argv.json")
    if raw is None:
        sys.exit(manual_steps(lease_id, holder, progress(read_stage(stage, "log") or "")))
    opts, script, args = split_launch(json.loads(raw))
    if not script.replace(":", "/").endswith(TRAIN):
        sys.exit(f"[move] --move moves hcrl_isaaclab's train.py runs; this run is {script}")
    gpus = int(launch_value(opts, "--gpus") or 1)
    if gpus != len(group):
        sys.exit(f"[move] the run was launched with --gpus {gpus}, but {len(group)} lease(s) record it")
    node = launch_value(opts, "--on") if gpus > 1 else ""
    state = progress(read_stage(stage, "log") or "")
    if state is None:
        sys.exit("[move] the run has not logged a W&B run and a learning iteration yet; let it start first")
    url, _, total = state
    wt, made = pin_code(stage, f"move-{lease_id}-{int(time.time())}")
    try:
        opts = as_it_ran(opts, stage)
        new = _move(lease_id, holder, to, wait_s, verify_s, pools, opts, script, args, url, total, wt, node, gpus)
    finally:
        unpin(made)
    if new is None:
        return 1
    moved = progress(read_stage(new, "log") or "")
    if not watch or moved is None:
        return 0
    run = follow.WANDB_RUN.search(moved[0])
    print("[move] watching the moved run to its end (stopping this watch leaves the run running)", file=sys.stderr)
    run_path = "/".join(run.groups()) if run else ""
    return follow.watch(new, run_path, moved[2], follow._run_name(args, new.dir), holder=holder)


def _move(
    lease_id: str, holder: str, to: str, wait_s: float, verify_s: float, pools: list[Pool],
    opts: list[str], script: str, args: list[str], url: str, total: int, wt: str, node: str = "", gpus: int = 1,
) -> ev.Stage | None:  # fmt: skip
    """The move once the run is known movable and its code pinned: claim, wait, stop, relaunch, confirm, recorder.

    Returns:
        The relaunched run's stage once it trains past the checkpoint, else None.
    """
    have = wandb_checkpoints(url)
    # a --gpus run relaunches on a node's cards (claimed, or its own kept); a one-card run on one lease
    on = target_node(to, node, gpus, lease_id, holder, pools) if gpus > 1 else ""
    target = "" if on else target_lease(to, lease_id, holder, pools)
    keep = to == "same" if on else target == lease_id
    where = f"node {on}" if on else f"lease {target}"
    if target:
        refuse_full_disk(target, where, holder, pools)
    print(f"[move] waiting up to {wait_s / 60:g} min for a checkpoint past {max(have, default=-1)} on {url}",
          file=sys.stderr)  # fmt: skip
    ckpt = wait_checkpoint(url, max(have, default=-1), time.monotonic() + wait_s)
    if ckpt is None:
        sys.exit(f"[move] no new checkpoint in {wait_s / 60:g} min; the run keeps going and {where} stays held")
    if ckpt >= total:
        sys.exit(f"[move] the run reached its last checkpoint ({ckpt}/{total}); nothing left to move")
    # an off-policy resume refills its replay buffer for `warmup` iterations on top of --max_iterations, so the run
    # keeps every training update it had left and ends `warmup` iterations later
    warmup = resume_warmup(url)
    left = total - ckpt
    if target:  # again: the disk may have filled during the wait
        refuse_full_disk(target, where, holder, pools)
    print(f"[move] checkpoint model_{ckpt}.pt is on W&B; stopping the run", file=sys.stderr)
    if ev.cmd_stop(lease_id, holder, pools, keep_lease=keep) != 0:
        sys.exit(f"[move] the run did not stop cleanly; nothing relaunched ({where} stays held)")
    resume = ["--load_run", load_run_url(url), "--checkpoint", f"model_{ckpt}.pt", "--max_iterations", str(left)]
    args = keep_physics(drop_resume(args), url)
    rc, new_dir = relaunch(opts, script, [*args, *resume], target, wt, on=on, gpus=gpus)
    if rc != 0 or not new_dir:
        sys.exit(f"[move] the relaunch failed (status {rc}); resume by hand from model_{ckpt}.pt of {url}")
    t_pool, t_host, t_gpu, t_job, t_uuid = ev._lease_card(target or recording_lease(new_dir), holder, pools)
    new = ev.Stage(ev.make_target(t_pool, t_host, t_gpu, t_job, t_uuid))
    new.dir = new_dir
    verdict = confirm(new, ckpt, time.monotonic() + verify_s)
    if verdict != "ok":
        print(f"[move] the relaunch has not trained past {ckpt} ({verdict}); check {new_dir}/log", file=sys.stderr)
        return None
    print(f"[move] moved: training past iteration {ckpt} on {where} (stage {new_dir})", file=sys.stderr)
    if warmup:
        end = total + warmup
        print(
            f"[move] it refills its replay buffer first: updates resume at {ckpt + warmup}, and it ends at {end}",
            file=sys.stderr,
        )
    print(f"[move] the run continues as a new W&B run; its history up to {ckpt} stays in {url}", file=sys.stderr)
    arm_moved_recorder(new, holder, wt, opts, args, pools)
    return new


def arm_moved_recorder(stage: ev.Stage, holder: str, wt: str, opts: list[str], args: list[str], pools: list) -> None:
    """The new W&B run of a moved async run gets its own recorder, as its launch's did (none with --no-recorder)."""
    if follow.eval_mode(args) != "async" or "--no-recorder" in opts:
        return
    moved = progress(read_stage(stage, "log") or "")
    run = follow.WANDB_RUN.search(moved[0]) if moved else None
    if run:
        follow.arm_for(stage, "/".join(run.groups()), holder, wt, pools)
    else:
        print("[move] NO RECORDER: the moved run logs no W&B run yet; `pls run --watch` arms one", file=sys.stderr)


def parser() -> argparse.ArgumentParser:
    """`pls run --move`'s options."""
    p = argparse.ArgumentParser(prog="pls run --move", description=__doc__.split("\n", 1)[0])
    p.add_argument("--move", required=True, metavar="LEASE", help="the lease the detached train.py run holds")
    p.add_argument("--holder", required=True, help="your holder name (must match the lease)")
    p.add_argument(
        "--to",
        required=True,
        help="same (its own card or cards), lease:<id> (a card you hold), a card (host:gpu, host:job:gpu), or for a"
        " --gpus run another held node (host:job)",
    )
    p.add_argument("--wait", type=ev._duration, default=1800.0, help="how long to wait for the next checkpoint")
    p.add_argument("--verify", type=ev._duration, default=1800.0, help="how long the relaunch has to train past it")
    p.add_argument("--no-watch", action="store_true", help="return once the moved run trains, with no watch")
    return p


def main(argv: list[str], pools: list[Pool]) -> int:
    """Parse `pls run --move` and move the run."""
    a: Any = parser().parse_args(argv)
    return cmd_move(a.move, a.holder, a.to, a.wait, a.verify, pools, watch=not a.no_watch)
