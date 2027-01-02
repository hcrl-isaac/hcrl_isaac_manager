"""`pls run --on <card>`: run a one-off script on a leased GPU, with its checkpoints and code.

Local and ssh pools run the workspace's ilab python on the box. A SLURM card is one of a held dev sentinel's: the
script runs in the container through a `develop exec` step on that job, against the cluster's newest `default` tree,
or a tree of the ``--wt`` repos over it.
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
import posixpath
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import checkpoints as ck
import detach
import follow
import leases as ls
import physics_guard
import prune
from inventory import (
    MANAGER_DIR,
    RES_DIR,
    Pool,
    free_disk_command,
    min_free_disk_gb,
    profile_value,
    ssh_pool_of,
    ssh_scratch,
)
from probe import MASTER_OPTS, SSH_OPTS, box_cpu_state, label_profiles
from sshslot import SSH

CLUSTER_DEV = MANAGER_DIR / "scripts" / "cluster" / "cluster_dev" / "cluster_dev.sh"
SUPPORTED = ("local", "ssh", "slurm")
# where node_exec binds the cluster checkout's artifacts/ inside the container, and the container's interpreter
CONTAINER_ARTIFACTS = "/workspace/artifacts"
CONTAINER_PYTHON = "/isaac-sim/python.sh"
CONTAINER_TMP = "/tmp/res-eval"  # in the container's /tmp, the step's own node-local dir (develop exec --own-tmp)
CKPT_CACHE = Path.home() / ".cache" / "hcrl_res" / "checkpoints"
SLOT_DIR = Path.home() / ".cache" / "hcrl_res" / "ssh-slots"
# launches at once over one SLURM login's SSH master: its sshd caps sessions per connection (MaxSessions, often 10)
LAUNCH_SLOTS = 4
TRACEBACK = "Traceback (most recent call last)"
TIMED_OUT = 124
DEFAULT_STALL_S = 900.0  # an attached run's --stall when none is given
LIMIT_GRACE_S = 120  # a foreground run's runner-side limit trails its --timeout by this much
# Isaac Lab prints this once the env's sim is torn down; a run still alive and silent SHUTDOWN_S after it hangs in
# Kit's shutdown with its work done, so its runner ends it as finished
SIM_CLEARED = "SimulationContext cleared"
SHUTDOWN_S = 120
# train.py's W&B finish can upload silently after its env closes (its watch judges its end); video_recorder.py starts
# no Kit itself, so the line in its log is a failed worker's, printed before a silent retry
NO_SHUTDOWN_CHECK = ("train.py", "video_recorder.py")
ILAB_PYTHON = "3.12"  # an Isaac Lab 3 ilab's Python; the Isaac Lab 2 one was 3.11
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class Target:
    """Where the script runs: one card of a local or ssh pool, or of a SLURM job's node.

    Args:
        pool: Pool name (for slurm, the cluster profile).
        kind: ``local``, ``ssh`` or ``slurm``.
        host: Host name as the probe reports it.
        gpu: Physical GPU index.
        ssh: ``user@fqdn`` for ssh pools, the login node for slurm, "" for local.
        workspace: Manager checkout on the target (holds ilab/ and the asset repos; the cluster checkout for slurm).
        scratch: Per-box scratch dir that stage dirs and code snapshots go under.
        pin: ``cvd`` masks CUDA_VISIBLE_DEVICES to the card; ``device`` leaves it unmasked and the script
            selects the card from RES_EVAL_DEVICE.
        job: The SLURM job (a held dev sentinel) whose node the card is on.
        uuid: The card's GPU UUID, which pins it where CUDA's device numbering may differ from the probe's.
        extra_uuids: The other cards of a multi-GPU run (``--gpus``), on the same node.
        cores: A CPU-only run's cores of an ssh box (``--cpus``, a taskset list); it then has no card (gpu -1).
    """

    pool: str
    kind: str
    host: str
    gpu: int
    ssh: str = ""
    workspace: str = ""
    scratch: str = ""
    pin: str = "cvd"
    job: str = ""
    uuid: str = ""
    extra_uuids: tuple[str, ...] = ()
    cores: str = ""

    @property
    def where(self) -> str:
        """The card (``host:gpuN``), or a CPU run's cores, for messages."""
        if self.cores:
            return f"{self.host} ({len(ls.parse_cores(self.cores))} cores {self.cores}, no GPU)"
        return f"{self.host}:gpu{self.gpu}"

    @property
    def uuids(self) -> tuple[str, ...]:
        """Every card of the run, the first one first."""
        return (self.uuid, *self.extra_uuids)

    @property
    def ssh_opts(self) -> list[str]:
        """ssh options: a SLURM login only over its existing master (a new connection would need 2FA)."""
        return [*MASTER_OPTS, *SSH_OPTS] if self.kind == "slurm" else list(SSH_OPTS)


class LaunchSlot:
    """One of a SLURM login's few concurrent launches, so they never outnumber its SSH master's sessions."""

    def __init__(self, login: str, slots: int = LAUNCH_SLOTS) -> None:
        self.login, self.slots, self.fd = login, max(1, slots), None

    def acquire(self, poll_s: float = 2.0) -> LaunchSlot:
        """Take a free slot, waiting (and saying so once) while every slot is taken."""
        d = SLOT_DIR / self.login.replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        said = False
        while True:
            for i in range(self.slots):
                fd = os.open(d / f"slot{i}", os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    continue
                self.fd = fd
                return self
            if not said:
                print(
                    f"[res] {self.slots} launches (or attached runs, which keep theirs while they run) are using"
                    f" {self.login}'s SSH connection, which takes few sessions at once; waiting for one to finish",
                    file=sys.stderr,
                )
                said = True
            time.sleep(poll_s)

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


_EXPLAINED: set[str] = set()


def explain_ssh_failure(t: Target) -> None:
    """Name why ssh to a SLURM login failed (once per login): its master is down, or it had no free session."""
    if t.ssh in _EXPLAINED:
        return
    _EXPLAINED.add(t.ssh)
    up = subprocess.run([SSH, *t.ssh_opts, "-O", "check", t.ssh], capture_output=True).returncode == 0
    if up:
        print(
            f"[res] {t.ssh}'s SSH connection is up but had no free session (its sshd's MaxSessions), so ssh tried a"
            " new login, which needs 2FA: that is the 'Permission denied (keyboard-interactive)'. Too many sessions"
            " use it at once (launches, watches, shells); retry when fewer run.",
            file=sys.stderr,
        )
    else:
        print(f"[res] {t.ssh}'s SSH connection is down: reopen it with `pls connect --on <cluster>`", file=sys.stderr)


def local_workspace() -> str:
    """The manager checkout holding resources/: this tree, or the main checkout when run from a worktree."""
    if (MANAGER_DIR / "resources").is_dir():
        return str(MANAGER_DIR)
    out = subprocess.run(
        ["git", "-C", str(MANAGER_DIR), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return str(Path(out).parent) if out else str(MANAGER_DIR)


def own_card(on: str, holder: str) -> str:
    """``on`` with the job of ``holder``'s lease filled in, since ``host:gpu`` may match a card in each of two jobs."""
    parts = on.split(":")
    if len(parts) not in (2, 3) or not parts[-1].isdigit():
        return on
    card, job = f"{parts[0]}:{parts[-1]}", parts[1] if len(parts) == 3 else ""
    with ls.locked_store() as leases:
        # a SLURM lease records its card as a label, `host:gpu (job J)`
        mine = [
            x
            for x in leases
            if x.holder == holder and x.card.split(" ")[0] == card and not x.cpus and (not job or x.job == job)
        ]
    return f"{parts[0]}:{mine[0].job}:{parts[-1]}" if len(mine) == 1 and mine[0].job else on


def make_target(pool: Pool, host: str, gpu: int, job: str = "", uuid: str = "") -> Target:
    """Target for one card; refuses pools whose backend `eval` cannot run on yet.

    Args:
        pool: The card's pool (for a SLURM card, the cluster profile).
        host: Host name from the probe.
        gpu: Physical GPU index.
        job: The SLURM job holding the card.
        uuid: The card's GPU UUID.

    Returns:
        The target, with workspace, scratch and pin from the pool settings or their defaults.
    """
    if pool.kind not in SUPPORTED:
        hint = {"ray": "use `pls run --on ray -- <repo>/<script>.py` (Ray queues it until a GPU frees)"}
        sys.exit(f"[res] eval does not run on {pool.kind} pools yet; {hint.get(pool.kind, 'pick another card')}")
    s = pool.settings
    if pool.kind == "slurm":
        if not job or not uuid:
            sys.exit(f"[res] {host}:{gpu} on {pool.name}: eval runs only on a card of a running job")
        remote = profile_value(pool.name, "CLUSTER_ISAACLAB_DIR")
        if not remote:
            sys.exit(f"[res] cluster profile {pool.name} sets no CLUSTER_ISAACLAB_DIR")
        login = s.get("login") or profile_value(pool.name, "CLUSTER_LOGIN")
        return Target(pool.name, "slurm", host, gpu, login, remote, f"{remote}/artifacts", "cvd", job, uuid)
    pin = s.get("pin", "cvd")
    if pin not in ("cvd", "device"):
        sys.exit(f"[res] pool {pool.name}: pin must be 'cvd' or 'device', not {pin!r}")
    if pool.kind == "local":
        ws = s.get("workspace") or local_workspace()
        scratch = s.get("scratch", f"{Path.home()}/tmp")
        return Target(pool.name, "local", host, gpu, workspace=ws, scratch=scratch, pin=pin, uuid=uuid)
    user = s.get("user") or os.environ.get("LARG_USER", "")
    if not user:
        sys.exit(f"[res] no ssh user for pool {pool.name}: set user under [compute.{pool.name}] in compute.local.toml")
    fqdn = host if "." in host or not s.get("domain") else f"{host}.{s['domain']}"
    return Target(
        pool.name,
        "ssh",
        host,
        gpu,
        ssh=f"{user}@{fqdn}",
        workspace=s.get("workspace", f"/var/local/{user}/hcrl_isaac_manager"),
        scratch=ssh_scratch(pool, user),
        pin=pin,
        uuid=uuid,
    )


def pool_timeout(pool: Pool, timeout: float) -> float:
    """The run's timeout under its pool's ``max_hours``: refuses a longer one, and gives a run without one the cap.

    Args:
        pool: The card's pool.
        timeout: The run's ``--timeout`` in seconds (0 = none).

    Returns:
        The timeout to run with, in seconds.
    """
    hours = pool.settings.get("max_hours")
    if not hours:
        return timeout
    cap = float(hours) * 3600
    if timeout > cap:
        sys.exit(
            f"[res] --timeout {timeout / 3600:g}h is over pool {pool.name}'s max_hours {hours}: pass at most {hours}h"
        )
    if not timeout:
        print(
            f"[res] pool {pool.name} caps runs at max_hours {hours}: running with --timeout {hours}h", file=sys.stderr
        )
    return timeout or cap


def resolve_root(t: Target, root: str) -> str:
    """The ``--root`` install on an ssh box: a bare name sits beside the box's workspace; refused if it has no venv.

    A kit-less root (no Isaac Sim in its venv) is warned about, since only Newton runs without Kit work there.

    Args:
        t: The ssh target.
        root: ``--root`` as given: an absolute path, or a name such as ``isaac3-v300``.

    Returns:
        The root's absolute path on the box.
    """
    path = root if root.startswith("/") else f"{os.path.dirname(t.workspace.rstrip('/'))}/{root}"
    venv = shlex.quote(f"{path}/venv")
    kit = f"ls {venv}/lib/python3*/site-packages/isaacsim/__init__.py > /dev/null 2>&1"
    ok = _ssh_rc(t, f"[ -x {venv}/bin/python ] || exit 3; {kit} || exit 4")
    if ok == 255:
        sys.exit(f"[res] could not reach {t.host} to check --root {path}: nothing staged")
    if ok == 4:
        print(
            f"[res] WARNING: --root {path} on {t.host} is kit-less (no Isaac Sim in its venv): PhysX, AppLauncher and"
            " Kit rendering fail there; only Newton runs without Kit work",
            file=sys.stderr,
        )
    elif ok != 0:
        sys.exit(
            f"[res] --root {root}: {t.host} has no {path}/venv/bin/python (ls {os.path.dirname(path)} lists roots)"
        )
    return path


def refuse_isaac_lab_2(t: Target, pool: Pool) -> None:
    """Refuse an ssh run with no ``--root``/``--venv`` when the box workspace's ilab is not Isaac Lab 3's (Python 3.12).

    Such a run would start on the box's older ilab and only fail late, on an Isaac Lab 3 import.
    """
    rc = _ssh_rc(t, f"[ -d {shlex.quote(t.workspace)}/ilab/lib/python{ILAB_PYTHON} ]")
    if rc in (0, 255):  # unreachable: staging reports it
        return
    hint = f" (pool {pool.name}'s recorder_root is {r})" if (r := pool.settings.get("recorder_root")) else ""
    sys.exit(
        f"[res] {t.host}'s workspace ilab ({t.workspace}/ilab) is not an Isaac Lab 3 venv (no python"
        f"{ILAB_PYTHON}): pass --root <an Isaac Lab 3 install root on {t.host}>{hint}"
    )


def _ssh_rc(t: Target, cmd: str) -> int:
    """Exit code of ``cmd`` on the ssh target (255 when it could not be reached)."""
    try:
        return subprocess.run([SSH, *t.ssh_opts, t.ssh, cmd], capture_output=True, timeout=60).returncode
    except subprocess.TimeoutExpired:
        return 255


def check_free_disk(t: Target, pool: Pool) -> None:
    """Refuse to stage when the filesystem holding the target's scratch dir has less free than the pool's minimum."""
    need = min_free_disk_gb(pool)
    if not need:
        return
    df = free_disk_command(t.scratch)
    cmd = ["bash", "-c", df] if t.kind == "local" else [SSH, *t.ssh_opts, t.ssh, df]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except subprocess.TimeoutExpired:
        out = ""
    if not out.isdigit():
        sys.exit(
            f"[res] could not read the free disk under {t.scratch} on {t.host} (pool min_free_disk_gb): nothing staged"
        )
    free = int(out) / 1024**2
    if free < need:
        if t.kind == "ssh":  # a full box would otherwise never be pruned: no launch gets as far as staging
            prune_ssh_runs(t, force=True)
        sys.exit(
            f"[res] {t.host} has {free:.1f} GB free under {t.scratch}, below the pool's min_free_disk_gb {need:.10g}: nothing staged"
        )


def parse_env(pairs: list[str]) -> dict[str, str]:
    """``KEY=VAL`` pairs as a dict; exits on a malformed one before anything is claimed."""
    out = {}
    for pair in pairs:
        key, sep, val = pair.partition("=")
        if not sep or not _ENV_KEY.match(key):
            sys.exit(f"[res] --env {pair!r}: expected KEY=VALUE")
        out[key] = val
    return out


def fill_checkpoints(script_args: list[str], paths: dict[str, str]) -> list[str]:
    """The script's arguments with each ``{NAME}`` replaced by checkpoint NAME's path on the target.

    The path is the value ``$NAME`` holds, for a script that takes it as an argument; braces naming no checkpoint
    stay as written.
    """
    filled = []
    for arg in script_args:
        for name, path in paths.items():
            arg = arg.replace("{" + name + "}", path)
        filled.append(arg)
    return filled


_CUDA = re.compile(r"\bcuda:(\d+)\b")


def run_device(t: Target) -> str:
    """The torch device the leased card is inside the run: cuda:0 where CUDA_VISIBLE_DEVICES pins it (SLURM, cvd
    boxes), else its own index (device-pinned boxes, where every card stays visible)."""
    return "cuda:0" if t.kind == "slurm" or t.pin == "cvd" else f"cuda:{t.gpu}"


def fill_device(script_args: list[str], t: Target, launcher: bool = False) -> list[str]:
    """The script's arguments with ``{DEVICE}`` replaced by the leased card's device; exits on any other ``cuda:N``.

    Boxes pin a card differently (CUDA_VISIBLE_DEVICES or not), so a hand-written ``cuda:N`` is wrong on some of them:
    an invalid ordinal, or silently another user's card.

    Args:
        script_args: The script's arguments.
        t: The run's target.
        launcher: The script takes Isaac Lab's launcher arguments; where every card stays visible, one given no
            ``--device`` gets the leased card's (its default, cuda:0, is another card).
    """
    if t.cores:
        refuse_device(script_args)
        return list(script_args)
    device = run_device(t)
    filled = [arg.replace("{DEVICE}", device) for arg in script_args]
    if launcher and device != "cuda:0" and not any(a == "--device" or a.startswith("--device=") for a in filled):
        filled = ["--device", device, *filled]
    if wrong := sorted({f"cuda:{n}" for arg in filled for n in _CUDA.findall(arg)} - {device}):
        sys.exit(
            f"[res] the script arguments name {', '.join(wrong)}, but the leased card is {device} inside this run on"
            f" {t.host} ({'CUDA_VISIBLE_DEVICES pins it' if device == 'cuda:0' else 'every card stays visible'});"
            " write {DEVICE} instead (e.g. --device {DEVICE}) and pls run fills it in"
        )
    return filled


RTX_RECORDERS = ("video_recorder.py", "video_logger.py")
UNRENDERED_FORMATS = ("viser", "none")  # a state recording, or a score with no clip: neither films the viewport
# cards whose Kit RTX viewport films an empty scene ("RTX drew N frames without the scene"); A100s do render here
NO_RTX_MODELS = ("GB200",)


def refuse_unrenderable(script: str, script_args: list[str], pool: Pool, model: str) -> None:
    """Exit before anything is staged when an RTX recording pass would run on a card Kit cannot film on.

    A pool's ``render`` setting decides when it is set; otherwise the card's model does (``NO_RTX_MODELS``). A
    ``--video_format viser`` or ``none`` pass films no frames and runs anywhere.
    """
    if os.path.basename(script) not in RTX_RECORDERS:
        return
    pairs = {f"{a}={b}" for a, b in itertools.pairwise(script_args) if a == "--video_format"}
    if pairs.union(script_args) & {f"--video_format={f}" for f in UNRENDERED_FORMATS}:
        return
    render = pool.settings.get("render")
    if render is False or (render is not True and any(m in model for m in NO_RTX_MODELS)):
        sys.exit(
            f"[res] {os.path.basename(script)} films Kit's RTX viewport, which draws an empty scene on"
            f" {model or pool.name}, so its evals and videos would never upload: run it on a pool with"
            " render = true (`pls res pools`), record states with --video_format viser, or score with no video"
            " with --video_format none"
        )


def wants_async_recorder(args: argparse.Namespace, script: str, run_args: list[str]) -> bool:
    """A detached train.py launch whose evals and videos an async recorder makes."""
    return (
        bool(args.detach)
        and not args.cmd
        and os.path.basename(script) == "train.py"
        and follow.eval_mode(run_args) == "async"
        and not getattr(args, "no_recorder", False)
    )


def refuse_device(script_args: list[str]) -> None:
    """Exit when a ``--cpus`` run's arguments name ``{DEVICE}``: it leases no card, so there is none to fill in."""
    if any("{DEVICE}" in arg for arg in script_args):
        sys.exit(
            "[res] --cpus runs on no card (CUDA_VISIBLE_DEVICES is empty), so {DEVICE} has nothing to name: pass the"
            " script's CPU device instead (e.g. --device cpu)"
        )


def parse_checkpoints(specs: list[str]) -> list[ck.CheckpointRef]:
    """Parsed ``--checkpoint`` specs; exits on a bad or duplicate name before anything is claimed."""
    refs = []
    for spec in specs:
        try:
            refs.append(ck.parse(spec))
        except ValueError as exc:
            sys.exit(f"[res] --checkpoint {exc}")
    names = [r.name for r in refs]
    if len(set(names)) != len(names):
        sys.exit(f"[res] --checkpoint names must differ (got {', '.join(names)}); use NAME=<ref>")
    return refs


def wandb_env() -> dict[str, str]:
    """W&B credentials from scripts/.env.wandb (KEY=VAL lines), falling back to the caller's environment."""
    env = {k: os.environ[k] for k in ("WANDB_API_KEY", "WANDB_USERNAME", "WANDB_ENTITY") if os.environ.get(k)}
    path = Path(local_workspace()) / "scripts" / ".env.wandb"
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, val = line.strip().removeprefix("export ").partition("=")
            if sep and _ENV_KEY.match(key):
                env[key] = val.strip().strip("'\"")
    return env


def fetch_checkpoint(ref: ck.CheckpointRef) -> str:
    """Local path of a checkpoint: the given path, or a W&B download into the manager box's cache."""
    if ref.local:
        return ref.local
    ws = local_workspace()
    py = os.path.join(ws, "ilab", "bin", "python")
    cmd = [py, str(RES_DIR / "checkpoints.py"), os.path.join(ws, "resources", "hcrl_isaaclab"), str(CKPT_CACHE)]
    print(f"[res] fetching {ref.name} from W&B run {ref.run_path} {ref.model or '(latest)'}", file=sys.stderr)
    res = subprocess.run(
        [*cmd, ref.run_path, ref.model], capture_output=True, text=True, env={**os.environ, **wandb_env()}
    )
    lines = res.stdout.strip().splitlines()
    if res.returncode != 0 or not lines or not os.path.isfile(lines[-1]):
        sys.exit(f"[res] could not fetch {ref.name} ({ref.run_path}): {(res.stderr.strip().splitlines() or ['?'])[-1]}")
    return lines[-1]


DATA_REPOS = ("motion_datasets",)  # data repos besides the *_robots asset repos: on no PYTHONPATH
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def _is_data(repo: str) -> bool:
    return repo in DATA_REPOS or repo.endswith("_robots")


def importable_assets(workspace: str) -> list[str]:
    """Asset repos (``*_robots``) that are also Python packages (a ``pyproject.toml`` or ``setup.py``).

    A run imports these from the target's copy, so they go on its PYTHONPATH rather than relying on an editable
    install in the target's venv.

    Args:
        workspace: Manager checkout whose resources/ holds the repos.
    """
    resources = os.path.join(workspace, "resources")
    if not os.path.isdir(resources):
        return []
    return [
        repo
        for repo in sorted(os.listdir(resources))
        if repo.endswith("_robots")
        and any(os.path.isfile(os.path.join(resources, repo, f)) for f in ("pyproject.toml", "setup.py"))
    ]


def local_data(workspace: str, wt: str) -> dict[str, str]:
    """The data and asset repos (``motion_datasets``, ``*_robots``) that the worktree set ``wt`` has a worktree of.

    Args:
        workspace: Manager checkout whose resources/ holds the repos.
        wt: Worktree-set name, or "" for none.

    Returns:
        Repo name -> worktree path; the rest come from the target's own copies.
    """
    resources = os.path.join(workspace, "resources")
    if not wt or not os.path.isdir(resources):
        return {}
    return {
        repo: os.path.join(resources, repo, "worktrees", wt)
        for repo in sorted(os.listdir(resources))
        if _is_data(repo) and os.path.isdir(os.path.join(resources, repo, "worktrees", wt))
    }


def lfs_pointers(src: str) -> list[str]:
    """Files of a checkout that are git-lfs pointers rather than their content (relative paths)."""
    found = []
    for rel in code_files(src):
        path = os.path.join(src, rel.decode())
        with contextlib.suppress(OSError):
            if os.path.isfile(path) and os.path.getsize(path) <= 1024:
                with open(path, "rb") as f:
                    if f.read(len(_LFS_POINTER)) == _LFS_POINTER:
                        found.append(rel.decode())
    return found


TOOL_REPOS = ("hcrl_sim2real",)  # package repos every card run ships, besides workspace_repos()


def sibling_args(specs: list[str], workspace: Iterable[str] = ()) -> dict[str, tuple[str, str]]:
    """``--with <repo>=<path>`` -> repo name -> (local checkout, the ``<REPO>_ROOT`` variable the run finds it by).

    Args:
        specs: The ``--with`` values.
        workspace: The workspace's repo names, refused here (another checkout of one goes through ``--wt``).

    Returns:
        Repo name -> (absolute local path, its variable).
    """
    found = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if name in workspace:  # its imports would still resolve to the staged workspace copy
            sys.exit(f"[res] --with {spec}: {name} is a workspace repo; run another checkout of it with --wt")
        if not path:
            sys.exit(f"[res] --with {spec}: give its checkout as {name}=<path>")
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(os.path.join(path, ".git")) and not os.path.isfile(os.path.join(path, ".git")):
            sys.exit(f"[res] --with {spec}: {path} is not a git checkout")
        found[name] = (path, f"{re.sub(r'[^A-Za-z0-9]', '_', name).upper()}_ROOT")
    return found


def local_code(workspace: str, wt: str) -> dict[str, str]:
    """The repos a run ships as code (core, RL package, ``*_tasks``, ``TOOL_REPOS``, ``DEPLOY_REPOS``, and a
    ``WT_ONLY_REPOS`` repo the set has a worktree of), as worktree-set or main checkout paths.

    Args:
        workspace: Manager checkout whose resources/ holds the repos.
        wt: Worktree-set name, or "" for the main checkouts.

    Returns:
        Repo name -> path; asset repos (``*_robots``) are left to the target's own copies.
    """
    wenv = _worktree_env()
    workspace_repos, WT_ONLY_REPOS, DEPLOY_REPOS = wenv.workspace_repos, wenv.WT_ONLY_REPOS, wenv.DEPLOY_REPOS

    resources = os.path.join(workspace, "resources")
    code, overridden = {}, False
    for repo in [*workspace_repos(resources), *TOOL_REPOS, *DEPLOY_REPOS]:
        main = os.path.join(resources, repo)
        if repo.endswith("_robots") or not os.path.isdir(main):
            continue
        wdir = wenv.set_worktree(resources, repo, wt)
        overridden |= bool(wdir)
        code[repo] = wdir or main
    for repo in WT_ONLY_REPOS:  # without its worktree in the set, only a TOOL_REPOS one ships
        wdir = os.path.join(resources, repo, "worktrees", wt) if wt else ""
        if wdir and os.path.isdir(wdir):
            code[repo], overridden = wdir, True
    if wt and not overridden and not local_data(workspace, wt):
        sys.exit(f"[res] --wt {wt}: no repo under {resources} has worktrees/{wt}")
    wenv.note_unused(resources, wt, {**code, **local_data(workspace, wt)})
    return code


def _worktree_env() -> ModuleType:
    """``scripts/worktree_env.py`` of this checkout (the repo layouts a run's PYTHONPATH follows)."""
    if str(MANAGER_DIR / "scripts") not in sys.path:
        sys.path.insert(0, str(MANAGER_DIR / "scripts"))
    import worktree_env

    return worktree_env


def _git(src: str, *args: str) -> bytes:
    return subprocess.run(["git", "-C", src, *args], capture_output=True, check=True).stdout


def _head(src: str) -> str:
    """The commit a checkout has checked out."""
    return _git(src, "rev-parse", "HEAD").decode().strip()


@contextlib.contextmanager
def clean_head(src: str) -> Iterator[str]:
    """A temporary detached worktree of ``src`` at its HEAD: the committed code, none of the checkout's own edits."""
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"res-eval-head-{uuid.uuid4().hex[:8]}")
    _git(src, "worktree", "add", "-q", "--detach", tmp, "HEAD")
    try:
        yield tmp
    finally:
        subprocess.run(["git", "-C", src, "worktree", "remove", "--force", tmp], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def code_files(src: str) -> list[bytes]:
    """Tracked and untracked non-ignored files of a checkout that exist on disk (relative, as git lists them)."""
    files = _git(src, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\0")
    return [f for f in files if f and os.path.lexists(os.path.join(src, f.decode()))]


def _changed_paths(status: bytes) -> list[bytes]:
    """Paths in ``git status --porcelain=v1 -z`` output; a rename or copy counts once (its source entry is skipped)."""
    entries, paths, skip = status.split(b"\0"), [], False
    for entry in entries:
        if skip:
            skip = False
            continue
        if len(entry) > 3:
            paths.append(entry[3:])
            skip = entry[:1] in (b"R", b"C")
    return paths


def code_fingerprint(src: str) -> tuple[str, str]:
    """Content fingerprint of a checkout, and its commit and dirty count for the stage MANIFEST.

    Args:
        src: A git checkout or worktree.

    Returns:
        The fingerprint (HEAD tree, status, and the content, mode or link target of every changed path) and a
        ``<commit> dirty=<n>`` description.
    """
    tree = _git(src, "rev-parse", "HEAD^{tree}").strip()
    status = _git(src, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    h = hashlib.sha256(tree + b"\0" + status)
    changed = _changed_paths(status)
    for rel in sorted(changed):
        path = os.path.join(src, rel.decode())
        if os.path.islink(path):
            h.update(os.readlink(path).encode())
        elif os.path.isfile(path):
            h.update(oct(os.stat(path).st_mode).encode() + Path(path).read_bytes())
    commit = _git(src, "rev-parse", "--short", "HEAD").decode().strip()
    return h.hexdigest()[:12], f"{commit} dirty={len(changed)}"


def git_ref(src: str) -> dict | None:
    """A checkout's full commit and count of uncommitted paths, or None when it is not a git checkout."""
    try:
        status = _git(src, "status", "--porcelain=v1", "-z", "--untracked-files=all")
        return {"commit": _head(src), "dirty": len(_changed_paths(status))}
    except (subprocess.CalledProcessError, OSError):
        return None


def dirty_worktrees(workspace: str, wt: str) -> list[str]:
    """The worktree set's checkouts with uncommitted changes, as ``<repo> (<n> changed)``.

    A run ships them as they are on disk, so its recorded commits would not restage the code it ran.

    Args:
        workspace: Manager checkout whose resources/ holds the repos.
        wt: Worktree-set name.
    """
    resources = os.path.join(workspace, "resources")
    dirty = []
    for repo, src in {**local_code(workspace, wt), **local_data(workspace, wt)}.items():
        if os.path.realpath(src) == os.path.realpath(os.path.join(resources, repo)):
            continue  # a main checkout ships at its HEAD commit, its edits left behind
        ref = git_ref(src)
        if ref and ref["dirty"]:
            dirty.append(f"{repo} ({ref['dirty']} changed)")
    return dirty


def local_data_in_place(data: dict[str, str], workspace: str) -> dict[str, str]:
    """A local run reads data repos from ``<workspace>/resources/`` in place, so its worktrees must match them.

    Args:
        data: Data repo name -> worktree path.
        workspace: The local workspace.

    Returns:
        Nothing left to ship; exits when a worktree's content differs from the workspace's copy, or either has
        uncommitted edits.
    """

    def tree(src: str) -> bytes:  # the content, so a squash merge of the worktree's branch counts as the same
        try:
            return _git(src, "show", "-s", "--format=%T", "HEAD").strip()
        except (subprocess.CalledProcessError, OSError):
            return b""

    def ref(src: str) -> dict | None:  # its repo worktrees and session state are no edit a run would read
        try:
            status = _git(src, "status", "--porcelain=v1", "-z", "--untracked-files=all")
            edits = [p for p in _changed_paths(status) if not p.startswith((b"worktrees/", b".claude/"))]
            return {"commit": _head(src), "dirty": len(edits)}
        except (subprocess.CalledProcessError, OSError):
            return None

    def mark(r: dict | None) -> str:
        return f"{r['commit'][:7]}{' dirty' if r['dirty'] else ''}" if r else "?"

    differ = []
    for repo, src in data.items():
        main_src = os.path.join(workspace, "resources", repo)
        wt, main = ref(src), ref(main_src)
        if not wt or not main or wt["dirty"] or main["dirty"] or not tree(src) or tree(src) != tree(main_src):
            differ.append(f"{repo} (worktree {mark(wt)}, resources/ at {mark(main)})")
    if differ:
        sys.exit(
            f"[res] a local run reads data repos from resources/ in place, but the --wt set's differ: {'; '.join(differ)}."
            " Commit and bring resources/ to that commit, or run on an ssh box, which ships the worktree"
        )
    print(f"[res] --wt data repos {', '.join(data)} match resources/: read in place", file=sys.stderr)
    return {}


def _describe(src: str) -> str:
    """A checkout's commit and dirty count, or a note when it is not a git checkout."""
    try:
        return code_fingerprint(src)[1]
    except (subprocess.CalledProcessError, OSError):
        return "(not a git checkout)"


TOOL_VENV_PYTHON = ILAB_PYTHON  # a tool venv's python unless its repo's [tool.pls.venv.<extra>] sets one


def tool_venv(spec: str, code: dict[str, str], scratch: str) -> tuple[str, list[str], str]:
    """The target dir and requirements of a ``<repo>[<extra>]`` tool venv, read from the local repo's pyproject.

    Only the extra's list is installed, not the repo's ``[project] dependencies`` (hcrl_sim2real's pull torch, whose
    CUDA wheels the tool venv exists to keep apart), so the extra lists everything the tool imports. The python
    version is ``[tool.pls.venv.<extra>] python`` in the same pyproject, else ``TOOL_VENV_PYTHON``.

    Args:
        spec: ``<repo>[<extra>]``: a shipped repo and one of its optional dependency groups.
        code: Repo name -> local checkout or worktree path, as shipped.
        scratch: The target's scratch dir.

    Returns:
        The venv dir on the target (keyed by the python version and requirements, so a change builds a new one), the
        requirements and the python version.
    """
    m = re.fullmatch(r"([\w.-]+)\[([\w.-]+)\]", spec)
    if not m:
        sys.exit(f"[res] --venv takes <repo>[<extra>], e.g. hcrl_sim2real[mjx]; got {spec!r}")
    repo, extra = m.groups()
    if repo not in code:
        sys.exit(f"[res] --venv {spec}: {repo} is not a shipped repo ({', '.join(sorted(code))})")
    pyproject = Path(code[repo]) / "pyproject.toml"
    try:
        meta = tomllib.loads(pyproject.read_text())
        reqs = meta["project"]["optional-dependencies"][extra]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        sys.exit(f"[res] --venv {spec}: {pyproject} has no [project.optional-dependencies] {extra}")
    python = str(meta.get("tool", {}).get("pls", {}).get("venv", {}).get(extra, {}).get("python", TOOL_VENV_PYTHON))
    if not re.fullmatch(r"3\.\d+(\.\d+)?", python):
        sys.exit(f"[res] --venv {spec}: [tool.pls.venv.{extra}] python must be a version like 3.12; got {python!r}")
    key = hashlib.sha256("\n".join([f"python {python}", *sorted(reqs)]).encode()).hexdigest()[:12]
    return f"{scratch}/res-eval/venvs/{repo}-{extra}-{key}", list(reqs), python


def runner_script(
    t: Target,
    stage: str,
    script: str,
    env_names: list[str],
    pythonpath: list[str],
    cwd: str = "",
    command: bool = False,
    venv: tuple[str, list[str], str] | None = None,
    root: str = "",
    refs: str = "",
    limit: float = 0,
    stall: float = 0,
    shutdown: bool = True,
) -> str:
    """The bash that runs on the target: a stage log, isolated caches, the given PYTHONPATH, the script's status.

    Args:
        t: The target.
        stage: The stage dir on the target.
        script: The script's path on the target.
        env_names: Names of the exported variables, for the log.
        pythonpath: PYTHONPATH entries on the target.
        cwd: Directory to run the script from (default: the target workspace).
        command: Run the arguments as a command line, the ilab venv first on PATH, instead of the script.
        venv: A tool venv (dir, requirements, python version) to run with instead of ilab, built on first use.
        root: An Isaac Lab install root on the target whose ``venv`` runs the script instead of ilab.
        refs: The stage's W&B config file, copied into ``cwd`` (the run's own) as the ``config-defaults.yaml`` that
            ``wandb.init`` loads.
        limit: Seconds after which the runner itself stops the run's process group (0 = no limit), so the limit
            holds with no session watching.
        stall: Seconds the run's log may go unwritten before the runner stops it (0 = no check).
        shutdown: Stop the run as finished when it hangs in Kit's shutdown (see ``SIM_CLEARED``).

    Returns:
        The run.sh text.
    """
    q = shlex.quote
    # a CPU run: on its cores only, below the GPU jobs' feeder threads
    nice = f"taskset -c {q(t.cores)} nice -n 10 " if t.cores else ""
    guard = f"-c {q(physics_guard.CODE)} " if physics_guard.guards(script) else ""
    launch = f'export PATH="${{py%/*}}:$PATH"; {nice}"$@"' if command else f'{nice}"$py" {guard}{q(script)} "$@"'
    cache = f"{t.scratch}/res-eval/cache/{t.host}-gpu{t.gpu}"  # one lease per card, so per-card caches never race
    # CUDA numbers cards fastest first by default; nvidia-smi, and so the probe's index, in PCI order
    pin = "export CUDA_DEVICE_ORDER=PCI_BUS_ID\n" + (
        f"export CUDA_VISIBLE_DEVICES={t.uuid or t.gpu} RES_EVAL_DEVICE=cuda:0"
        if t.pin == "cvd"
        else f"unset CUDA_VISIBLE_DEVICES; export RES_EVAL_DEVICE=cuda:{t.gpu}"
    )
    if t.cores:  # several CPU runs may share a box: each gets its own caches, in its stage
        cache, n = f"{stage}/cache", len(ls.parse_cores(t.cores))
        threads = " ".join(f'{v}="${{{v}:-{n}}}"' for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                              "NUMEXPR_NUM_THREADS"))  # fmt: skip
        pin = (
            f'command -v taskset > /dev/null || {{ echo "[res] --cpus needs taskset on {t.host}"; exit 97; }}\n'
            f'unset RES_EVAL_DEVICE; export CUDA_VISIBLE_DEVICES="" {threads}'
        )
    where = t.where if t.cores else f"{t.where} ({t.pin})"
    return f"""#!/usr/bin/env bash
set -u
# the run's exit code once it ends, as the SLURM runner leaves it: what a detached run's watch ends on; a stop
# (time limit, stall, --stop) signals the group, and its signal's code is what EXIT then records
# a run its watcher stopped in a hung shutdown records the code the watcher judged (0, or 1 after a traceback)
trap 'rc=$?; [ $rc -ge 128 ] && [ -s {q(stage + "/finished")} ] && rc=$(cat {q(stage + "/finished")}); echo $rc > {q(stage + "/status")}; exit $rc' EXIT
trap 'exit 143' TERM; trap 'exit 129' HUP; trap 'exit 130' INT
exec > >(tee -a {q(stage + "/log")}) 2>&1
cd {q(t.workspace)} || {{ echo "[res] no workspace {t.workspace} on {t.host}"; exit 97; }}
set -a; source {q(stage + "/env")}; set +a
rm -f {q(stage + "/env")}  # credentials stay in this process's environment only
{pin}
export TMPDIR={q(stage + "/tmp")} XDG_CACHE_HOME={q(cache + "/xdg")} OMNI_CACHE_DIR={q(cache + "/omni")}
export HCRL_ARTIFACT_ROOT={q(t.scratch + "/res-eval/artifacts")}
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONUNBUFFERED=1 PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
# a segfault (e.g. in USD or a physics backend) prints every thread's Python stack instead of only "Segmentation fault"
export PYTHONFAULTHANDLER=1
# cards are shared: JAX takes memory as it needs it, not 75% of the card up front (--env may still set it)
export XLA_PYTHON_CLIENT_PREALLOCATE="${{XLA_PYTHON_CLIENT_PREALLOCATE:-false}}"
# Kit forks at startup; with scipy loaded first, OpenBLAS's atfork shutdown of its worker threads crashes it
export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-1}}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$OMNI_CACHE_DIR" "$HCRL_ARTIFACT_ROOT"
{_venv_lines(t, venv) if venv else _root_lines(root) if root else _ilab_lines()}
{_ordinal_lines(t) if t.pin == "device" and t.uuid and not t.cores else ""}
export PYTHONPATH={q(":".join(pythonpath))}"${{PYTHONPATH:+:$PYTHONPATH}}"
cat {q(stage + "/MANIFEST")}
echo "[res] {where} python=$py env: {" ".join(env_names) or "-"}"
mkdir -p {q(cwd or t.workspace)} && cd {q(cwd or t.workspace)} || exit 97
{f"cp {q(refs)} config-defaults.yaml" if refs else ""}
{_limit_lines(stage, limit, stall, shutdown)}
{launch}
"""


# Outside the run's process group, so it never keeps the run "alive": polls the runner (pid $1, the group leader)
# until it exits, or the limit ($2 s) or a stall passes, or it hangs in shutdown ($7 s silent with $9 among the
# log's last lines), and then stops the whole group the way Stage.kill does.
LIMIT_WATCH = r"""
p=$1; end=$((SECONDS + $2)); stall=$4; log=$5; quiet=$7; stage=$8
live() { ps -eo pgid=,stat= | awk -v p="$p" '$1 == p && $2 !~ /^Z/ {f=1} END {exit !f}'; }
while kill -0 "$p" 2>/dev/null; do
    why="" nap=30
    idle=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || date +%s) ))
    if [ "$2" -gt 0 ]; then
        left=$((end - SECONDS))
        [ "$left" -le 0 ] && why="reached its time limit ($3)"
        [ "$left" -lt "$nap" ] && nap=$left
    fi
    if [ -z "$why" ] && [ "$stall" -gt 0 ]; then
        [ "$idle" -ge "$stall" ] && why="wrote no output for $((idle / 60)) min ($6 --stall)"
        [ $((stall - idle)) -lt "$nap" ] && nap=$((stall - idle))
    fi
    if [ -z "$why" ] && [ "$quiet" -gt 0 ] && tail -n 20 "$log" | grep -qF "$9"; then
        if [ "$idle" -ge "$quiet" ]; then
            if grep -qF "${10}" "$log"; then echo 1; else echo 0; fi > "$stage/finished.tmp"
            mv -f "$stage/finished.tmp" "$stage/finished"
            why="finished but is still shutting down ${idle}s after \"$9\""
        fi
        [ $((quiet - idle)) -lt "$nap" ] && nap=$((quiet - idle))
    fi
    if [ -n "$why" ]; then
        echo "[res] the run $why: stopping it"
        kill -TERM -- -"$p" 2>/dev/null
        for _ in $(seq 60); do live || break; sleep 1; done
        if live; then
            echo "[res] still running 60 s after SIGTERM: killing it"
            kill -KILL -- -"$p" 2>/dev/null
        fi
        # a killed runner writes no status of its own
        sleep 1; [ -f "$stage/finished" ] && [ ! -f "$stage/status" ] && cp "$stage/finished" "$stage/status"
        exit 0
    fi
    sleep $((nap > 1 ? nap : 1))
done
"""


# Prints the CUDA ordinal of the card with UUID $1 (-1 if CUDA does not list it); creates no context.
CUDA_ORDINAL = r"""
import ctypes, sys
cu, n, raw = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.create_string_buffer(16)
cu.cuInit(0), cu.cuDeviceGetCount(ctypes.byref(n))
found = -1
for i in range(n.value):
    cu.cuDeviceGetUuid(raw, i)
    h = raw.raw.hex()
    found = i if f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}" == sys.argv[1] else found
print(found)
"""
ORDINAL_WAIT_S = 300  # a card left out after another process crashed on it was listed again within ~3 min
ORDINAL_POLL_S = 10


def _ordinal_lines(t: Target) -> str:
    """run.sh lines that wait until CUDA numbers the leased card cuda:<gpu>, as nvidia-smi does, or exit 97.

    The driver leaves out a card whose crashed context is still being torn down, which shifts every later ordinal.
    """
    q = shlex.quote
    return f"""for _ in $(seq {max(1, ORDINAL_WAIT_S // max(1, ORDINAL_POLL_S))}); do
    o=$("$py" -c {q(CUDA_ORDINAL)} {q(t.uuid)} 2>/dev/null)
    case "$o" in -1|[0-9]*) ;; *) echo "[res] could not list CUDA's cards; assuming {t.where} is cuda:{t.gpu}"; break;; esac
    [ "$o" = {t.gpu} ] && break
    echo "[res] CUDA numbers {t.where} ({t.uuid}) cuda:$o, not cuda:{t.gpu}: waiting for it"; sleep {ORDINAL_POLL_S}
done
case "$o" in -1|[0-9]*) [ "$o" = {t.gpu} ] || {{ echo "[res] {t.where} is not cuda:{t.gpu} after {ORDINAL_WAIT_S} s: not starting on another card"; exit 97; }};; esac"""  # fmt: skip


def checks_shutdown(script: str, command: bool = False) -> bool:
    """Whether a run silent after ``SIM_CLEARED`` hangs in shutdown with its work done (see ``NO_SHUTDOWN_CHECK``)."""
    return command or os.path.basename(script) not in NO_SHUTDOWN_CHECK


def _limit_lines(stage: str, limit: float, stall: float = 0, shutdown: bool = True) -> str:
    """run.sh line starting the watcher that stops the run after ``limit`` seconds, ``stall`` seconds without output
    to its log (0 = none), or, with ``shutdown``, ``SHUTDOWN_S`` silent after ``SIM_CLEARED`` (see LIMIT_WATCH)."""
    q = shlex.quote

    def shown(s: float) -> str:
        return f"{s / 3600:g}h" if s >= 3600 else f"{round(s)}s"

    secs = max(1, round(limit)) if limit else 0
    log = stage + "/log"
    args = f"{secs} {shown(limit)} {max(1, round(stall)) if stall else 0} {q(log)} {shown(stall)}"
    args += f" {SHUTDOWN_S if shutdown else 0} {q(stage)} {q(SIM_CLEARED)} {q(TRACEBACK)}"
    return f"setsid bash -c {q(LIMIT_WATCH)} limit $$ {args} >> {q(log)} 2>&1 < /dev/null &"


def _ilab_lines() -> str:
    """run.sh lines selecting the workspace's ilab python (with torch's libgomp preloaded)."""
    return (
        'gomp="$(ls ilab/lib/python3.*/site-packages/torch/lib/libgomp-*.so.1 2>/dev/null | head -1)"\n'
        '[ -n "$gomp" ] && export LD_PRELOAD="$gomp${LD_PRELOAD:+:$LD_PRELOAD}"\n'
        'py="$PWD/ilab/bin/python"'
    )


def _root_lines(root: str) -> str:
    """run.sh lines selecting an Isaac Lab install root's venv python (e.g. an ssh box's Isaac Lab 3 root)."""
    q = shlex.quote
    return (
        f"py={q(root + '/venv/bin/python')}\n"
        f'[ -x "$py" ] || {{ echo "[res] no Isaac Lab root venv at $py on $(hostname)"; exit 97; }}\n'
        f'gomp="$(ls {q(root)}/venv/lib/python3.*/site-packages/torch/lib/libgomp-*.so.1 2>/dev/null | head -1)"\n'
        '[ -n "$gomp" ] && export LD_PRELOAD="$gomp${LD_PRELOAD:+:$LD_PRELOAD}"\n'
        # an unreadable dir on a box's default PATH makes Inductor's nvcc lookup raise, failing every torch.compile
        'export PATH="${py%/*}:/usr/bin:/bin"'
    )


def _venv_lines(t: Target, venv: tuple[str, list[str], str]) -> str:
    """run.sh lines building (once, under a lock) and selecting a tool venv's python."""
    q = shlex.quote
    path, reqs, python = venv
    return f"""uv="$(command -v uv || echo "$HOME/.local/bin/uv")"
export UV_CACHE_DIR={q(t.scratch + "/res-eval/cache/uv")}
if [ ! -f {q(path + "/.complete")} ]; then
    [ -x "$uv" ] || {{ echo "[res] --venv needs uv on {t.host} (not on PATH or in ~/.local/bin)"; exit 97; }}
    mkdir -p {q(os.path.dirname(path))}
    (
        flock 9
        [ -f {q(path + "/.complete")} ] && exit 0
        rm -rf {q(path)} && "$uv" venv -q --python {q(python)} {q(path)} \\
            && "$uv" pip install -q --python {q(path + "/bin/python")} \\
            {" ".join(q(r) for r in reqs)} && touch {q(path + "/.complete")}
    ) 9>{q(path + ".lock")} || {{ echo "[res] building the tool venv {path} failed"; exit 97; }}
fi
py={q(path + "/bin/python")}"""


def cluster_dev_cmd(profile: str, job: str, *args: str) -> tuple[list[str], dict[str, str]]:
    """``cluster_dev.sh`` argv and environment for one profile, aimed at ``job`` (a held sentinel) when given.

    Args:
        profile: Cluster profile name.
        job: SLURM job id, or "" for commands that need no job.
        *args: The cluster_dev.sh subcommand and its arguments.

    Returns:
        The argv and the environment to run it with.
    """
    env = {**os.environ, "CLUSTER": profile, "LOCAL_ISAACLAB_DIR": local_workspace()}
    if job:
        env["DEV_JOBID"] = job
    return ["bash", str(CLUSTER_DEV), *args], env


TREE_KEEP_DAYS = 14  # an unused res-eval tree older than this is removed when a newer one is staged
# the dirs a repo's scripts write run output to inside the repo (a staged cluster tree's TREE_RW_DIRS)
SNAPSHOT_RW_DIRS = ("logs", "outputs", "wandb")


def use_tree(t: Target, tree: str, repo: str = "", rel: str = "") -> tuple[str, str]:
    """Check that an already-staged code tree is complete on the cluster and mark it used, for ``--tree``.

    Args:
        t: The SLURM target.
        tree: The tree id (``develop stage``'s name, e.g. ``legacy-96a4393458``).
        repo: A ``<repo>:<rel>`` script's repo, checked in the tree under its current or pre-rename name.
        rel: That script's path within the repo.

    Returns:
        The MANIFEST line for the tree, and the name ``repo`` has in it.
    """
    if not re.fullmatch(r"[\w.-]+", tree):
        sys.exit(f"[res] --tree {tree!r}: a tree id is letters, digits, . _ -")
    q = shlex.quote
    path = f"{profile_value(t.pool, 'CLUSTER_TREES_DIR') or f'{t.workspace}/trees'}/{tree}"
    # touched as a reused tree is (its mtime is its last use), so a concurrent prune keeps it
    cmd = f"[ -f {q(path)}/.complete ] && touch {q(path)}"
    if repo:  # a tree staged before a rename holds the repo under its old name
        legacy = _worktree_env().LEGACY_REPOS
        names = [repo, *([legacy[repo]] if repo in legacy else []), *(o for o, n in legacy.items() if n == repo)]
        found = "; ".join(f"[ -f {q(f'{path}/{n}/{rel}')} ] && echo {q(n)} && exit 0" for n in dict.fromkeys(names))
        cmd = f"{{ {cmd}; }} || exit 1; {found}; exit 4"
    check = subprocess.run([SSH, *t.ssh_opts, t.ssh, f"sh -c {q(cmd)}"], capture_output=True, text=True)
    if check.returncode == 255:
        sys.exit(f"[res] could not reach {t.pool} to check the code tree: {check.stderr.strip()[:200]}")
    if check.returncode == 4:
        sys.exit(f"[res] --tree {tree}: no {repo}/{rel} in {path} on {t.pool}")
    if check.returncode != 0:
        sys.exit(f"[res] --tree {tree}: no complete tree at {path} on {t.pool} (`pls stage --on {t.pool} list`)")
    named = check.stdout.strip().splitlines()[-1] if repo and check.stdout.strip() else repo
    if named != repo:
        print(f"[res] --tree {tree}: {repo}:{rel} runs from its {named} (the tree's name for it)", file=sys.stderr)
    return f"code: staged tree {tree} on {t.pool} (as staged; nothing shipped from here)", named


def stage_tree(t: Target, code: dict[str, str], data: dict[str, str] | None = None) -> str:
    """Stage ``code`` (and ``data`` worktrees) on the cluster as a code tree (deduplicated against earlier trees).

    Earlier ``res-eval`` trees older than ``TREE_KEEP_DAYS`` that no running step marks in use are removed.

    Args:
        t: The SLURM target.
        code: Repo name -> local checkout or worktree path.
        data: Asset repo name (``*_robots``) -> worktree path or commit, staged in place of the cluster's shared copy.

    Returns:
        The tree id (``res-eval-<fingerprint>``) for ``develop exec --tree``.
    """
    specs = [f"{repo}={src}" for repo, src in code.items() if repo != "IsaacLab" and not repo.endswith("_robots")]
    specs += [f"{repo}={src}" for repo, src in (data or {}).items()]
    cmd, env = cluster_dev_cmd(t.pool, "", "stage", "res-eval", *specs)
    q = shlex.quote
    trees = q(profile_value(t.pool, "CLUSTER_TREES_DIR") or f"{t.workspace}/trees")
    for _ in range(2):  # a prune elsewhere may remove a reused tree between its stage and this run: stage it again
        print(f"[res] staging {', '.join(code)} on {t.pool} as a code tree", file=sys.stderr)
        res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
        found = re.search(r"--tree (\S+) --", res.stdout)
        if res.returncode != 0 or not found:
            sys.exit(f"[res] could not stage the code on {t.pool} (develop stage exited {res.returncode})")
        tree = found.group(1)
        # the tree's mtime is its last use: a reused (deduplicated) tree is touched, so a concurrent prune keeps it;
        # the closing test tells whether it still exists
        check_tree = (
            f"[ -d {trees}/{q(tree)} ] && touch {trees}/{q(tree)}; "  # never a file in its place, if a prune won
            f"[ -f {trees}/{q(tree)}/.complete ]"
        )
        check = subprocess.run([SSH, *t.ssh_opts, t.ssh, check_tree], capture_output=True, text=True)
        if check.returncode == 0:
            prune_old_trees(t, trees, tree)
            return tree
        if check.returncode == 255:  # ssh's own failure: the tree's state is unknown, not gone
            sys.exit(f"[res] could not reach {t.pool} to check the code tree: {check.stderr.strip()[:200]}")
        print(f"[res] tree {tree} was pruned before the run could use it; staging it again", file=sys.stderr)
    sys.exit(f"[res] the code tree on {t.pool} was removed again before the run; nothing was run")


def stale_data(t: Target) -> list[str] | None:
    """The data repos' files (``repo/path``) whose content on the cluster differs from this workspace's; None if unread.

    A tree links to the cluster's one shared copy of these repos, so a run there would load the cluster's version.
    """
    main = os.path.join(local_workspace(), "resources")
    if not any(os.path.isdir(os.path.join(main, repo)) for repo in DATA_REPOS):
        return []
    cmd, env = cluster_dev_cmd(t.pool, "", "data", "--check")
    out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
    return [x for x in out.stdout.splitlines() if x.split("/")[0] in DATA_REPOS] if out.returncode == 0 else None


def refuse_stale_data(t: Target, keep: bool, known: list[str] | None = None) -> dict[str, dict]:
    """Exit when the cluster's shared data differs from this workspace's, unless ``keep`` accepts the cluster's version.

    Args:
        t: The SLURM target.
        keep: Run on the cluster's version, with a warning (a move or resume always does: the run trained on it).
        known: Files a relaunched run's first launch already recorded as different, which need no warning.

    Returns:
        Data repo -> this workspace's commit and dirty count, and the files the cluster has another version of (None
        when the comparison failed).
    """
    stale = stale_data(t)
    if stale is None:
        why = f"could not compare {', '.join(DATA_REPOS)} with {t.pool}'s copy"
        if not keep:
            sys.exit(f"[res] {why}; nothing was run")
        print(f"[res] WARNING: {why}; running on the cluster's", file=sys.stderr)
    elif stale and not keep:
        sys.exit(
            f"[res] {t.pool}'s shared copy of these files differs from this workspace's, and the run would load it:\n  "
            + "\n  ".join(stale)
            + "\nIf this run reads none of them, or should use the cluster's version, pass --keep-cluster-data."
            f" `pls stage --on {t.pool} data` replaces them for every run there, including other sessions' runs that"
            " resume later; nothing was run"
        )
    elif new := [x for x in stale if x not in (known or [])]:
        print(f"[res] WARNING: running on {t.pool}'s version of files that differ from this workspace's: "
              + ", ".join(new), file=sys.stderr)  # fmt: skip
    main = os.path.join(local_workspace(), "resources")
    refs = {repo: git_ref(os.path.join(main, repo)) for repo in DATA_REPOS}
    return {
        repo: {**ref, "cluster_differs": None if stale is None else [x for x in stale if x.startswith(repo + "/")]}
        for repo, ref in refs.items()
        if ref
    }


def prune_old_trees(t: Target, trees: str, keep: str) -> None:
    """Remove unused ``res-eval`` trees older than ``TREE_KEEP_DAYS``, detached on the login so a run never waits on it.

    Deleting a tree on a slow shared filesystem can take most of an hour; one prune runs at a time (a lock in the trees
    dir) and its log is ``<trees>/.prune.log``.

    Args:
        t: The SLURM target.
        trees: The trees dir on the cluster, shell-quoted.
        keep: The tree this run uses.
    """
    q = shlex.quote
    sweep = (
        f'for d in {trees}/res-eval-*; do [ "$(basename "$d")" = {q(keep)} ] && continue; '
        f'[ -n "$(find "$d" -maxdepth 0 -mtime +{TREE_KEEP_DAYS})" ] || continue; '
        '[ -z "$(ls -A "$d/.in-use" 2>/dev/null)" ] || continue; '
        'echo "$(date -u +%FT%TZ) removing $d"; chmod -R u+w "$d" && rm -rf "$d"; done'
    )
    detached = f"nohup setsid flock -n {trees}/.prune.lock bash -c {q(sweep)} >> {trees}/.prune.log 2>&1 < /dev/null &"
    if subprocess.run([SSH, *t.ssh_opts, t.ssh, detached], capture_output=True).returncode == 0:
        print(
            f"[res] started a background prune of res-eval trees older than {TREE_KEEP_DAYS} days on {t.pool}"
            f" (a no-op if one is already running; log: {trees}/.prune.log)",
            file=sys.stderr,
        )


def container_path(t: Target, path: str) -> str:
    """A path under the cluster checkout's artifacts/ as the container sees it (unchanged off SLURM)."""
    if t.kind == "slurm" and path.startswith(t.scratch + "/"):
        return CONTAINER_ARTIFACTS + path[len(t.scratch) :]
    return path


HEARTBEAT_S = 2  # a SLURM runner touches <stage>/heartbeat this often while its script runs
DRAIN_S = 60  # how long a SLURM runner waits for the card's processes to go after its script ends
START_S = 1200  # how long a detached SLURM run may take to reach its runner (a first .sif copy to the node, boot)
BEAT_LOST = 3  # ssh failures in a row (POLL_S apart) that end a detached SLURM launch's wait for its first heartbeat
STOP_WAIT_S = 90  # how long a stop waits for the runner's status: its TERM/KILL (~10 s) plus the drain


def slurm_runner_script(
    t: Target,
    stage: str,
    script: str,
    env_names: list[str],
    cwd: str,
    python: str = "",
    command: bool = False,
    refs: str = "",
    pythonpath: Sequence[str] = (),
    shutdown: bool = True,
) -> str:
    """The bash that runs inside the container on a SLURM node: pin by UUID, run, stop on request, record status.

    Args:
        t: The target.
        stage: The stage dir as the container sees it.
        script: The script's path in the container.
        env_names: Names of the exported variables, for the log.
        cwd: Directory to run the script from, in the container.
        python: The interpreter (default: ``CONTAINER_PYTHON``).
        command: Run the arguments as a command line instead of the script.
        pythonpath: Container paths appended to the container's PYTHONPATH (``--with`` repos).
        refs: The stage's W&B config file, copied into ``cwd`` as the ``config-defaults.yaml`` that ``wandb.init``
            loads.
        shutdown: Stop the run as finished when it hangs in Kit's shutdown (see ``SIM_CLEARED``).

    Returns:
        The run.sh text. The container hides its processes from the node, so ``<stage>/heartbeat`` shows the run
        alive, ``<stage>/stop`` asks it to end, and ``<stage>/status`` holds its exit status once the card drained.
    """
    q = shlex.quote
    python = python or CONTAINER_PYTHON
    ranks = len(t.uuids)
    # each rank runs on its own contiguous 1/N of the step's CPUs (on a two-socket node, ranks 0..N/2-1 on the first),
    # with OMP_NUM_THREADS that many, rather than N ranks each sizing its thread pools to the whole step
    pin = (
        'read -ra c <<< "$RES_CPUS"; n=$(( ${#c[@]} / LOCAL_WORLD_SIZE )); export OMP_NUM_THREADS=$n; '
        'mine=$(IFS=,; echo "${c[*]:$(( LOCAL_RANK * n )):$n}"); '
        'if command -v taskset > /dev/null; then exec taskset -c "$mine" "$@"; else exec "$@"; fi'
    )
    dist = (
        f"-m torch.distributed.run --standalone --nproc_per_node={ranks} --no-python bash -c {q(pin)} rank {q(python)} "
        if ranks > 1
        else ""
    )
    # torchrun starts the script itself, so a multi-rank run goes unguarded
    guard = f"-c {q(physics_guard.CODE)} " if physics_guard.guards(script) and not dist else ""
    launch = '"$@"' if command else f'{q(python)} {dist}{guard}{q(script)} "$@"'
    s = {k: q(f"{stage}/{k}") for k in ("log", "env", "status", "stop", "heartbeat", "MANIFEST")}
    joined = q(":".join(pythonpath))
    extra_path = f'export PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}"{joined}\n' if pythonpath else ""
    # node-local: the run's TMPDIR is in this step's own /tmp (develop exec --own-tmp); its per-card Kit caches are in
    # /tmp/cache, the job's dir that persists across runs (one lease per card)
    run_id = os.path.basename(stage)
    tmp, cache = q(f"{CONTAINER_TMP}/{run_id}"), q(f"/tmp/cache/res-eval/{t.host}-gpu{t.gpu}")
    cards = ",".join(t.uuids)
    apps = f"nvidia-smi -i {q(cards)} --query-compute-apps=pid --format=csv,noheader 2>/dev/null"
    visible = "\n".join(
        f"if ! nvidia-smi -i {q(u)} > /dev/null 2>&1; then\n"
        f'    echo "[res] card {u} ({t.host}) is not visible in this step; another step of job {t.job} may hold it"\n'
        f"    echo 98 > {s['status']}; exit 98\nfi"
        for u in t.uuids
    )
    # Isaac Sim's import exits on aarch64 unless the system's and torch's libgomp are preloaded (isaacsim/__init__.py)
    find_gomp = (
        "import glob, importlib.util as u; s = u.find_spec('torch'); "
        "print(':'.join(glob.glob('/lib/*/libgomp.so.1') + "
        "(glob.glob(s.submodule_search_locations[0] + '.libs/libgomp*') if s else [])))"
    )
    gomp = (
        f'if [ "$(uname -m)" = aarch64 ] && gomp=$({q(python)} -c {q(find_gomp)}) && [ -n "$gomp" ]; then\n'
        f'    export LD_PRELOAD="${{LD_PRELOAD:+$LD_PRELOAD:}}$gomp"\n'
        f"fi\n"
    )
    cpus = (
        f"export RES_CPUS=\"$({q(python)} -c 'import os; print(*sorted(os.sched_getaffinity(0)))')\"\n"
        f'echo "[res] {ranks} ranks share $(echo $RES_CPUS | wc -w) CPUs"\n'
        if ranks > 1 and not command
        else ""
    )
    return f"""#!/usr/bin/env bash
set -u
exec > >(tee -a {s["log"]}) 2>&1
if [ -e {s["stop"]} ]; then  # stopped before the step started (a slow start, or Ctrl-C during boot)
    rm -f {s["env"]}; echo "[res] stopped before it started"; echo 130 > {s["status"]}; exit 130
fi
set -a; source {s["env"]}; set +a
rm -f {s["env"]}  # credentials stay in this process's environment only
{extra_path}touch {s["heartbeat"]}
{visible}
export CUDA_VISIBLE_DEVICES={q(cards)} RES_EVAL_DEVICE=cuda:0 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TMPDIR={tmp} XDG_CACHE_HOME={cache}/xdg OMNI_CACHE_DIR={cache}/omni
# Kit forks at startup; with scipy loaded first, OpenBLAS's atfork shutdown of its worker threads crashes it
export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-1}}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$OMNI_CACHE_DIR"
trap 'rm -rf "$TMPDIR"' EXIT
{gomp}cat {s["MANIFEST"]}
echo "[res] {t.host}:gpu{t.gpu}{f" (+{ranks - 1} more, {ranks} ranks)" if ranks > 1 else ""} job {t.job} (uuid) env: {" ".join(env_names) or "-"}"
mkdir -p {q(cwd)} && cd {q(cwd)} || {{ echo 97 > {s["status"]}; exit 97; }}
{f"cp {q(refs)} config-defaults.yaml" if refs else ""}
{cpus}script_from=$(( $(stat -c %s {s["log"]}) + 1 ))  # the traceback check reads only the script's own output
setsid {launch} &
child=$!
stop_child() {{
    kill -TERM -- -"$child" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$child" 2>/dev/null || return 0; sleep 0.5; done
    kill -KILL -- -"$child" 2>/dev/null
}}
trap stop_child TERM INT HUP
finished=""
while kill -0 "$child" 2>/dev/null; do
    touch {s["heartbeat"]}
    if [ -e {s["stop"]} ]; then echo "[res] stop requested"; stop_child; break; fi
    if {"true" if shutdown else "false"} && tail -n 20 {s["log"]} | grep -qF {q(SIM_CLEARED)} \
        && [ $(( $(date +%s) - $(stat -c %Y {s["log"]}) )) -ge {SHUTDOWN_S} ]; then
        echo "[res] the run finished but is still shutting down {SHUTDOWN_S}s after {q(SIM_CLEARED)}: stopping it"
        finished=1; stop_child; break
    fi
    sleep {HEARTBEAT_S}
done
wait "$child"; rc=$?
[ -n "$finished" ] && rc=0  # its work was done; a traceback in its output still fails it below
if [ "$rc" = 0 ] && tail -c +"$script_from" {s["log"]} | grep -q "{TRACEBACK}"; then
    echo "[res] the script exited 0 but printed a Python traceback; reporting failure"; rc=1
fi
for _ in $(seq {DRAIN_S}); do [ -z "$({apps})" ] && break; touch {s["heartbeat"]}; sleep 1; done
[ -z "$({apps})" ] || echo "[res] the card still has processes {DRAIN_S} s after the run ended"
echo "$rc" > {s["status"]}
exit "$rc"
"""


PRUNE_START_S = 15  # how long a launch or claim waits for a box to start its prune


def prune_ssh_runs(t: Target, force: bool = False) -> None:
    """Start prune.py detached on an ssh box, so a launch never waits on it; a failure to start it is no error.

    One prune runs at a time, at most once a day; its log is ``<scratch>/res-eval/.prune.log``.

    Args:
        t: The ssh target.
        force: Prune even if the last one was within a day.
    """
    try:
        with ls.locked_store() as leases:
            leased = {os.path.basename(d) for lease in leases for d in (*lease.stages, lease.stage) if d}
    except ls.LeaseStoreError as exc:
        print(f"[res] not pruning {t.host}'s finished runs: {exc}", file=sys.stderr)
        return
    q = shlex.quote
    root = f"{t.scratch}/res-eval"
    argv = ["python3", "-c", Path(prune.__file__).read_text(), root, "--leased", ",".join(sorted(leased))]
    argv += ["--force"] if force else []
    start = f"nohup setsid nice flock -n {q(root + '/.prune.lock')} {shlex.join(argv)}"
    cmd = f"if [ -d {q(root)} ]; then {start} >> {q(root + '/.prune.log')} 2>&1 < /dev/null & fi"
    try:
        code = subprocess.run([SSH, *t.ssh_opts, t.ssh, cmd], capture_output=True, timeout=PRUNE_START_S).returncode
    except subprocess.TimeoutExpired:
        print(f"[res] {t.host} did not answer in {PRUNE_START_S} s: its prune may not have started", file=sys.stderr)
        return
    if code == 0 and force:
        print(
            f"[res] started a background prune of runs finished over {prune.KEEP_DAYS} days ago on {t.host}, unless its"
            f" ~/{prune.KEEP_HOSTS} lists it (log: {root}/.prune.log); check its free disk again in a few minutes",
            file=sys.stderr,
        )


STAGE_KEEP_DAYS = 7  # a finished or dead SLURM stage (log, status) is kept this long


def _prune_stages(root: str) -> str:
    """Shell pruning old SLURM stages: credentials of never-started runs, and dead stages and work dirs.

    Credentials go once a stage is 30 min old without a heartbeat; a stage or work dir goes once it is older than
    ``STAGE_KEEP_DAYS`` and its run has had no heartbeat in the last hour.
    """
    q = shlex.quote
    return (
        f'for d in {q(root)}/*/ {q(root)}/work/*/; do [ -d "$d" ] || continue; d="${{d%/}}"; '
        'case "$(basename "$d")" in cache|work) continue;; '
        'esac; [ -n "$(find "$d" -maxdepth 0 -mmin +30)" ] || continue; [ -e "$d/heartbeat" ] || rm -f "$d/env"; '
        '[ -n "$(find "$d" -maxdepth 1 -name heartbeat -mmin -60)" ] && continue; '
        f'[ -n "$(find "$d" -maxdepth 0 -mtime +{STAGE_KEEP_DAYS})" ] && rm -rf "$d"; done; true'
    )


class Stage:
    """A fresh per-invocation directory on the target, plus the immutable code snapshots it links to."""

    def __init__(self, t: Target) -> None:
        self.t = t
        self.dir = f"{t.scratch}/res-eval/{uuid.uuid4().hex[:8]}"
        self.proc: subprocess.Popen | None = None
        self.dead = False
        self.tree = ""  # the staged code tree a SLURM run uses
        self.refs: dict[str, dict] = {}  # repo -> the commit and dirty count it ships at (W&B config pls_refs)
        self.root = ""  # an Isaac Lab install root a SLURM run's step uses instead of the cluster's image (--root)

    def _ssh(self, cmd: str, **kw: object) -> subprocess.CompletedProcess:
        r = subprocess.run([SSH, *self.t.ssh_opts, self.t.ssh, cmd], **kw)
        if r.returncode == 255 and self.t.kind == "slurm":  # ssh's own failure, not the command's
            explain_ssh_failure(self.t)
        return r

    def _rsync_ssh(self) -> str:
        return SSH + " " + " ".join(shlex.quote(o) for o in self.t.ssh_opts)

    def sh(self, cmd: str) -> int:
        """Run a shell command on the target (here, for a local pool) and return its status."""
        if self.t.kind == "local":
            return subprocess.run(["bash", "-c", cmd]).returncode
        return self._ssh(cmd).returncode

    def make(self) -> None:
        """Create the stage dir (0700), pruning earlier stages: first on SLURM, in the background on an ssh box."""
        q = shlex.quote
        if self.t.kind == "slurm":
            self.sh(_prune_stages(f"{self.t.scratch}/res-eval"))
        elif self.t.kind == "ssh":
            prune_ssh_runs(self.t)
        if self.sh(f"mkdir -p -m 700 {q(self.dir)} && mkdir -p {q(self.dir)}/ckpt {q(self.dir)}/resources") != 0:
            sys.exit(f"[res] cannot create {self.dir} on {self.t.host}")

    def put(self, src: str, rel: str, mode: int = 0o600) -> str:
        """Copy a local file (symlinks resolved) to ``<stage>/<rel>`` and check that it landed whole.

        Args:
            src: Local file.
            rel: Destination relative to the stage dir.
            mode: File mode on the target.

        Returns:
            The destination path on the target.
        """
        dest = f"{self.dir}/{rel}"
        real = os.path.realpath(src)
        if self.t.kind == "local":
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copyfile(real, dest)
            os.chmod(dest, mode)
        else:
            self._ssh(f"mkdir -p {shlex.quote(os.path.dirname(dest))}")
            cmd = ["rsync", "-L", "-s", f"--chmod=F{mode:o}", "-e", self._rsync_ssh(), real, f"{self.t.ssh}:{dest}"]
            if subprocess.run(cmd).returncode != 0:
                sys.exit(f"[res] could not copy {src} to {self.t.host}:{dest}")
        if self.sh(f'[ "$(stat -c %s {shlex.quote(dest)})" = {os.path.getsize(real)} ]') != 0:
            sys.exit(f"[res] {src} did not land whole at {self.t.host}:{dest}")
        return dest

    def write(self, text: str, rel: str, mode: int = 0o600) -> str:
        """Write ``text`` to ``<stage>/<rel>`` through a local file that is 0600 from creation.

        Args:
            text: File content.
            rel: Destination relative to the stage dir.
            mode: File mode on the target.

        Returns:
            The destination path on the target.
        """
        tmp = CKPT_CACHE.parent / f"stage-{uuid.uuid4().hex}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(text)
        try:
            return self.put(str(tmp), rel, mode=mode)
        finally:
            tmp.unlink()

    def link_checkpoint(self, src: str, name: str) -> str:
        """A checkpoint on the target: the cached local file itself on a local pool, else a verified copy."""
        if self.t.kind == "local":
            dest = f"{self.dir}/ckpt/{name}/{os.path.basename(src)}"
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.symlink(os.path.realpath(src), dest)
            if not os.path.isfile(dest):
                sys.exit(f"[res] checkpoint {src} is not a file")
            return dest
        return self.put(src, f"ckpt/{name}/{os.path.basename(src)}")

    def _reuse(self, snap: str) -> bool:
        """True when the snapshot is on the target whole; marks it used now."""
        mark = shlex.quote(f"{snap}/.complete")
        return self._ssh(f"[ -f {mark} ] && touch {mark}").returncode == 0

    def snapshot(self, repo: str, src: str, outputs: bool = True) -> tuple[str, str]:
        """Bring one repo to an ssh target as a read-only ``<scratch>/res-eval/code/<repo>-<fingerprint>``.

        Args:
            repo: Repo name.
            src: Local checkout or worktree.
            outputs: Link the repo's run-output dirs to the box workspace's copy (package repos; never data repos,
                whose workspace copy may not exist).

        Returns:
            The snapshot path and the repo's line for the stage MANIFEST.
        """
        q = shlex.quote
        fp, desc = code_fingerprint(src)
        root = f"{self.t.scratch}/res-eval/code"
        snap = f"{root}/{repo}-{fp}"
        line = f"{repo} {src} {desc} -> {snap}"

        # run output a repo writes inside itself (logs/, outputs/, wandb/) lands in the box workspace's copy of that
        # repo, as a staged tree's does on a cluster: the snapshot itself is read-only and shared between runs
        def rw(path: str) -> str:
            """Shell that links each output dir of ``path`` to the workspace's, each step ending in ``&&``."""
            if not outputs:
                return ""
            steps = []
            for d in SNAPSHOT_RW_DIRS:
                target = q(f"{self.t.workspace}/resources/{repo}/{d}")
                steps.append(f"mkdir -p {target} && {{ [ -e {path}/{d} ] || ln -s {target} {path}/{d}; }} &&")
            return " ".join(steps)

        reused = self._reuse(snap)
        if reused and not outputs:
            return snap, line
        if reused:
            # a snapshot made before these links existed gets them now
            missing = " || ".join(f"[ ! -e {q(snap)}/{d} ]" for d in SNAPSHOT_RW_DIRS)
            add = f"chmod u+w {q(snap)} && {rw(q(snap))} chmod a-w {q(snap)}"
            if self._ssh(f"if {missing}; then {add}; fi").returncode != 0:
                sys.exit(f"[res] could not link the output dirs of {snap} on {self.t.host}")
            return snap, line
        part = f"{snap}.partial.{uuid.uuid4().hex[:6]}"
        prev = self._ssh(
            f"ls -1dt {q(root)}/{repo}-*/.complete 2>/dev/null | head -1", capture_output=True, text=True
        ).stdout.strip()
        links = [f"--link-dest={os.path.dirname(prev)}/"] if prev else []
        print(f"[res] uploading {repo} ({desc}) -> {self.t.host}:{snap}", file=sys.stderr)
        drop = f"chmod -R u+w {q(part)} 2>/dev/null; rm -rf {q(part)}"
        try:
            self._ssh(f"mkdir -p {q(part)}")
            ssh = self._rsync_ssh()
            cmd = ["rsync", "-rlp", "--checksum", "-s", "--from0", "--files-from=-", *links, "-e", ssh, f"{src}/"]
            if subprocess.run([*cmd, f"{self.t.ssh}:{part}/"], input=b"\0".join(code_files(src))).returncode != 0:
                sys.exit(f"[res] could not upload {repo} to {self.t.host}")
            finish = (
                f"{rw(q(part))} touch {q(part)}/.complete && chmod -R a-w {q(part)} && "
                f"mv -T {q(part)} {q(snap)} 2>/dev/null"
            )
            if self._ssh(finish).returncode == 0:
                part = ""
        finally:
            if part:  # failed, interrupted, or another stage finished the same snapshot first
                self._ssh(drop)
        if self._ssh(f"[ -f {q(snap)}/.complete ]").returncode != 0:
            sys.exit(f"[res] could not finish the {repo} snapshot on {self.t.host}")
        return snap, line

    def snapshot_head(self, repo: str, src: str) -> tuple[str, str]:
        """``snapshot`` of a data repo's HEAD commit, reusing one already on the target without checking it out.

        Args:
            repo: Repo name.
            src: Local main checkout.

        Returns:
            The snapshot path and the repo's line for the stage MANIFEST.
        """
        # code_fingerprint of a clean checkout: its HEAD tree and an empty status
        fp = hashlib.sha256(_git(src, "rev-parse", "HEAD^{tree}").strip() + b"\0").hexdigest()[:12]
        snap = f"{self.t.scratch}/res-eval/code/{repo}-{fp}"
        if self._reuse(snap):
            return snap, f"{repo} {src} {_head(src)[:12]} dirty=0 -> {snap}"
        with clean_head(src) as head:
            pointers = lfs_pointers(head)
            if pointers:
                sys.exit(
                    f"[res] {repo} at {src} HEAD has {len(pointers)} git-lfs pointer(s), not content"
                    f" ({', '.join(pointers[:3])}): run `git lfs pull` there"
                )
            return self.snapshot(repo, head, outputs=False)

    def sync_code(
        self, code: dict[str, str], data: dict[str, str] | None = None, root: str = "", cluster_assets: bool = False
    ) -> tuple[list[str], list[str]]:
        """PYTHONPATH entries that import ``code`` on the target, and the MANIFEST lines describing them.

        ``data`` repos (a worktree set's ``motion_datasets`` / ``*_robots``) ship to an ssh target as snapshots too,
        linked into ``<stage>/resources/`` in place of the box's copies but on no PYTHONPATH; any other ``*_robots``
        repo ships at the main checkout's HEAD.

        A local target imports the checkouts in place. A remote one gets every package repo shipped: a worktree-set
        repo as it is on disk, any other at the main checkout's HEAD commit (its uncommitted edits stay here, and a
        stale copy on the target is never used). An ssh target gets a fresh ``<stage>/resources/`` of links, the
        package repos to their snapshots and every other repo to the target workspace's copy (so RESOURCES_DIR
        resolves); nothing is ever synced through a link.

        Args:
            code: Repo name -> local checkout path.
            data: Data repo name -> worktree path.
            root: An ssh target's ``--root`` install, whose ``resources/`` fills in repos the box workspace lacks.
            cluster_assets: SLURM: take the ``*_robots`` repos ``data`` lacks from the cluster, not from HEAD here.

        Returns:
            The PYTHONPATH entries (each ``code`` repo's, in order, at its ``SRC_LAYOUT`` package root, then any
            importable asset repos) and the MANIFEST lines.
        """
        at = _worktree_env().import_root
        data = data or {}
        if data and self.t.kind == "local":
            data = local_data_in_place(data, self.t.workspace)
        if data and self.t.kind not in ("ssh", "slurm"):
            sys.exit(f"[res] --wt data repos ({', '.join(data)}) ship to ssh boxes and SLURM clusters only")
        if (big := sorted(set(data) & set(DATA_REPOS))) and self.t.kind == "slurm":
            sys.exit(
                f"[res] --wt {', '.join(big)} does not ship in a code tree; add its new files to the cluster's shared"
                " copy with `pls stage --on <cluster> data`"
            )
        for repo, src in data.items():
            pointers = lfs_pointers(src)
            if pointers:
                sys.exit(
                    f"[res] {repo} worktree {src} has {len(pointers)} git-lfs pointer(s), not content"
                    f" ({', '.join(pointers[:3])}{', ...' if len(pointers) > 3 else ''}): run `git lfs pull` there"
                )
        if self.t.kind == "local":
            self.refs = {repo: ref for repo, src in code.items() if (ref := git_ref(src))}
            ws = self.t.workspace
            importable = [data.get(r, os.path.join(ws, "resources", r)) for r in importable_assets(ws)]
            lines = [f"{repo} {src} {_describe(src)}" for repo, src in code.items()]
            return [*(at(src, repo) for repo, src in code.items()), *importable], lines
        main = os.path.join(local_workspace(), "resources")
        worktree = {
            repo: src
            for repo, src in code.items()
            if os.path.realpath(src) != os.path.realpath(os.path.join(main, repo))
        }
        heads = {}  # a main-checkout repo ships at its HEAD commit; one that is not a git checkout cannot
        for repo, src in code.items():
            if repo not in worktree:
                with contextlib.suppress(subprocess.CalledProcessError):
                    heads[repo] = _head(src)
        self.refs = {repo: ref for repo, src in {**worktree, **data}.items() if (ref := git_ref(src))}
        self.refs.update({repo: {"commit": head, "dirty": 0} for repo, head in heads.items()})
        kept = f"{self.t.workspace}/resources"
        if self.t.kind == "slurm":
            # develop stage checks a commit out clean
            ship = {**worktree, **heads}
            # an asset repo the set has no worktree of ships at the main checkout's HEAD, as on a box
            assets = {
                repo: _head(os.path.join(main, repo))
                for repo in (sorted(os.listdir(main)) if os.path.isdir(main) and not cluster_assets else [])
                if repo.endswith("_robots") and repo not in data and git_ref(os.path.join(main, repo))
            }
            self.refs.update({repo: {"commit": head, "dirty": 0} for repo, head in assets.items()})
            self.tree = stage_tree(self.t, ship, {**assets, **data}) if ship or data or assets else ""
            lines = []
            for repo, src in code.items():
                if repo in worktree:
                    lines.append(f"{repo} {src} {_describe(src)} -> tree {self.tree}")
                elif repo in heads:
                    lines.append(f"{repo} {src} {heads[repo][:12]} (main checkout HEAD) -> tree {self.tree}")
                else:
                    lines.append(f"{repo} {kept}/{repo} (not a git checkout here: the cluster's copy)")
            lines += [f"{repo} {src} {_describe(src)} -> tree {self.tree}" for repo, src in data.items()]
            lines += [
                f"{repo} {main}/{repo} {head[:12]} (data, main checkout HEAD) -> tree {self.tree}"
                for repo, head in assets.items()
            ]
            return [at(f"/workspace/ext/{repo}", repo) for repo in code], lines
        q = shlex.quote
        res = f"{self.dir}/resources"
        snaps, lines = {}, []
        for repo, src in code.items():
            if repo in worktree:
                snaps[repo], line = self.snapshot(repo, src)
            elif repo in heads:
                with clean_head(src) as head:
                    snaps[repo], line = self.snapshot(repo, head)
                line = f"{line} (main checkout {src} HEAD)"
            else:
                line = f"{repo} {kept}/{repo} (not a git checkout here: the box's copy)"
            lines.append(line)
        for repo, src in data.items():
            snaps[repo], line = self.snapshot(repo, src, outputs=False)
            lines.append(f"{line} (data)")
        # an asset repo the set has no worktree of ships at the main checkout's HEAD: the box's copy may predate the code
        for repo in sorted(os.listdir(main)) if os.path.isdir(main) else []:
            if repo.endswith("_robots") and repo not in data and git_ref(os.path.join(main, repo)):
                snaps[repo], line = self.snapshot_head(repo, os.path.join(main, repo))
                self.refs[repo] = {"commit": _head(os.path.join(main, repo)), "dirty": 0}
                lines.append(f"{line} (data, main checkout HEAD)")
        links = " ".join(f"ln -s {q(s)} {q(res)}/{repo};" for repo, s in snaps.items())
        # the box workspace's repos, then any only the --root install has (e.g. its motion_datasets)
        homes = [self.t.workspace, *([root] if root else [])]
        # a dir holding only the output dirs `snapshot` makes is no checkout, and must not hide the root's
        stub = f"""[ -n "$s" ] && ! echo "$s" | grep -qvxE '{"|".join(SNAPSHOT_RW_DIRS)}'"""
        assets = " ".join(
            f'for d in {q(h)}/resources/*/; do [ -d "$d" ] || continue; s=$(ls -A "$d"); {stub} && continue; n=$(basename "$d"); '
            f'[ -e {q(res)}/"$n" ] || ln -s "${{d%/}}" {q(res)}/"$n"; done;'
            for h in homes
        )
        if self._ssh(f"{links} {assets}").returncode != 0:
            sys.exit(f"[res] could not link the stage's resources on {self.t.host}")
        # an importable asset repo is imported from the stage's link to it (the box's copy, or the --wt snapshot)
        importable = [f"{res}/{r}" for r in importable_assets(local_workspace()) if r not in code]
        return [*(at(f"{res}/{repo}", repo) for repo in code), *importable], lines

    def start(self, argv: list[str]) -> subprocess.Popen:
        """Start the runner in its own process group (pid in ``<stage>/pid``), stdout and stderr merged.

        Args:
            argv: The script's arguments.

        Returns:
            The local process streaming the run (the runner itself, or its ssh).
        """
        q = shlex.quote
        if self.t.kind == "slurm":
            cmd, env = self._exec_cmd(argv)
            self.proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            return self.proc
        if self.t.kind == "local":
            self.proc = subprocess.Popen(
                ["bash", f"{self.dir}/run.sh", *argv],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            Path(f"{self.dir}/pid").write_text(str(self.proc.pid))
        else:
            args = " ".join(q(a) for a in argv)
            remote = f"cd {q(self.dir)} && {{ setsid bash run.sh {args} < /dev/null & echo $! > pid; wait $!; rc=$?; [ $rc -ge 128 ] && [ -s finished ] && rc=$(cat finished); exit $rc; }}"
            self.proc = subprocess.Popen(
                [SSH, *SSH_OPTS, self.t.ssh, remote],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        return self.proc

    def start_detached(self, argv: list[str], submitted: Callable[[], None] | None = None) -> None:
        """Start the runner in its own session, detached from this process (pid in ``<stage>/pid``).

        Args:
            argv: The script's arguments.
            submitted: SLURM: called once the step is submitted, before the wait for its first heartbeat, which
                polls in short SSH sessions so the wait holds none (a launch slot can be released here).
        """
        q = shlex.quote
        if self.t.kind == "slurm":
            cmd, env = self._exec_cmd(argv, "--detach", "--log", f"{self.dir}/wrapper.log")
            started = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL).returncode == 0
            if started and submitted is not None:
                submitted()
            if not started or not self._first_beat():
                self.sh(f"touch {q(self.dir)}/stop")  # a step that starts after all ends at once
                sys.exit(
                    f"[res] the run did not start on job {self.t.job} within {START_S} s; see {self.dir}/wrapper.log"
                )
            return
        if self.t.kind == "local":
            quiet = 'exec bash "$@" > /dev/null 2>&1'  # run.sh writes its own log; wrapper.log is for a failed start
            try:
                with open(f"{self.dir}/wrapper.log", "a") as log:
                    pid = detach.start(["bash", "-c", quiet, "run", f"{self.dir}/run.sh", *argv], log)
            except OSError as e:
                sys.exit(f"[res] could not start the run here: {e}; see {self.dir}/wrapper.log")
            Path(f"{self.dir}/pid").write_text(str(pid))
            return
        args = " ".join(q(a) for a in argv)
        cmd = f"cd {q(self.dir)} && {{ setsid nohup bash run.sh {args} < /dev/null > /dev/null 2>&1 & echo $! > pid; }}"
        if self._ssh(cmd).returncode != 0:
            sys.exit(f"[res] could not start the run on {self.t.host}")

    def _first_beat(self) -> bool:
        """Wait up to START_S for the SLURM runner's first heartbeat, one short SSH session per check."""
        check, deadline, lost = f"[ -e {shlex.quote(self.dir)}/heartbeat ]", time.monotonic() + START_S, 0
        while True:
            rc = self.sh(check)
            if rc == 0:
                return True
            lost = lost + 1 if rc == 255 else 0  # a busy login refuses a session now and then; a lost one, every time
            if lost >= BEAT_LOST or time.monotonic() >= deadline:
                return False
            time.sleep(POLL_S)

    def _exec_cmd(self, argv: list[str], *opts: str) -> tuple[list[str], dict[str, str]]:
        """`develop exec` of this stage's run.sh in the staged tree, on the target's job."""
        run_sh = container_path(self.t, f"{self.dir}/run.sh")
        tree = ["--tree", self.tree] if self.tree else []
        # --own-tmp: runs sharing a node never meet in the container's /tmp (Isaac Lab's /tmp/IsaacLab conversions)
        own = ["--own-tmp"]
        root = ["--root", self.root] if self.root else []
        # a multi-GPU run's step gets every card's CPU share, not one card's
        cards = ["--cards", str(len(self.t.uuids))] if len(self.t.uuids) > 1 else []
        return cluster_dev_cmd(
            self.t.pool, self.t.job, "exec", *tree, *own, *root, *cards, *opts, "--", "bash", run_sh, *argv
        )

    def kill(self) -> bool:
        """Kill the runner's process group on the target (TERM, then KILL) and report whether it is gone."""
        if self.t.kind == "slurm":
            # the container hides the run from the node: ask its runner to stop and wait for its status, which it
            # writes once the card drained; a runner that never started has nothing to stop
            q = shlex.quote
            d = q(self.dir)
            wait = f"[ -e {d}/heartbeat ] || exit 0; for _ in $(seq {STOP_WAIT_S}); do [ -f {d}/status ] && exit 0; sleep 1; done; exit 1"
            self.dead = self.sh(f"touch {d}/stop && {{ {wait}; }}") == 0
            if self.proc is not None and self.proc.poll() is None:
                _kill_local_group(self.proc)
            return self.dead
        if self.t.kind == "local" and self.proc is not None:
            self.dead = _kill_local_group(self.proc)
            return self.dead
        q = shlex.quote
        # alive = a process of the group that is not a zombie (an unreaped exit holds no card)
        live = "ps -eo pgid=,stat= | awk -v p=$p '$1 == p && $2 !~ /^Z/ {f=1} END {exit !f}'"
        script = (
            f"p=$(cat {q(self.dir)}/pid 2>/dev/null) || exit 0; kill -TERM -- -$p 2>/dev/null; "
            f"for _ in $(seq 20); do {live} || exit 0; sleep 0.5; done; "
            f"kill -KILL -- -$p 2>/dev/null; sleep 1; ! {live}"
        )
        self.dead = self.sh(script) == 0
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        return self.dead

    def remove(self, keep_log: bool) -> None:
        """Delete the stage dir; a failed run keeps only its log, MANIFEST and run.sh."""
        q = shlex.quote
        if keep_log:
            self.sh(f"cd {q(self.dir)} 2>/dev/null && rm -rf ckpt env tmp resources")
        else:
            self.sh(f"rm -rf {q(self.dir)}")


def _kill_local_group(proc: subprocess.Popen) -> bool:
    """TERM then KILL a local runner's process group, reaping the leader so its zombie does not count as alive."""
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=wait)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.2)
    return False


LEASE_CHECK_S = 60.0  # how often a run looks for a reservation its lease yields to
POLL_S = 10.0  # how often a polled run (--poll) reads its log and status, one short SSH session each
POLL_LOST_S = 300.0  # a polled run whose polls all fail this long has lost its login's SSH connection
BEAT_STALE_S = 120  # a SLURM runner's heartbeat unchanged this long, with no status, means its hold ended under it


def lease_notice(lease_id: str, holder: str) -> str:
    """What the run's output should say about its lease: it yields to a reservation, or moved to its holder."""
    try:
        with ls.locked_state() as (leases, reservations):
            lease = next((x for x in leases if x.id == lease_id), None)
            res = next((r for r in reservations if lease and r.id == lease.yield_to), None)
    except ls.LeaseStoreError:
        return ""
    if lease is not None and lease.holder != holder:
        return f"[res] PREEMPTED: {lease.holder} took this card ({lease.card}) under its priority; stop this run now"
    if res is not None:
        return (
            f"[res] YIELD: {lease.card} is reserved by {res.holder}, needed {ls.eta_text(res)} ({res.note or res.id});"
            " checkpoint and be ready to stop"
        )
    return ""


def run(stage: Stage, argv: list[str], timeout: float, stall: float, lease: tuple[str, str] = ("", "")) -> int:
    """Stream the run; exit 0 after a Python traceback is a failure, and a timeout or stall kills it.

    Args:
        stage: The prepared stage.
        argv: The script's arguments.
        timeout: Seconds before the run is killed (0 = none).
        stall: Seconds without output before the run is killed (0 = none).
        lease: (lease id, holder) of the card, to announce in the output when it yields to a reservation or moves
            to its holder; the run is never stopped for it.

    Returns:
        The script's exit status, 1 for a traceback with status 0, or 124 when it was killed.
    """
    proc = stage.start(argv)
    lines: queue.Queue = queue.Queue()

    def pump() -> None:
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    start = last = checked = time.monotonic()
    saw_traceback, said = False, ""
    while True:
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            line = ""
        if line is None:
            break
        now = time.monotonic()
        if line:
            last = now
            sys.stdout.write(line)
            sys.stdout.flush()
            saw_traceback |= TRACEBACK in line
        if lease[0] and now - checked >= LEASE_CHECK_S:
            checked = now
            notice = lease_notice(*lease)
            if notice and notice.split(":")[0] != said.split(":")[0]:  # each kind of notice once
                print(notice, file=sys.stderr, flush=True)
            said = notice or said
        why = "timed out" if timeout and now - start > timeout else ""
        why = why or ("stalled (no output)" if stall and now - last > stall else "")
        if why:
            gone = stage.kill()
            state = "gone" if gone else "STILL RUNNING, check the card"
            print(f"[res] {why}; killed the run ({state})", file=sys.stderr)
            return TIMED_OUT
    rc = proc.wait()
    finished = Path(stage.dir, "finished")
    if stage.t.kind == "local" and (rc < 0 or rc >= 128) and finished.is_file() and finished.read_text().strip():
        rc = int(finished.read_text())  # its watcher killed a hung shutdown, before the runner could record this
    stage.dead = stage.t.kind == "local" or rc != 255  # ssh exits 255 when the connection, not the run, ended
    if rc == 0 and saw_traceback:
        print("[res] the script exited 0 but printed a Python traceback; reporting failure", file=sys.stderr)
        return 1
    return rc


def poll_run(stage: Stage, timeout: float, stall: float, lease: tuple[str, str] = ("", "")) -> int:
    """Follow a detached SLURM run by polling its log and status, so it holds no SSH session between polls.

    Args:
        stage: The stage whose runner was started detached.
        timeout: Seconds before the run is killed (0 = none).
        stall: Seconds without output before the run is killed (0 = none).
        lease: (lease id, holder) of the card, to announce a reservation or move notice in the output.

    Returns:
        As ``run``: the script's exit status, 1 for a traceback with status 0 or a runner that died, 124 when it was
        killed, 255 when the login stayed unreachable.
    """
    d = shlex.quote(stage.dir)
    start = last = checked = ok_at = beat_at = time.monotonic()
    off, tail, saw_traceback, said, beat = 0, "", False, "", ""
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")  # a character split across two polls stays whole

    def read() -> tuple[str, str] | None:
        """One poll: print the log's new bytes; return (status, heartbeat mtime), or None when ssh failed."""
        nonlocal off, last, tail, saw_traceback
        # status before size: once the status is written the log is complete, so this read takes all of it
        cmd = (
            f"s=$(cat {d}/status 2>/dev/null); n=$(stat -c %s {d}/log 2>/dev/null || echo 0); "
            f"m=$(stat -c %Y {d}/heartbeat 2>/dev/null); "
            f'echo "$s $n $m"; [ "$n" -gt {off} ] && tail -c +{off + 1} {d}/log | head -c $((n - {off})); true'
        )
        res = stage._ssh(cmd, capture_output=True)
        head, _, body = res.stdout.partition(b"\n")
        fields = head.decode(errors="replace").split(" ")
        if res.returncode != 0 or len(fields) != 3 or not fields[1].isdigit():
            return None
        body = body[: max(0, int(fields[1]) - off)]
        if body:
            off += len(body)
            last = time.monotonic()
            text = utf8.decode(body)
            sys.stdout.write(text)
            sys.stdout.flush()
            saw_traceback |= TRACEBACK in tail + text  # a marker split across two polls
            tail = (tail + text)[-len(TRACEBACK) :]
        return fields[0], fields[2]

    while True:
        got = read()
        now = time.monotonic()
        if got is not None:
            ok_at = now
            status, mtime = got
            if mtime != beat:  # the heartbeat's own clock moved; the node's and the login's clocks may differ
                beat, beat_at = mtime, now
            if status:
                stage.dead = True
                rc = int(status) if status.lstrip("-").isdigit() else 1
                if rc == 0 and saw_traceback:
                    print(
                        "[res] the script exited 0 but printed a Python traceback; reporting failure", file=sys.stderr
                    )
                    return 1
                return rc
            if now - beat_at > BEAT_STALE_S:
                stage.dead = True
                print(f"[res] the run's heartbeat has not moved for {now - beat_at:.0f} s and it wrote no status: its"
                      " hold or node ended under it", file=sys.stderr)  # fmt: skip
                return 1
        elif now - ok_at > POLL_LOST_S:
            print(f"[res] could not reach {stage.t.ssh} for {POLL_LOST_S / 60:.0f} min; the run may still be going"
                  f" in {stage.dir}", file=sys.stderr)  # fmt: skip
            return 255
        if lease[0] and now - checked >= LEASE_CHECK_S:
            checked = now
            notice = lease_notice(*lease)
            if notice and notice.split(":")[0] != said.split(":")[0]:  # each kind of notice once
                print(notice, file=sys.stderr, flush=True)
            said = notice or said
        why = "timed out" if timeout and now - start > timeout else ""
        why = why or ("stalled (no output)" if stall and now - last > stall else "")
        if why:
            gone = stage.kill()
            read()  # the runner's last words as it stopped
            state = "gone" if gone else "STILL RUNNING, check the card"
            print(f"[res] {why}; killed the run ({state})", file=sys.stderr)
            return TIMED_OUT
        time.sleep(POLL_S)


def slurm_profile(report_pool: str, job: str, pools: list[Pool]) -> Pool:
    """The cluster profile to run a SLURM card through: the one named after its job's partition, else the first.

    Args:
        report_pool: The card's report label, ``<site> (<profile>, ...)``.
        job: The job holding the card.
        pools: Configured pools.

    Returns:
        The profile's pool; its #SBATCH options are the ones `develop exec` steps onto the job with.
    """
    profiles = label_profiles(report_pool, pools)
    if not profiles:
        sys.exit(f"[res] no cluster profile for {report_pool}")
    if len(profiles) == 1:  # nothing to choose: no lookup, which an ended job's lease could not answer anyway
        return profiles[0]
    login = profiles[0].settings.get("login", "")
    q = shlex.quote(job)
    # a running job is in squeue; one that ended (its leases still name its runs, e.g. to resume them) only in sacct
    res = subprocess.run(
        [SSH, *MASTER_OPTS, *SSH_OPTS, login, f"squeue -h -j {q} -o %P 2>/dev/null || sacct -X -n -j {q} -o Partition"],
        capture_output=True,
        text=True,
    )
    lines = [x.strip() for x in res.stdout.splitlines() if x.strip()]
    if not lines:
        print(f"[res] cannot read job {job}'s partition on {login} ({(res.stderr.strip() or 'no such job')[:120]});"
              f" using profile {profiles[0].name}", file=sys.stderr)  # fmt: skip
        return profiles[0]
    return next((p for p in profiles if p.name == lines[-1]), profiles[0])


def _lease_card(lease_id: str, holder: str, pools: list[Pool]) -> tuple[Pool, str, int, str, str]:
    """Pool, host, gpu, job and card UUID of a lease the caller already holds.

    Args:
        lease_id: The lease id.
        holder: The caller, who must hold it.
        pools: Configured pools.

    Returns:
        The lease's pool (a cluster profile for a SLURM card), host, GPU index, job and UUID; exits when the lease
        is missing or foreign.
    """
    try:
        with ls.locked_store() as leases:
            found = [x for x in leases if x.id == lease_id]
    except ls.LeaseStoreError as exc:
        sys.exit(f"[res] {exc}")
    if not found:
        sys.exit(f"[res] no lease {lease_id} (see: pls res leases)")
    lease = found[0]
    if lease.holder != holder:
        sys.exit(f"[res] lease {lease_id} is held by {lease.holder}, not {holder}")
    host, _, gpu = lease.card.split(" ")[0].partition(":")
    if ls.is_cpu(lease):  # no card: gpu -1
        pool = next((p for p in pools if p.name == lease.report.split("/")[0] and p.kind == "ssh"), None)
        if pool is None:
            sys.exit(f"[res] CPU lease {lease_id} is on {lease.report}, which is no configured ssh pool")
        return pool, host, -1, "", ""
    if lease.job:
        return slurm_profile(lease.report.split(" job ")[0], lease.job, pools), host, int(gpu), lease.job, lease.key
    name = lease.report.split("/")[0]
    pool = next((p for p in pools if p.name == name), None)
    if pool is None:
        sys.exit(f"[res] lease {lease_id} is on {lease.report}, which eval cannot run on")
    return pool, host, int(gpu), "", lease.key if lease.key.startswith("GPU-") else ""


def _touch_lease(lease_id: str) -> None:
    """Mark a lease active, so a long staging does not let it lapse before the script starts."""
    with ls.locked_store() as leases:
        for lease in leases:
            if lease.id == lease_id:
                lease.last_active, lease.idle_since = time.time(), 0.0


STAGING_TOUCH_S = 300.0  # well inside the lease windows, so a stage of any length never looks unused


class _LeaseHeartbeat:
    """Keeps a lease active from start() to stop() (staging leaves the card idle); stop() may be called twice."""

    def __init__(self, *lease_ids: str) -> None:
        self.lease_ids, self._stop = [i for i in lease_ids if i], threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def _beat(self) -> None:
        while True:
            for lease_id in self.lease_ids:
                with contextlib.suppress(ls.LeaseStoreError):
                    _touch_lease(lease_id)
            if self._stop.wait(STAGING_TOUCH_S):
                return

    def start(self) -> _LeaseHeartbeat:
        if self.lease_ids:
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


def resolve_on(spec: str, pools: list[Pool]) -> str:
    """``--on`` with ``local`` as this machine's host name, refused when no pool eval runs on can hold it.

    Args:
        spec: ``host:gpu`` or ``host:job:gpu``; ``local:<gpu>`` names this machine's card.
        pools: Configured pools.

    Returns:
        The card spec for the claim. A SLURM node is left for the claim's probe to find.
    """
    host, sep, rest = spec.partition(":")
    has_local = any(p.kind == "local" for p in pools)
    if host == "local" and has_local:
        host = os.uname().nodename.split(".")[0]
    known = {os.uname().nodename.split(".")[0]} if has_local else set()
    known |= {h for p in pools if p.kind == "ssh" for h in p.settings.get("hosts", [])}
    if host not in known and not any(p.kind == "slurm" for p in pools):
        other = "/".join(sorted({p.kind for p in pools if p.kind not in SUPPORTED})) or "other"
        sys.exit(f"[res] --on {spec}: not a host of a local, ssh or slurm pool; eval does not run on {other} pools")
    return f"{host}{sep}{rest}"


def _interrupt(signum: int, _frame: object) -> None:
    raise KeyboardInterrupt(signal.Signals(signum).name)


def _defines_flag(path: str, flag: str) -> bool:
    """Whether the script registers ``flag`` as an argument of its own."""
    try:
        return f'"{flag}"' in Path(path).read_text(errors="replace")
    except OSError:
        return False


def _takes_launcher_args(path: str) -> bool:
    """Whether the script registers Isaac Lab's launcher arguments (``--device`` among them)."""
    try:
        return "add_app_launcher_args" in Path(path).read_text(errors="replace")
    except OSError:
        return False


def _repo_script(
    spec: str, wt: str, siblings: dict[str, tuple[str, str]] | None = None, tree: str = ""
) -> tuple[str, str]:
    """``(repo, path)`` for a ``<repo>:<path>`` script inside a shipped package repo, else ``("", "")``.

    Args:
        spec: The script argument.
        wt: The worktree set, which decides where the file is checked.
        siblings: The ``--with`` repos, which ship too.
        tree: A staged tree the run uses, whose own copy ``use_tree`` checks instead.

    Returns:
        The repo and the path within it; exits when the repo is not shipped or the file is missing.
    """
    if os.path.exists(spec) or ":" not in spec:
        return "", ""
    repo, _, rel = spec.partition(":")
    if tree and repo not in (siblings or {}):
        if not re.fullmatch(r"[\w.-]+", repo) or not rel or rel.startswith("/") or ".." in rel.split("/"):
            sys.exit(f"[res] {spec}: give <repo>:<path within the repo>")
        return repo, rel
    code = {**local_code(local_workspace(), wt), **{n: src for n, (src, _) in (siblings or {}).items()}}
    if repo not in code and (new := _worktree_env().LEGACY_REPOS.get(repo)) in code:
        print(f"[res] {spec}: {repo} is now {new}", file=sys.stderr)
        repo = new
    if repo not in code:
        sys.exit(f"[res] {spec}: {repo} is not a shipped repo ({', '.join(code)})")
    if not os.path.isfile(os.path.join(code[repo], rel)):
        sys.exit(f"[res] {spec}: no {rel} in {code[repo]}")
    return repo, rel


def _release_claimed(lease_ids: list[str], own_dir: str) -> set[str]:
    """Release the leases a finished run claimed, keeping any another run joined (live, or detached on its stage).

    Args:
        lease_ids: The leases the run claimed.
        own_dir: The run's own stage dir, which does not count as another run.

    Returns:
        The ids kept for the other runs on them.
    """
    with ls.locked_store() as leases:
        held = {
            x.id for x in leases if x.id in lease_ids and (ls.joiners_live(x) or ({*x.stages, x.stage} - {"", own_dir}))
        }
        leases[:] = [x for x in leases if x.id not in set(lease_ids) - held]
    if released := [i for i in lease_ids if i not in held]:
        print(f"[res] released {', '.join(released)}", file=sys.stderr)
    if held:
        print(f"[res] KEPT lease(s) {', '.join(sorted(held))} for the other runs on them", file=sys.stderr)
    return held


def _set_joined(lease_ids: list[str], add: bool) -> None:
    """Note this `pls run` on (or take it off) the leases it runs on beside another run, so theirs keep them held."""
    if not lease_ids:
        return
    pid = os.getpid()
    with ls.locked_store() as leases:
        for lease in leases:
            if lease.id in lease_ids:
                lease.joined = [p for p in lease.joined if p != pid and ls.pls_run_live(p)] + ([pid] if add else [])


def _clear_runner(lease_ids: Collection[str]) -> None:
    """Take this `pls run` off the leases as the process whose run is on their cards."""
    with ls.locked_store() as leases:
        for lease in leases:
            if lease.id in lease_ids and lease.runner_pid == os.getpid():
                lease.runner_pid = 0


def _record_stage(lease_id: str, stage_dir: str, note: str = "") -> None:
    """Note the detached run's stage on its lease, beside any earlier ones, so `pls run --stop <lease>` finds them all.

    Args:
        lease_id: The lease the run holds ("" records nothing).
        stage_dir: The run's stage dir.
        note: The run's description, which replaces the lease's note so status names the run now on the card.
    """
    if not lease_id:
        return
    with ls.locked_store() as leases:
        for lease in leases:
            if lease.id == lease_id:
                lease.stage = stage_dir
                if stage_dir not in lease.stages:
                    lease.stages.append(stage_dir)
                if note:
                    lease.note = note


def launch_note(note: str, script: str, run_args: list[str]) -> str:
    """What a detached launch tells status it is: its --note, else the script and its --run_name."""
    if note:
        return note
    name = next((b for a, b in itertools.pairwise(run_args) if a == "--run_name"), "")
    name = name or next((a.split("=", 1)[1] for a in run_args if a.startswith("--run_name=")), "")
    return f"{os.path.basename(script)} {name}".strip()


def _print_detached(stage: Stage, lease_id: str, holder: str) -> None:
    """How to follow, stop and release a detached run."""
    q = shlex.quote
    opts = " ".join(q(o) for o in stage.t.ssh_opts) if stage.t.kind == "slurm" else ""
    on = (
        (lambda c: f"ssh {opts + ' ' if opts else ''}{stage.t.ssh} {q(c)}")
        if stage.t.kind != "local"
        else (lambda c: c)
    )
    where = stage.t.where + (f" of job {stage.t.job}" if stage.t.job else "")
    print(f"[res] started detached on {where} (stage {stage.dir})", file=sys.stderr)
    print(f"[res] follow: {on('tail -f ' + q(stage.dir + '/log'))}", file=sys.stderr)
    if lease_id:
        print(
            f"[res] stop:   pls run --stop {lease_id} --holder {q(holder)}  (stops the run, releases the lease)",
            file=sys.stderr,
        )
    elif stage.t.kind == "slurm":
        print(f"[res] stop:   {on('touch ' + q(stage.dir + '/stop'))}", file=sys.stderr)
    else:
        print(f"[res] stop:   {on('kill -TERM -- -$(cat ' + q(stage.dir + '/pid') + ')')}", file=sys.stderr)
    if stage.t.kind == "slurm":
        print(
            f"[res] alive while {stage.dir}/heartbeat is fresh (every {HEARTBEAT_S} s); the exit status lands in status",
            file=sys.stderr,
        )
    if lease_id:
        ends = "`pls res status` finds the run gone" if stage.t.cores or stage.t.kind == "ssh" else "the card idles"
        print(f"[res] lease {lease_id} stays held while the run lives; it releases once {ends}", file=sys.stderr)


def cmd_stop_stage(on: str, stage_id: str, holder: str, pools: list[Pool]) -> int:
    """Stop a detached run no lease records any more (`pls run --stop --stage <id> --on <cluster|host>`).

    Args:
        on: The SLURM cluster, or the ssh box, the stage is on.
        stage_id: The stage dir, or its last component.
        holder: The caller, whom the run's recorded launch must name as its holder.

    Returns:
        0 once the run is gone, 1 when it may still hold its card.
    """
    pool = next((p for p in pools if p.name == on), None) or next(
        (p for p in pools if p.kind == "ssh" and on in p.settings.get("hosts", [])), None
    )
    if pool is None or pool.kind not in ("slurm", "ssh"):
        sys.exit(f"[res] --stop --stage takes --on <a SLURM cluster or an ssh box>, not {on!r}")
    # a login-node shell is all a SLURM stop needs: the runner polls its stage's stop file
    t = make_target(pool, "login", 0, "-", "-") if pool.kind == "slurm" else make_target(pool, on, 0)
    name = stage_id.rstrip("/").rsplit("/", 1)[-1]
    stage = Stage(t)
    stage.dir = stage_id if stage_id.startswith("/") else f"{t.scratch}/res-eval/{name}"
    with ls.locked_store() as leases:
        held = [x.id for x in leases if any(d.rstrip("/").endswith("/" + name) for d in (*x.stages, x.stage) if d)]
    if held:
        sys.exit(
            f"[res] lease {held[0]} records stage {name}: stop it with `pls run --stop lease:{held[0]} --stage {name}`"
        )
    q = shlex.quote
    raw = follow._probe(stage, f"cat {q(stage.dir)}/pls_argv.json 2>/dev/null")
    if not raw.strip():
        sys.exit(f"[res] {on} has no stage {name} with a recorded launch ({stage.dir}/pls_argv.json)")
    argv = json.loads(raw)
    owner = next((b for a, b in itertools.pairwise(argv) if a == "--holder"), "")
    if owner != holder:
        sys.exit(
            f"[res] stage {name} was launched by {owner or 'an unnamed holder'}, not {holder}; it is theirs to stop"
        )
    if stage.sh(f"[ -f {q(stage.dir)}/status ]") == 0:
        print(f"[res] the run in {name} already ended (its status is written); nothing to stop", file=sys.stderr)
        return 0
    gone = stage.kill()
    print(f"[res] stopped the run in {stage.dir} ({'gone' if gone else 'STILL RUNNING, check the card'})",
          file=sys.stderr)  # fmt: skip
    return 0 if gone else 1


def cmd_stop(lease_id: str, holder: str, pools: list[Pool], only: str = "", keep_lease: bool = False) -> int:
    """Stop the detached runs on a lease (`pls run --stop`), keep their logs, and release its leases once all are gone.

    Args:
        lease_id: The lease the runs were started on (its id, or ``lease:<id>``).
        holder: The caller, who must hold the lease.
        pools: Configured pools.
        only: One run to stop, by its stage dir or the dir's last component (``--stage``); the lease keeps its other
            runs and its card while any remain.
        keep_lease: Keep the leases held once their runs are gone (``--keep-lease``), e.g. to relaunch on the card.

    Returns:
        0 when the runs stopped are gone (and, once none is left, the leases of every card of a ``--gpus`` run
        released), 1 when a run may still hold the card.
    """
    lease_id = lease_id.removeprefix("lease:")
    pool, host, gpu, job, uuid_ = _lease_card(lease_id, holder, pools)
    with ls.locked_store() as leases:
        mine = next(x for x in leases if x.id == lease_id)
        if ls.batch_live(mine):
            sys.exit(
                f"[res] a `pls run --jobs` batch is working through {lease_id}: stop it with `kill {mine.batch_pid}`"
            )
        # every detached run started on the lease, the newest last; a lease from before `stages` names only one
        stage_dirs = list(mine.stages) or ([mine.stage] if mine.stage else [])
    if only:
        picked = [d for d in stage_dirs if only in (d, d.rstrip("/").rsplit("/", 1)[-1])]
        if not picked:
            known = ", ".join(d.rstrip("/").rsplit("/", 1)[-1] for d in stage_dirs) or "none"
            sys.exit(f"[res] lease {lease_id} records no run in stage {only} (its stages: {known})")
        rest, stage_dirs = [d for d in stage_dirs if d not in picked], picked
    else:
        rest = []
    if not stage_dirs:  # releasing it would leave its run on a card that reads free
        print(
            f"[res] KEPT lease {lease_id}: it records no detached run (adopted, attached, or started before --stop"
            f" existed), so nothing was stopped. Stop the run on {host}:{gpu} yourself, then `pls res release"
            f" {lease_id} --holder {shlex.quote(holder)}`; or release it and re-claim the card with"
            " `pls res claim <card> --adopt --stage <its stage dir>` so --stop can reach it",
            file=sys.stderr,
        )
        return 1
    t = make_target(pool, host, gpu, job, uuid_)
    if rest:  # a run that already ended (or a transferred lease's previous holder's) keeps nothing
        probe = Stage(t)
        q = shlex.quote
        # ended: its status is written, its stage was removed, or (SLURM) its runner's heartbeat went stale
        stale = '|| [ -n "$(find {d}/heartbeat -mmin +2 2>/dev/null)" ]' if t.kind == "slurm" else ""
        ended = [d for d in rest if probe.sh(f"[ -f {q(d)}/status ] || [ ! -d {q(d)} ] {stale.format(d=q(d))}") == 0]
        if ended:
            with ls.locked_store() as leases:
                for lease in leases:
                    if set(lease.stages) & set(ended):
                        lease.stages = [d for d in lease.stages if d not in ended]
                        lease.stage = lease.stages[-1] if lease.stages else ""
            names = ", ".join(d.rstrip("/").rsplit("/", 1)[-1] for d in ended)
            print(f"[res] dropped the lease's record of runs that already ended ({names})", file=sys.stderr)
            rest = [d for d in rest if d not in ended]
    gone = True
    for stage_dir in stage_dirs:
        stage = Stage(t)
        stage.dir = stage_dir
        ended = stage.kill()
        print(
            f"[res] stopped the run in {stage_dir} ({'gone' if ended else 'STILL RUNNING, check the card'})",
            file=sys.stderr,
        )
        if ended:
            stage.remove(keep_log=True)
            where = t.ssh if t.kind == "slurm" else t.host
            print(f"[res] log kept at {where}:{stage_dir}/log", file=sys.stderr)
        gone = gone and ended
    if not gone:
        print(f"[res] KEPT lease {lease_id}: a run may still hold the card", file=sys.stderr)
        return 1
    if rest:  # the lease's other runs keep it, and its card, until they are stopped too
        with ls.locked_store() as leases:
            emptied = []  # a --gpus run's other cards whose leases recorded only the stopped run
            for lease in leases:
                if lease.id == lease_id or set(lease.stages) & set(stage_dirs):
                    lease.stages = [d for d in lease.stages if d not in stage_dirs]
                    lease.stage = lease.stages[-1] if lease.stages else lease.stage
                    if lease.id != lease_id and not lease.stages:
                        emptied.append(lease.id)
                        lease.stage = ""
            if keep_lease:
                emptied = []
            leases[:] = [x for x in leases if x.id not in emptied]
        names = ", ".join(d.rstrip("/").rsplit("/", 1)[-1] for d in rest)
        print(f"[res] KEPT lease {lease_id} for its other runs ({names})", file=sys.stderr)
        if emptied:
            print(f"[res] released {', '.join(emptied)}", file=sys.stderr)
        return 0
    with ls.locked_store() as leases:  # a --gpus run's other cards hold leases naming the same stage
        # another card's lease goes only when every run it records was stopped here: one reused since keeps its card
        ours = set(stage_dirs)
        runs = {x.id: set(x.stages) or ({x.stage} - {""}) for x in leases}
        ids = [lease_id, *(x.id for x in leases if x.id != lease_id and runs[x.id] and runs[x.id] <= ours)]
        joined = [p for x in leases if x.id == lease_id for p in ls.joiners_live(x)]
        if joined and not keep_lease:  # a foreground run that joined the lease still runs on its card
            for x in leases:
                if x.id == lease_id:
                    x.stages, x.stage = [], ""
            ids = [i for i in ids if i != lease_id]
        if keep_lease:  # held, with no run recorded: the holder's next launch on the card finds it free
            now = time.time()  # the relaunch gets a full idle window from here
            for x in leases:
                if x.id in ids:
                    x.stages, x.stage = [], ""
                    x.last_active, x.idle_since = now, 0.0
        else:
            leases[:] = [x for x in leases if x.id not in ids]
    if keep_lease:
        print(
            f"[res] KEPT lease(s) {', '.join(ids)} for your next run: `pls run --on lease:{lease_id}`", file=sys.stderr
        )
    else:
        if joined:
            print(f"[res] KEPT lease {lease_id} for the run that joined it (pls run {joined[0]})", file=sys.stderr)
        if ids:
            print(f"[res] released {', '.join(ids)}", file=sys.stderr)
    return 0


SLURM_CPUS = "on SLURM a job gets its CPUs from its own allocation (the profile's #SBATCH options), not from --cpus"


def claim_cpus(args: argparse.Namespace, pools: list[Pool]) -> tuple[Pool, str, ls.Lease]:
    """Lease ``args.cpus`` cores of the ssh box ``args.on`` names, within this user's CPU budget there; no card.

    The box is read first (its core count, and which of this user's CPU runs there are gone, whose leases are
    released). The budget is the pool's ``cpu_budget``, else half the box's cores; the cores are the highest-numbered
    ones no other CPU lease of this user pins there.

    Args:
        args: The parsed `pls run` arguments (``on``, ``cpus``, ``holder``, ``note``).
        pools: Configured pools.

    Returns:
        The box's pool, the host, and the new lease; exits when refused.
    """
    ls.check_holder(args.holder, pools)
    host, _, rest = args.on.partition(":")
    if rest and rest != "cpu":
        sys.exit(f"[res] --cpus claims no card: name the box (--on {host}), not a card ({args.on})")
    pool = ssh_pool_of(host, pools)
    if pool is None:
        named = next((p for p in pools if p.name == host), None)
        if (named.kind == "slurm") if named is not None else any(p.kind == "slurm" for p in pools):
            sys.exit(f"[res] --cpus runs on an ssh box's cores; {host} is no ssh-pool host, and {SLURM_CPUS}")
        if named is not None and named.kind == "ray":
            sys.exit("[res] --cpus runs on an ssh box's cores; Ray schedules a job's CPUs itself")
        boxes = sorted({h for p in pools if p.kind == "ssh" for h in p.settings.get("hosts", [])})
        sys.exit(f"[res] --cpus runs on a host of an ssh pool ({', '.join(boxes) or 'none configured'}), not {host}")
    domain = pool.settings.get("domain")
    host = next(h for h in pool.settings.get("hosts", []) if host in (h, f"{h}.{domain}"))  # as the probe names it
    t = make_target(pool, host, -1)
    label, owner = f"{pool.name}/{host}", t.ssh.split("@")[0]
    try:
        with ls.locked_store() as leases:
            stages = [x.stage for x in leases if ls.is_cpu(x) and x.report == label and x.stage]
    except ls.LeaseStoreError as exc:
        sys.exit(f"[res] nothing claimed: {exc}")
    state = box_cpu_state(t.ssh, stages, ls.CPU_START_S // 60)
    if state is None:
        sys.exit(f"[res] could not read {host}'s cores over ssh ({t.ssh}); nothing claimed")
    nproc, ended = state
    try:
        budget = ls.cpu_budget(pool.settings.get("cpu_budget"), nproc)
    except ValueError as exc:
        sys.exit(f"[res] pool {pool.name}: {exc}")
    if args.cpus > nproc:
        sys.exit(f"[res] --cpus {args.cpus}: {host} has {nproc} cores; nothing claimed")
    refused = ""
    try:
        with ls.locked_store() as leases:  # the reaped leases are written back even when the claim is refused
            for lease, why in ls.reap_cpu(leases, label, ended):
                print(f"[res] released {lease.id} ({lease.card}, {lease.holder}): {why}", file=sys.stderr)
            mine = [x for x in leases if ls.is_cpu(x) and x.report == label and x.owner == owner]
            used = sum(x.cpus for x in mine)
            if used + args.cpus > budget:
                source = (
                    f"cpu_budget of pool {pool.name}" if "cpu_budget" in pool.settings else f"half its {nproc} cores"
                )
                held = ", ".join(f"{x.id} ({x.holder}, {x.cpus})" for x in mine) or "none"
                refused = (
                    f"[res] --cpus {args.cpus} on {host} would put {used + args.cpus} cores under your CPU runs there,"
                    f" over its budget of {budget} ({source}; set cpu_budget under [compute.{pool.name}] in"
                    f" compute.local.toml to change it); your CPU leases there: {held}; nothing claimed"
                )
            else:
                cores = ls.pick_cores(nproc, args.cpus, set().union(*(ls.parse_cores(x.cores) for x in mine)))
                note = args.note or f"pls run --cpus {args.cpus}"
                lease = ls.new_cpu_lease(label, host, owner, args.holder, note, args.cpus, cores)
                leases.append(lease)
    except ls.LeaseStoreError as exc:
        sys.exit(f"[res] nothing claimed: {exc}")
    if refused:
        sys.exit(refused)
    return pool, host, lease


def cmd_eval(args: argparse.Namespace, pools: list[Pool], claim: Callable) -> None:
    """Run a script on one leased card, then kill what is left of it, clean up and release the lease it took.

    Args:
        args: The parsed `pls run --on <card>` arguments (with ``script_args``).
        pools: Configured pools.
        claim: ``res.claim``, which leases the card.
    """
    siblings = sibling_args(args.with_ or [], local_code(local_workspace(), args.wt))
    if args.cmd:  # a command line, run as given on the card: nothing to check or ship but the code
        repo, rel, script = "", "", args.script
    else:
        repo, rel = _repo_script(args.script, args.wt, siblings, args.tree)
        script = os.path.abspath(args.script) if not repo else rel
        if not repo and not os.path.isfile(script):
            sys.exit(f"[res] no script {args.script}")
    run_args = [args.script, *args.script_args] if args.cmd else args.script_args
    if repo in siblings:
        local_file = os.path.join(siblings[repo][0], rel)
    else:
        shipped = local_code(local_workspace(), args.wt)  # a --tree script's repo may be only in the tree
        local_file = script if not repo else os.path.join(shipped[repo], rel) if repo in shipped else ""
    launcher = not args.cmd and _takes_launcher_args(local_file)
    if args.lease and "," in args.lease:
        sys.exit("[res] several leases (lease:A,B) run a job list: add --jobs FILE --out DIR")
    if sum(map(bool, (args.on, args.any, args.lease))) != 1:
        sys.exit("[res] pick the card with exactly one of --on host:gpu, --any or --lease <id>")
    if args.venv and args.root:
        sys.exit("[res] --venv builds a venv and --root uses an install root's: pass one")
    env = parse_env(args.env or [])
    refs = parse_checkpoints(args.checkpoint or [])
    if clash := sorted(set(env) & {var for _, var in siblings.values()}):
        sys.exit(f"[res] --env {', '.join(clash)} and --with both set it; --with points it at the shipped copy")
    if args.wt and not args.tree and not args.allow_dirty and (dirty := dirty_worktrees(local_workspace(), args.wt)):
        sys.exit(
            f"[res] --wt {args.wt} has uncommitted changes in {', '.join(dirty)}: commit them, since a replay restages"
            " the run's recorded commits, or pass --allow-dirty"
        )
    if args.gpus < 1:
        sys.exit(f"[res] --gpus takes a card count of 1 or more, not {args.gpus}")
    if args.gpus > 1 and (args.lease or args.any or not args.on):
        sys.exit("[res] --gpus N takes --on <node>: a SLURM node as host or host:job (pls res status shows them)")
    if (
        args.gpus > 1
        and not args.cmd
        and "--distributed" not in run_args
        and _defines_flag(local_file, "--distributed")
    ):
        # without it every rank builds on cuda:0 and the runner refuses the second rank's device
        run_args = [*run_args, "--distributed"]
        print(f"[res] --gpus {args.gpus}: adding --distributed for {os.path.basename(local_file)}", file=sys.stderr)
    if args.cpus < 0:
        sys.exit(f"[res] --cpus takes a core count of 1 or more, not {args.cpus}")
    if args.cpus:
        if not args.on or args.pool or args.gpus > 1 or args.tree or args.wait is not None or args.min_free_gb:
            sys.exit(
                "[res] --cpus N runs on N cores of the ssh box --on names (--on <host>), with no card: not with --any,"
                " --pool, lease:<id>, --gpus, --tree, --wait or --min-free-gb"
            )
        refuse_device(run_args)  # before anything is claimed
    if args.lease and args.wait is not None:  # wait for its card as for a named one
        _, host, gpu, job, _ = _lease_card(args.lease, args.holder, pools)
        if gpu >= 0:
            args.lease, args.on = None, ":".join([host, *([job] if job else []), str(gpu)])
    taken, job, uuid, extra, reused = None, "", "", [], set()
    model = ""  # the claimed card's, for the render check
    if args.cpus:
        pool, host, taken = claim_cpus(args, pools)
        gpu = -1
        print(f"[res] leased {taken.id}: {taken.cpus} cores ({taken.cores}) of {host}, no GPU, for {args.holder}",
              file=sys.stderr)  # fmt: skip
    elif args.lease:
        pool, host, gpu, job, uuid = _lease_card(args.lease, args.holder, pools)
        if gpu < 0:
            sys.exit(f"[res] lease {args.lease} holds cores, not a card: start a CPU run with --on <host> --cpus N")
    else:
        named = [p for p in pools if any(p.name.startswith(s) for s in args.pool or [])]
        if args.pool and named and not any(p.kind in SUPPORTED for p in named):
            make_target(named[0], "", 0)  # exits with the per-backend hint
        on = resolve_on(args.on, pools) if args.on else ""
        on = own_card(on, args.holder) if args.gpus == 1 else on
        # a cluster job's cards only when named: --any stays on the boxes unless --pool picks a cluster
        usable = [p for p in pools if p.kind in SUPPORTED and (p.kind != "slurm" or on or p in named)]
        ns = argparse.Namespace(
            cards=[on] if on and args.gpus == 1 else [],
            any=args.any or args.gpus > 1,
            count=args.gpus,
            within=on if args.gpus > 1 else "",  # N free cards of this one node
            one_host=args.gpus > 1,
            min_free_gb=args.min_free_gb,
            share=args.share,
            share_mine=args.share_mine,
            share_recorders=args.share_recorders,
            recorder=os.path.basename(script) in RTX_RECORDERS,
            pool=args.pool,
            holder=args.holder,
            note=args.note or f"pls run {os.path.basename(script)}",
            for_=0.0,
            wait=args.wait,
            reuse=args.gpus == 1,
            runner_pid=os.getpid(),
        )
        claimed = claim(ns, usable)[0]
        reused = getattr(ns, "reused", set())  # the holder's own leases the run used: they stay held afterwards
        (taken, card, rep), extra = claimed[0], [x[0] for x in claimed[1:]]
        model = card.model
        host, gpu = card.host, card.index
        for lease, _, _ in claimed:
            verb = "using your lease" if lease.id in reused else "leased"
            print(f"[res] {verb} {lease.id}: {lease.card} for {args.holder}", file=sys.stderr)
        if extra and rep.kind != "slurm":  # inside the claim's own flow: drop the leases before refusing
            with ls.locked_store() as leases:
                leases[:] = [x for x in leases if x.id not in {y[0].id for y in claimed} - reused]
            sys.exit("[res] --gpus runs on a SLURM node; box cards take one card per run")
        if rep.kind == "slurm":
            pool, job, uuid = None, card.job, card.uuid
        else:
            pool, uuid = next(p for p in pools if p.name == rep.pool.split("/")[0]), card.uuid
    # a run on a lease another run may hold too: note it there, so that run's end does not release the card under it
    joins = sorted(reused | ({args.lease} if args.lease and not args.cpus else set()))
    _set_joined(joins, add=True)
    rc, stage, detached, staging, slot, polled = 1, None, False, None, None, False
    handlers = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        if pool is None:  # inside the try, so a refusal still releases the lease
            pool = slurm_profile(rep.pool, job, pools)
        refuse_unrenderable(script, run_args, pool, model)
        t = make_target(pool, host, gpu, job, uuid)
        t.extra_uuids = tuple(c.uuid for _, c, _ in claimed[1:]) if extra else ()
        t.cores = taken.cores if args.cpus else ""
        run_args = fill_device(run_args, t, launcher)  # before staging, so a wrong cuda:N costs nothing
        if t.kind == "slurm":  # staging and submitting share the login's few SSH sessions with other launches
            slot = LaunchSlot(t.ssh, int(pool.settings.get("launch_slots", LAUNCH_SLOTS))).acquire()
        if t.kind != "slurm":  # the pool's guardrails, before anything is staged
            args.timeout = pool_timeout(pool, args.timeout)
            check_free_disk(t, pool)
        if t.kind == "ssh" and args.root:
            args.root = resolve_root(t, args.root)
        elif t.kind == "ssh" and not (args.venv or args.cmd or args.cpus):
            refuse_isaac_lab_2(t, pool)
        shared = {}
        if t.kind == "slurm" and not args.tree:
            shared = refuse_stale_data(t, args.keep_cluster_data, args.known_differs)
        if args.cluster_assets and not args.tree:
            use = f"{t.pool}'s own copy" if t.kind == "slurm" else "this workspace's HEAD, which may not be what it had"
            print(f"[res] WARNING: the run's launch recorded no robot repo commit: relaunching it on {use}",
                  file=sys.stderr)  # fmt: skip
        staging = _LeaseHeartbeat(taken.id if taken is not None else args.lease or "", *(x.id for x in extra)).start()
        stage = Stage(t)
        stage.make()
        if args.cpus:  # its run's end on the box is what releases a CPU lease, detached or not
            _record_stage(taken.id, stage.dir)
        paths = {ref.name: container_path(t, stage.link_checkpoint(fetch_checkpoint(ref), ref.name)) for ref in refs}
        source = t.workspace if t.kind == "local" else local_workspace()
        if args.tree:  # an already-staged tree, every repo as it was staged
            if t.kind != "slurm":
                sys.exit("[res] --tree runs in a cluster's staged code tree: a SLURM card (box cards ship --wt)")
            line, named = use_tree(t, args.tree, *((repo, rel) if repo and repo not in siblings else ()))
            pythonpath, manifest, stage.tree, repo = [], [line], args.tree, named or repo
        else:
            code = local_code(source, args.wt)
            deploy = {dep: var for dep, var in _worktree_env().DEPLOY_REPOS.items() if dep in code}
            for dep in deploy if t.kind != "local" else ():  # only a deploy-sim run needs it, so it warns
                if pointers := lfs_pointers(code[dep]):
                    print(
                        f"[res] WARNING: {dep} at {code[dep]} has {len(pointers)} git-lfs pointer(s), not content"
                        f" ({', '.join(pointers[:3])}): a deploy sim cannot load them; run `git lfs pull` there",
                        file=sys.stderr,
                    )
            pythonpath, manifest = stage.sync_code(
                code, local_data(source, args.wt), args.root or "", args.cluster_assets
            )
            roots = dict(zip(code, pythonpath[: len(code)], strict=True))
            # found through its variable (an ssh snapshot is not beside hcrl_sim2real's), never imported
            for dep, var in deploy.items():
                env.setdefault(var, roots[dep])
            pythonpath = [p for p in pythonpath if p not in {roots[dep] for dep in deploy}]
        with_paths = []  # the --with repos a SLURM container imports, after its own tree
        for name, (src, var) in siblings.items():  # a sibling repo, found through its variable and PYTHONPATH
            if t.kind == "local":
                env[var] = src
                manifest.append(f"{name} {src} {_describe(src)} (in place, {var})")
            else:  # a SLURM snapshot sits on the cluster's scratch, which its container sees under artifacts/
                snap, line = stage.snapshot(name, src, outputs=False)
                env[var] = container_path(t, snap)
                manifest.append(f"{line} ({var})")
            pythonpath.append(container_path(t, env[var]))
            with_paths.append(env[var])
        if args.root:
            manifest.append(f"python {args.root}/venv (--root)")
        if args.allow_dirty:
            manifest.append("--allow-dirty: a worktree's uncommitted changes ship too")
        stage.write("\n".join(manifest) + "\n", "MANIFEST", mode=0o644)
        # the code a run ran, for its W&B config under pls_refs: a replay restages the commits, or --tree reuses the tree
        pls_refs = {"repos": stage.refs, "tree": stage.tree, "wt": args.wt, "root": args.root, "manifest": manifest}
        if shared:
            pls_refs["shared_data"] = shared
        stage.write(json.dumps({"pls_refs": {"value": pls_refs}}) + "\n", "wandb_config.yaml", mode=0o644)
        if raw := getattr(args, "raw_argv", None):  # the launch, as `pls run --move` relaunches it
            stage.write(json.dumps(raw) + "\n", "pls_argv.json", mode=0o644)
        if wants_async_recorder(args, script, run_args):  # until one is confirmed, `pls run --watch` arms it
            stage.write("pending\n", follow.RECORDER_FILE, mode=0o644)
        # snapshots are read-only, runs may be concurrent and a stage is removed after a success, so relative outputs
        # (train.py's logs/, a census's tables) go to a writable working dir of this run's own, kept afterwards
        work = container_path(t, f"{t.scratch}/res-eval/work/{os.path.basename(stage.dir)}")
        if args.cmd:  # from the box workspace (its manager root), or the run's work dir in a SLURM container
            target_script, cwd = "", work if t.kind == "slurm" else ""
        elif repo in siblings:  # a --with repo's own file, from the run's work dir
            target_script, cwd = f"{container_path(t, env[siblings[repo][1]])}/{rel}", work
        elif repo:  # run the shipped repo's own file, from its root, so its sibling imports resolve
            root = f"/workspace/ext/{repo}" if args.tree else _worktree_env().repo_root(roots[repo], repo)
            target_script, cwd = f"{root}/{rel}", work
        else:
            put = stage.put(script, os.path.basename(script), mode=0o644)
            cwd, target_script = work if t.kind == "slurm" else "", container_path(t, put)
        # wandb.init reads config-defaults.yaml from the cwd; only a run's own work dir gets one, never the workspace
        refs_file = container_path(t, f"{stage.dir}/wandb_config.yaml") if cwd == work else ""
        # the dir holding the run's staged repos (each at <dir>/<repo>), so a --cmd can cd into the staged code: a
        # --cmd starts in the box workspace, whose resources/ are that box's own checkouts, not this run's code
        if args.tree or pythonpath:
            env["PLS_RESOURCES"] = "/workspace/ext" if args.tree else posixpath.dirname(pythonpath[0])
        lines = [f"{k}={shlex.quote(v)}" for k, v in {**wandb_env(), **env, **paths}.items()]
        stage.write("\n".join(lines) + "\n", "env")
        names = sorted({**env, **paths})
        if t.kind == "slurm":
            if args.venv:
                sys.exit("[res] --venv runs on box cards only; a SLURM run uses the cluster's container")
            # --root: the step runs in the root's bookworm image (develop exec --root), the same mounts as ilab's
            stage.root = args.root
            python = f"{args.root}/venv/bin/python" if args.root else ""
            runner = slurm_runner_script(
                t,
                container_path(t, stage.dir),
                target_script,
                names,
                cwd,
                python=python,
                command=args.cmd,
                refs=refs_file,
                pythonpath=with_paths,
                shutdown=checks_shutdown(script, args.cmd),
            )
        else:
            venv = tool_venv(args.venv, code, t.scratch) if args.venv else None
            runner = runner_script(
                t,
                stage.dir,
                target_script,
                names,
                pythonpath,
                cwd,
                command=args.cmd,
                venv=venv,
                root=args.root,
                refs=refs_file,
                # a watched run's own timeout fires first; the runner's is the backstop should the session die
                limit=args.timeout + (0 if args.detach or not args.timeout else LIMIT_GRACE_S),
                # no session watches a detached run's output, so its runner does, when a --stall was given
                stall=(args.stall or 0) if args.detach else 0,
                shutdown=checks_shutdown(script, args.cmd),
            )
        stage.write(runner, "run.sh", mode=0o700)
        staging.stop()
        if args.detach:
            # submitted: neither the wait for its start nor its watch keeps the next launch waiting
            stage.start_detached(fill_checkpoints(run_args, paths), slot.release if slot is not None else None)
            detached = True
            held = taken.id if taken is not None else args.lease or ""
            note = launch_note(args.note, local_file, run_args)
            for lease_id in (held, *(x.id for x in extra)):  # every card's lease names the run's stage
                _record_stage(lease_id, stage.dir, note)
            # from here the stage says whether the run lives: this process may watch on after the run is stopped
            _set_joined(joins, add=False)
            _clear_runner([held, *(x.id for x in extra)])
            _print_detached(stage, held, args.holder)
            rc = 0
            if not args.cmd and os.path.basename(script) == "train.py" and not getattr(args, "no_watch", False):
                rc = follow.after_launch(stage, args, run_args, pools)
            elif wants_async_recorder(args, script, run_args):
                print(f"[res] NO RECORDER yet: --no-watch arms none; `pls run --watch --holder {args.holder}` arms"
                      " it once the run trains", file=sys.stderr)  # fmt: skip
        elif args.poll and t.kind == "slurm":  # started detached, then followed with no session held between polls
            stage.start_detached(fill_checkpoints(run_args, paths), slot.release)
            polled = True
            print(f"[res] running {os.path.basename(script)} on {t.where} (stage {stage.dir}), its log read every"
                  f" {POLL_S:.0f} s", file=sys.stderr)  # fmt: skip
            held = taken.id if taken is not None else args.lease or ""
            stall = DEFAULT_STALL_S if args.stall is None else args.stall
            rc = poll_run(stage, args.timeout, stall, (held, args.holder))
        else:
            print(f"[res] running {os.path.basename(script)} on {t.where} (stage {stage.dir})", file=sys.stderr)
            held = taken.id if taken is not None else args.lease or ""
            stall = DEFAULT_STALL_S if args.stall is None else args.stall
            rc = run(stage, fill_checkpoints(run_args, paths), args.timeout, stall, (held, args.holder))
    except KeyboardInterrupt as exc:
        rc = 130
        print(f"[res] interrupted ({exc or 'SIGINT'})", file=sys.stderr)
    except SystemExit as exc:  # a refusal before the run started: its reason is the exit, never a log to read
        rc = exc.code if exc.code is not None else 0
    finally:
        if slot is not None:
            slot.release()
        if staging is not None:
            staging.stop()
        for sig, old in handlers.items():
            signal.signal(sig, old)
        _set_joined(joins, add=False)
        if detached:  # the run owns its stage and lease now
            sys.exit(rc)
        gone = True
        if stage is not None and (stage.proc is not None or polled) and not stage.dead:
            gone = stage.kill()
            print(f"[res] stopped the run ({'gone' if gone else 'STILL RUNNING, check the card'})", file=sys.stderr)
        if stage is not None:
            stage.remove(keep_log=rc != 0)
            if isinstance(rc, str):
                print("[res] the run never started, so it has no log; the reason:", file=sys.stderr)
            elif rc != 0:
                where = stage.t.ssh if stage.t.kind == "slurm" else stage.t.host
                print(f"[res] FAILED with status {rc}; log at {where}:{stage.dir}/log", file=sys.stderr)
        mine = [x.id for x in (taken, *extra) if x is not None and x.id not in reused]
        if mine and gone:
            _release_claimed(mine, stage.dir if stage is not None else "")
        elif mine:
            print(
                f"[res] KEPT lease(s) {', '.join(mine)}: the run may still hold the cards; release them once it is gone",
                file=sys.stderr,
            )
        if reused and gone:  # the reused leases stay held, free for the holder's next run
            _clear_runner(reused)
    sys.exit(rc)


def _duration(text: str) -> float:
    """A duration like ``90s``, ``30m``, ``2h`` in seconds; ``0`` turns the limit off."""
    if text.rstrip("smhd") in ("0", "0.0"):
        return 0.0
    try:
        return ls.parse_duration(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parser() -> argparse.ArgumentParser:
    """The card backend's arguments; `pls run` builds them from its own ``--on``/``--wt`` and passes the rest."""
    ev = argparse.ArgumentParser(
        prog="pls run --on <card>",
        description="run a one-off script on a leased GPU (local, ssh, or a held SLURM sentinel)",
    )
    ev.add_argument(
        "script", help="script on this machine, or <repo>:<path> inside a shipped repo; its arguments follow --"
    )
    ev.add_argument(
        "--detach",
        action="store_true",
        help="start the run detached; the lease stays held. A train run is then followed: the launch waits for its"
        " first iteration, arms its async recorder (--eval/--video async) and watches it to its end, so run it in the"
        " background",
    )
    ev.add_argument(
        "--no-watch", action="store_true", help="--detach: return once a train run is started, with no watch"
    )
    ev.add_argument(
        "--no-resume",
        action="store_true",
        help="--detach on a SLURM card: when the hold's end (walltime, node failure) cuts the run, leave it cut instead"
        " of resuming it on a replacement hold",
    )
    ev.add_argument("--no-recorder", action="store_true", help="--detach: arm no async recorder for an async train run")
    ev.add_argument("--cmd", action="store_true", help=argparse.SUPPRESS)  # script + its args are a command line
    # a SLURM run started detached and followed by polling, so it holds no SSH session (`--jobs --detach` sets it)
    ev.add_argument("--poll", action="store_true", help=argparse.SUPPRESS)
    # the card selectors and --wt come from `pls run --on/--wt` (see `pls run --help`), so they are not listed here
    ev.add_argument("--on", help=argparse.SUPPRESS)  # host:gpu, host:job:gpu, or local:<gpu>
    ev.add_argument("--any", action="store_true", help=argparse.SUPPRESS)
    ev.add_argument("--lease", help=argparse.SUPPRESS)  # a card already leased, left leased afterwards
    ev.add_argument("--pool", action="append", help="only these pools (repeatable; prefix match)")
    ev.add_argument("--min-free-gb", type=float, default=0, help="free memory the card needs (--any, --share)")
    ev.add_argument(
        "--share",
        action="store_true",
        help="run on a card other processes use when it has --min-free-gb free (a small job beside someone's run)",
    )
    ev.add_argument(
        "--share-mine",
        action="store_true",
        help="like --share, but only beside your own processes (another of your own runs), never another user's",
    )
    ev.add_argument(
        "--share-recorders",
        action="store_true",
        help="like --share-mine, but only on cards that hold nothing but recorders (never a training run)",
    )
    ev.add_argument("--holder", required=True, help="your holder name")
    ev.add_argument(
        "--wait",
        nargs="?",
        const=0.0,
        type=_duration,
        help="when the card (or every --any match) is taken, even by your own run, wait for one to free (optionally at"
        " most this long)",
    )
    ev.add_argument("--note", default="", help="lease note")
    ev.add_argument(
        "--tree",
        metavar="NAME",
        help="SLURM card: run in this already-staged code tree (`pls stage --on <cluster> list` lists them) instead of staging"
        " the workspace or --wt; every repo is as staged",
    )
    ev.add_argument(
        "--with",
        dest="with_",
        action="append",
        metavar="NAME=PATH",
        help="ship a git checkout beside the workspace whole, on PYTHONPATH, as <NAME>_ROOT, and run its scripts as"
        " NAME:<path> (repeatable). On a SLURM card the run sees only the container's mounts: data it"
        " reads must sit under the cluster's artifacts dir (the container's /workspace/artifacts)",
    )
    ev.add_argument(
        "--venv",
        default="",
        help="run with a uv venv built on the card's box from <repo>[<extra>], a shipped repo's optional dependencies"
        " (e.g. hcrl_sim2real[mjx]), instead of ilab; built once per requirement set",
    )
    ev.add_argument(
        "--root",
        default="",
        metavar="DIR",
        help="run with the venv of an Isaac Lab install root on the target (<DIR>/venv) instead of ilab, e.g. an Isaac"
        " Lab 3 root made by scripts/isaac3/root/deploy.sh (on a SLURM card in its <DIR>/bookworm.sif image); --wt"
        " picks the code, which ships as usual",
    )
    ev.add_argument(
        "--gpus",
        type=int,
        default=1,
        metavar="N",
        help="lease N free cards of the one SLURM node --on names (host or host:job), expose all of them, and run the"
        " script under torch.distributed.run with N ranks (pass the script's own --distributed)",
    )
    ev.add_argument(
        "--seeds",
        metavar="S1,S2,...",
        help="with --detach: one run per seed, all launched at once, each with --seed <s> (its --run_name unchanged);"
        " --on names one card (or lease:<id>) per seed, or a pool for any free cards. Each launch's output streams"
        " prefixed with its seed",
    )
    ev.add_argument(
        "--cpus",
        type=int,
        default=0,
        metavar="N",
        help="ssh box only: run on N of the box's cores (--on <host>) and no GPU: no card is leased, the run sees no"
        " CUDA device, is pinned to N cores (taskset) at nice 10, with OMP/MKL/OPENBLAS/NUMEXPR threads N; your CPU"
        " runs on a box hold at most its pool's cpu_budget cores (default half the box's)",
    )
    ev.add_argument(
        "--jobs",
        metavar="FILE",
        help="run the script once per job (JSON array or lines of {id, args, checkpoint, env}) across the leases"
        " lease:A,B,...: one worker per card, a job's args after the common ones. With --detach, each SLURM job"
        " starts detached and the batch polls its log, so running jobs hold none of the login's few SSH sessions."
        " FILE is read again before each pick, so editing it reorders, adds or drops jobs not yet started",
    )
    ev.add_argument(
        "--out",
        metavar="DIR",
        help="with --jobs: each job's <id>.log and <id>.status (rerun skips ok). A DIR/DRAIN file stops new picks"
        " while running jobs finish: empty for every card, else the lease ids to free",
    )
    ev.add_argument(
        "--checkpoint",
        action="append",
        help="[NAME=]<W&B run URL | entity/project/run[@iter] | path>, exported as NAME; {NAME} in the script args is its path",
    )
    ev.add_argument("--env", action="append", help="KEY=VALUE for the script (repeatable)")
    ev.add_argument(
        "--allow-dirty",
        action="store_true",
        help="ship a --wt worktree with uncommitted changes (refused by default: a replay restages the recorded commits)",
    )
    ev.add_argument(
        "--keep-cluster-data",
        action="store_true",
        help="SLURM: run although the cluster's shared motion_datasets differs from this workspace's (refused by default)",
    )
    # what a move or resume passes on from the run's record (move.as_it_ran)
    ev.add_argument("--known-differs", action="append", help=argparse.SUPPRESS)
    ev.add_argument("--cluster-assets", action="store_true", help=argparse.SUPPRESS)
    ev.add_argument("--wt", default="", help=argparse.SUPPRESS)  # this machine's resources/<repo>/worktrees/<name>
    ev.add_argument(
        "--timeout", type=_duration, default=0.0, help="kill the run after this long, e.g. 2h (default: none)"
    )
    ev.add_argument(
        "--stall",
        type=_duration,
        default=None,
        help="kill the run after this long with no output (0 = off; default 15m, and off for a --detach run, whose"
        " runner applies it only when given)",
    )
    return ev


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse at the first ``--``: the backend's own arguments, then the script's (verbatim) as ``script_args``."""
    i = argv.index("--") if "--" in argv else len(argv)
    args = parser().parse_args(argv[:i])
    args.script_args = argv[i + 1 :]
    return args


def main(argv: list[str] | None = None) -> None:
    """Entry point of `pls run --on <card>`: claim the card through res, run the script, release."""
    import res

    argv = sys.argv[1:] if argv is None else argv
    head = argv[: argv.index("--")] if "--" in argv else argv
    if any(a == "--seeds" or a.startswith("--seeds=") for a in head):  # one detached run per (card, seed)
        import seeds

        sys.exit(seeds.main(argv))
    if "--move" in head:  # `pls run --move <lease> --to <card> --holder <you>`: a detached train.py run, elsewhere
        import move

        sys.exit(move.main(argv, res.load_pools()))
    if "--watch" in head:  # `pls run --watch [LEASE ...] --holder <you>`: watch running detached runs again
        wp = argparse.ArgumentParser(
            prog="pls run --watch", description="watch detached runs again (after their launching shell ended)"
        )
        wp.add_argument("--watch", nargs="*", default=[], metavar="LEASE", help="leases to watch (default: all yours)")
        wp.add_argument("--holder", required=True, help="your holder name (must match the leases)")
        wp.add_argument(
            "--adopt",
            nargs="+",
            default=[],
            metavar="STAGE",
            help="cut runs no watch resumes any more: put them back in the resume table and watch only them",
        )
        wp.add_argument("--on", default="", help="--adopt: the SLURM cluster the stages are on")
        wp.add_argument("--job", default="", help="--adopt: the hold that cut them (default: from the event log)")
        wp.add_argument(
            "--arm-recorders",
            action="store_true",
            help="only arm a recorder for each run still waiting on the one its launch asked for, then return",
        )
        wa = wp.parse_args(argv)
        pools = res.load_pools()
        if wa.adopt:
            import resume

            sys.exit(follow.rewatch(resume.adopt(wa.on, wa.adopt, wa.holder, pools, wa.job), holder=wa.holder))
        with ls.locked_store() as leases:
            found = follow.detached_stages(list(leases), wa.holder, [x.removeprefix("lease:") for x in wa.watch])
        stages = []
        for lease_id, d in found:
            stage = Stage(make_target(*_lease_card(lease_id, wa.holder, pools)))
            stage.dir = d
            stages.append((lease_id, stage))
        if not wa.watch:  # cut runs whose resume a dead watch left unfinished, their leases gone with the hold
            import resume

            have = {st.dir for _, st in stages}
            stages += [(k, st) for k, st in resume.pending_stages(wa.holder, pools) if st.dir not in have]
        if not stages:
            sys.exit(f"[res] no detached run on {'those leases' if wa.watch else 'any lease'} of {wa.holder}")
        doing = "checking for a missing recorder" if wa.arm_recorders else "watching"
        print(f"[res] {doing} {len(stages)} detached run(s) of {wa.holder}", file=sys.stderr)

        def arm(stage: Stage, run: str) -> None:
            raw = follow._probe(stage, f"cat {shlex.quote(stage.dir)}/pls_argv.json 2>/dev/null")
            argv = json.loads(raw) if raw.strip() else []
            head = argv[: argv.index("--")] if "--" in argv else argv
            given = [b for a, b in itertools.pairwise(head) if a == "--wt"] + [
                x[5:] for x in head if x.startswith("--wt=")
            ]
            wt = given[-1] if given else ""
            follow.arm_for(stage, run, wa.holder, wt, pools)

        if wa.arm_recorders:
            sys.exit(follow.rearm(stages, arm))
        sys.exit(follow.rewatch(stages, arm=arm, holder=wa.holder))
    # `pls run --stop <lease> --holder <you>`: no script, no card to claim; a script's own --stop (after --) is its own
    if "--stop" in head:
        sp = argparse.ArgumentParser(prog="pls run --stop", description="stop a detached run and release its lease")
        sp.add_argument(
            "--stop",
            nargs="?",
            const="",
            required=True,
            metavar="LEASE",
            help="the lease the detached run holds; bare --stop with --stage and --on stops a run no lease records",
        )
        sp.add_argument("--on", default="", help="with a bare --stop: the SLURM cluster or ssh box the stage is on")
        sp.add_argument("--holder", required=True, help="your holder name (must match the lease)")
        sp.add_argument(
            "--stage", default="", help="stop only this run (its stage id, e.g. 75c9b10f); the lease keeps the others"
        )
        sp.add_argument(
            "--keep-lease",
            action="store_true",
            help="keep the card leased once the run is gone, to relaunch on it (`pls run --on lease:<id>`)",
        )
        st = sp.parse_args(argv)
        try:
            pools = res.load_pools()
        except Exception as exc:
            sys.exit(f"[res] cannot read the compute inventory: {type(exc).__name__}: {exc}")
        if not st.stop:
            if not (st.stage and st.on) or st.keep_lease:
                sys.exit("[res] a bare --stop takes --stage <id> and --on <cluster|host> (no --keep-lease)")
            sys.exit(cmd_stop_stage(st.on, st.stage, st.holder, pools))
        sys.exit(cmd_stop(st.stop, st.holder, pools, st.stage, st.keep_lease))
    args = parse_args(argv)
    args.raw_argv = list(argv)  # what `pls run --move` relaunches from
    if args.jobs:
        import batch

        if not args.lease or args.on or args.any or not args.out:
            sys.exit("[res] --jobs runs on held cards: --on lease:A,B,... and --out DIR (no --any)")
        pre = argv[: argv.index("--")] if "--" in argv else argv
        pre = pre[:-1] if pre and pre[-1] == args.script else pre  # the script comes after the shared options
        leases = args.lease.split(",")
        sys.exit(batch.run_batch(pre, leases, args.jobs, args.out, args.script, args.script_args, args.detach))
    try:
        pools = res.load_pools()
    except Exception as exc:  # a broken inventory must say so, not print a traceback
        sys.exit(f"[res] cannot read the compute inventory: {type(exc).__name__}: {exc}")
    cmd_eval(args, pools, res.claim)


if __name__ == "__main__":
    main()
