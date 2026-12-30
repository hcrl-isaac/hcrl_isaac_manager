"""Local install and workspace commands: deps, setup, resolve, vscode, clean, new, docker, tests."""

from __future__ import annotations

import glob
import os
import re
import shutil
import sys
from pathlib import Path

from hcrl_cli.proc import BASH_UTILS, RC_FILE, ROOT, VENV, VENV_PY, handoff, run

CU = "cu130"
ISAACLAB_PYTHON = "3.12"  # Isaac Lab 3's interpreter, so the ilab venv's
WANDB_ENV = Path("scripts/.env.wandb")
RC_LINE = f"VENV_NAME={VENV} source {BASH_UTILS}"
LFS_INSTALLERS = (
    ("brew", "brew install git-lfs"),
    ("apt-get", "sudo apt-get update -qq && sudo apt-get install -y git-lfs"),
    ("dnf", "sudo dnf install -y git-lfs"),
    ("pacman", "sudo pacman -S --noconfirm git-lfs"),
)
DOCKER_INSTALL = (
    "curl -fsSL https://get.docker.com -o get-docker.sh; sudo sh get-docker.sh; sudo groupadd docker; "
    "sudo usermod -aG docker $USER; newgrp docker"
)


def _rc_has_hook() -> bool:
    return RC_FILE.is_file() and f"source {BASH_UTILS}" in RC_FILE.read_text()


def deps() -> None:
    """Manager base env: the `ilab` venv (with `pls`) plus uv, gitman, git-lfs, W&B creds and the `ilab` alias."""
    if not shutil.which("uv"):
        run(["bash", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"], echo=True)
        os.environ["PATH"] = f"{Path.home()}/.local/bin{os.pathsep}{os.environ['PATH']}"  # where the installer puts uv
    if os.access(VENV_PY, os.X_OK):
        # An existing ilab holds the Isaac stack + editable packages: add pls, never remove (`uv sync` is exact).
        owner = (ROOT / VENV).resolve().parent
        if owner != ROOT.resolve():  # a worktree's linked ilab: -e . would repoint the shared venv here
            sys.exit(f"[pls] deps: {VENV} belongs to {owner}; run `pls deps` from that checkout.")
        run(["uv", "pip", "install", "--python", VENV_PY, "-e", "."], echo=True)
    else:
        # --relocatable: console scripts derive the interpreter from their own path (survives a dir rename).
        run(["uv", "venv", "--relocatable", "--python", ISAACLAB_PYTHON, VENV], echo=True)
        run(["uv", "sync"], echo=True)
    # git-lfs must materialize LFS assets as real files -- the Ray mount ships pointers as-is otherwise.
    if not shutil.which("git-lfs"):
        print("[deps] git-lfs not found; attempting install...")
        installer = next((cmd for tool, cmd in LFS_INSTALLERS if shutil.which(tool)), None)
        if installer:
            run(["bash", "-c", installer])
    if shutil.which("git-lfs"):
        run(["git", "lfs", "install"])
    else:
        print(
            "[deps][WARN] git-lfs missing -- LFS assets (e.g. crab/MCP policies) will be pointers and fail on the"
            " cluster; install git-lfs and re-run."
        )
    # Install the gitman tool only; fetching subrepos (+ generating gitman.yaml) is `pls resolve`'s job.
    run(["uv", "tool", "install", "gitman"], echo=True)
    if not WANDB_ENV.exists():
        run([VENV_PY, "scripts/tools/ask.py", "wandb-env", "scripts/tools/.env.wandb.template", str(WANDB_ENV)])
    if not _rc_has_hook():
        print(f"[INFO] Adding {BASH_UTILS.name} to {RC_FILE.name}")
        with RC_FILE.open("a") as rc:
            rc.write(RC_LINE + "\n")
        print(f"[INFO] Successfully added {BASH_UTILS.name} to {RC_FILE.name}\n")
        print("\t\tRun  ilab  to activate the venv and enter the manager dir.\n")


def _isaaclab_mode() -> str:
    """`mode:` from workspace.yaml (first match, comments stripped), as `pls setup` gates the installs on it."""
    for line in Path("workspace.yaml").read_text().splitlines():
        if m := re.match(r"\s*mode:\s*([^\s#]*)", line):
            return m.group(1)
    return ""


def _pip(*args: str) -> bool:
    return run(["uv", "pip", "install", "--python", VENV_PY, *args], echo=True, check=False).returncode == 0


def _isaaclab_overrides() -> list[str]:
    """``--override <file>`` with the Isaac Lab clone's ``[tool.uv] override-dependencies``; none without a clone."""
    import tomllib

    pyproject = ROOT / "resources" / "IsaacLab" / "pyproject.toml"
    if not pyproject.is_file():
        return []
    pins = tomllib.loads(pyproject.read_text()).get("tool", {}).get("uv", {}).get("override-dependencies", [])
    if not pins:
        return []
    out = ROOT / VENV / "isaaclab_overrides.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(pins) + "\n")
    return ["--override", str(out)]


def _section(title: str) -> None:
    run([VENV_PY, "scripts/tools/ui.py", "section", title], check=False)


def setup() -> None:
    """Full local install into the `ilab` venv: manager deps + Isaac Lab 3 + every workspace package."""
    deps()
    # Re-open the project/IsaacLab picker pre-filled (plain `pls setup` reconfigures); no TTY keeps it.
    run([VENV_PY, "scripts/configure_workspace.py", "--interactive"], echo=True)
    resolve([])  # merge selection + defaults -> gitman.yaml + fetch repos under resources/
    if install():
        vscode([])


def install() -> bool:
    """Layer Isaac Lab 3 (the uv-locked source clone, which owns torch) + every workspace package onto the ilab venv;
    returns False when the IsaacLab mode is 'none' and nothing was installed."""
    mode = _isaaclab_mode()
    if mode == "none":
        print("[install] IsaacLab mode 'none': repos fetched under resources/; skipping IsaacLab + package installs.")
        return False
    if mode != "source":
        sys.exit("[install][ERROR] Isaac Lab 3 has no pip release; set isaaclab.mode: source (pls setup).")
    version = f"import sys; sys.exit('%d.%d' % sys.version_info[:2] != '{ISAACLAB_PYTHON}')"
    if run([VENV_PY, "-c", version], check=False).returncode:
        sys.exit(
            f"[install][ERROR] Isaac Lab 3 needs a Python {ISAACLAB_PYTHON} venv; rebuild it: pls clean && pls setup"
        )
    # A failed install does not stop the rest; the failures are listed at the end.
    ok: dict[str, bool] = {}
    _section("Isaac Lab (source, uv-locked)")
    extras = run(
        [VENV_PY, "scripts/resolve_workspace.py", "--isaaclab-extras"], capture=True, check=False
    ).stdout.split()
    # an absolute venv path: a relative UV_PROJECT_ENVIRONMENT would land inside resources/IsaacLab
    sync = ["uv", "sync", "--project", "resources/IsaacLab", "--frozen", "--inexact", *extras]
    ok["IsaacLab"] = run(sync, echo=True, check=False, env={"UV_PROJECT_ENVIRONMENT": str(ROOT / VENV)}).returncode == 0
    _section("Workspace packages")
    retired = run([VENV_PY, "scripts/resolve_workspace.py", "--retire-renamed"], capture=True, check=False)
    retired = set(retired.stdout.split())
    # a package that is not checked out (hcrl_sim2real, hcrl_vlm or hcrl_retargeting without a project needing it) is
    # passed over; hcrl_vlm precedes the task repos that depend on it
    packages = [
        "resources/hcrl_isaaclab",
        "resources/robot_rl",
        "resources/hcrl_sim2real",
        "resources/hcrl_vlm",
        *sorted(glob.glob("resources/*_tasks")),
        *sorted(glob.glob("resources/*_robots")),
        "resources/holosoma/src/holosoma_retargeting",
        # after holosoma: both provide holosoma_retargeting, and hcrl_retargeting replaces it
        "resources/hcrl_retargeting/holosoma_retargeting",
        "resources/hcrl_retargeting/cafe_mpc",  # builds its C++ extension (a compiler and OpenMP)
    ]
    # Isaac Lab's own overrides (numpy, MuJoCo, torch), so no workspace package's pins move the lock's versions
    overrides = _isaaclab_overrides()
    for d in packages:
        if d in retired:
            print(f"[install] skipping pre-rename checkout: {d}")
        elif Path(d, "setup.py").is_file() or Path(d, "pyproject.toml").is_file():
            ok[d] = _pip("--torch-backend", CU, *overrides, "-e", d)
        elif Path(d).is_dir():
            print(f"[install] skipping non-package data repo: {d}")
    _section("Lock overrides")  # last, so no later install lifts a pinned package back to the lock's version
    ok["lock overrides"] = _pip("-r", "scripts/docker/lock_overrides.txt")
    if failed := [name for name, good in ok.items() if not good]:
        print(f"[install][WARN] these installs failed (see above): {', '.join(failed)}", file=sys.stderr)
    return True


def vscode(args: list[str]) -> None:
    """Generate .vscode/settings.json; `no-kit` reuses the cached Kit paths instead of booting Isaac Sim."""
    if args in (["no-kit"], ["--no-kit"]):
        handoff([VENV_PY, "scripts/tools/setup_vscode.py", "--no-kit"])
    spin = [
        VENV_PY,
        "scripts/tools/ui.py",
        "spin",
        "Booting headless Isaac Sim to snapshot VS Code extension paths (~1 min)",
    ]
    if run(
        [*spin, "--", VENV_PY, "scripts/tools/setup_vscode.py"], env={"OMNI_KIT_ACCEPT_EULA": "YES"}, check=False
    ).returncode:
        print("[vscode][WARN] settings generation failed")


def clean() -> None:
    """Remove the ilab venv, generated workspace config (workspace.yaml/gitman.yaml) and the shell alias (asks first)."""
    prompt = "Remove the ilab venv, generated workspace config, and shell alias?"
    if (
        os.access(VENV_PY, os.X_OK)
        and run([VENV_PY, "scripts/tools/ask.py", "confirm", prompt], check=False).returncode
    ):
        print("[clean] aborted.")
        return
    venv_dir = ROOT / VENV
    if venv_dir.is_symlink():  # a worktree's link to the main checkout's venv
        venv_dir.unlink()
    elif venv_dir.is_dir():
        print(f"[INFO] Removing virtual environment at {venv_dir}.")
        shutil.rmtree(venv_dir)
    for f in ("workspace.yaml", "gitman.yaml", "gitman.yml"):
        if Path(f).is_file():
            print(f"[INFO] Removing generated {f}.")
            Path(f).unlink()
    if _rc_has_hook():
        print(f"[INFO] Removing {BASH_UTILS.name} from {RC_FILE.name}")
        lines = RC_FILE.read_text().splitlines(keepends=True)
        RC_FILE.write_text("".join(line for line in lines if f"source {BASH_UTILS}" not in line))
    print("[INFO] Successfully cleaned up environment.")


def map_(args: list[str]) -> None:
    """Print a YAML map of the workspace: selected projects, each repo's role, ref, dependents and checkout state."""
    manifest = ["--manifest", "workspace.yaml"] if Path("workspace.yaml").is_file() else []
    handoff([VENV_PY, "scripts/resolve_workspace.py", *manifest, "--map", *args])


def resolve(args: list[str]) -> None:
    """Merge selection + committed defaults -> gitman.yaml, fetch every repo under resources/, then pull LFS files."""
    run([VENV_PY, "scripts/configure_workspace.py"], echo=True)  # ensure a workspace.yaml exists (no prompt)
    run([VENV_PY, "scripts/resolve_workspace.py", "--manifest", "workspace.yaml", "--update", *args], echo=True)
    run([VENV_PY, "scripts/share_worktree_files.py", "--install"], check=False)  # worktrees share large files
    run([VENV_PY, "scripts/link_worktree_local.py", "--install"], check=False)  # manager worktrees can run pls
    # materialize LFS in every fetched repo (repos cloned before git-lfs was active hold pointers)
    if not shutil.which("git-lfs"):
        print("[resolve][WARN] git-lfs missing -- LFS files stay as pointers; run 'pls deps' to install it.")
        return
    for d in sorted(glob.glob("resources/*/")):
        if Path(d, ".git").is_dir():
            print(f"[resolve] git lfs pull {d}")
            run(["git", "-C", d, "lfs", "pull"], check=False)


def new(name: str) -> None:
    """Scaffold a new <name>_tasks extension repo under resources/ (registers under the <name>/ namespace)."""
    handoff([VENV_PY, "scripts/new_tasks.py", name], echo=True)


def docker_deps() -> None:
    """Regenerate the image's workspace-dependency list from each repo's pyproject/setup.py."""
    handoff([VENV_PY, "scripts/docker/collect_workspace_deps.py"], echo=True)


def docker(args: list[str]) -> None:
    """Build the shared Isaac image (scripts/docker/); refuses a stale committed dependency list."""
    if run([VENV_PY, "scripts/docker/collect_workspace_deps.py", "--check"], check=False).returncode:
        sys.exit("[docker] run 'pls docker-deps' and commit the result")
    if not shutil.which("docker"):
        run(["bash", "-c", DOCKER_INSTALL], echo=True)
    handoff(["scripts/docker/docker_interface.sh", *args], echo=True)


def test_scripts() -> None:
    """The manager's own script tests (scripts/<area>/tests; stubs only, no cluster or GPU). CI runs these."""
    handoff(["bash", "scripts/run_tests.sh"])


TEST_THREADS = "4"
"""Threads per numeric library in a test run, so a suite stays near 4 cores on a box shared with live sims."""
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def capped_threads() -> dict[str, str]:
    """``THREAD_VARS`` at ``TEST_THREADS`` unless the caller set them."""
    return {k: os.environ.get(k, TEST_THREADS) for k in THREAD_VARS}


TEST_USAGE = """usage: pls test [<repo>] [--wt <set>] [pytest args]

A workspace repo's CPU smoke tests (pytest -m "not gpu"; default repo hcrl_isaaclab).
  --wt <set>  test a worktree set, as `pls run --wt` runs one: the repo's worktree of that name when it has one,
              with every worktree'd package of the set importable ahead of the main checkouts"""


def _missing_deps(repo_dir: Path) -> list[str]:
    """Required repos the repo's dependencies.yaml names that are not checked out under resources/."""
    deps_file = repo_dir / "dependencies.yaml"
    if not deps_file.is_file():
        return []
    entries = re.split(r"^\s*-\s*(?=name:)", deps_file.read_text(), flags=re.MULTILINE)[1:]
    names = [re.match(r"name:\s*([\w.-]+)", e).group(1) for e in entries if not re.search(r"optional:\s*true", e)]
    return [n for n in names if not (ROOT / "resources" / n).is_dir()]


def test(repo: str, args: list[str]) -> None:
    """A workspace repo's CPU smoke tests (skips `-m gpu`), on the main checkouts or a worktree set (``--wt``)."""
    if repo in ("-h", "--help"):
        print(TEST_USAGE)
        return
    if repo.startswith("-"):  # options with no repo: the default repo's
        repo, args = "hcrl_isaaclab", [repo, *args]
    wt, rest, it = "", [], iter(args)
    for arg in it:
        if arg == "--wt" or arg.startswith("--wt="):
            wt = arg.partition("=")[2] or next(it, "")
            if not wt:
                sys.exit("[pls] test: --wt needs a worktree-set name")
        else:
            rest.append(arg)
    where, pythonpath, deploy = ROOT / "resources" / repo, "", {}
    if wt:
        sys.path.insert(0, str(ROOT / "scripts"))
        from worktree_env import LEGACY_REPOS, deploy_env, resolve, select

        pythonpath, _, overridden = select(wt)
        deploy = deploy_env(wt)
        paths = resolve(wt)[0]
        if repo not in paths and (new := LEGACY_REPOS.get(repo)) in paths:
            print(f"[pls] test: {repo} is now {new}", file=sys.stderr)
            repo = new
        where = Path(paths.get(repo, where))
        print(f"[worktree] {wt}: {', '.join(overridden)} (others from main checkouts)", file=sys.stderr)
    if not where.is_dir():
        sys.exit(f"[pls] test: no repo {repo} under resources/ (see `pls test --help`)")
    if missing := _missing_deps(where):
        print(
            f"[pls] test: {repo} depends on {', '.join(missing)}, not under resources/; tests that need it fail",
            file=sys.stderr,
        )
    os.chdir(where)
    # pls_exit_status keeps pytest's exit status when the repo's conftest has launched Kit (which exits 0)
    plugins = str(Path(__file__).resolve().parent / "pytest_plugins")
    pythonpath = os.pathsep.join(p for p in (plugins, pythonpath) if p)
    cmd = [str(ROOT / VENV_PY), "-m", "pytest", "-p", "pls_exit_status", "-m", "not gpu", *rest]
    os.nice(10)  # the suite yields to sims sharing the box; the exec'd pytest keeps this priority
    env = {"OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONPATH": pythonpath, **deploy, **capped_threads()}
    handoff(cmd, echo=True, env=env)
