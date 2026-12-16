#!/usr/bin/env python3
"""Scaffold a new ``<name>_tasks`` extension repo for the hcrl Isaac Lab workspace.

Produces a self-contained task package (mirroring Isaac Lab's external-extension template). Its
``register_task`` calls auto-derive the source from the package name, so ``foo_tasks`` namespaces
under ``foo/`` against the shared ``hcrl_isaaclab`` core with no extra wiring.

    python scripts/new_tasks.py foo            # -> resources/foo_tasks/

Add ``foo`` to ``workspace.yaml``'s ``projects:`` and run ``resolve_workspace.py --update`` to install.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

MANAGER_DIR = Path(__file__).resolve().parent.parent


# a task repo's tests/conftest.py, as the workspace's task repos carry it (Kit at import, the --device card)
CONFTEST = r'''"""Pytest fixtures for the smoke tests.

With the full Isaac Sim runtime installed, Kit is launched at conftest import, before the task packages import
(``isaaclab.app.AppLauncher`` itself is importable pre-launch). Kit-less Isaac Lab 3.0 imports without an app,
so ``sim_app`` is then ``None``; with no Isaac Lab at all (e.g. a hosted CI runner) the suite is skipped.
"""

import importlib.machinery
import importlib.util
import sys

import pytest

_ISAAC_AVAILABLE = importlib.util.find_spec("isaaclab") is not None
# Isaac Sim installs ``isaacsim`` as a regular package; the importer extra alone leaves a namespace (no origin).
_ISAACSIM = importlib.machinery.PathFinder().find_spec("isaacsim")
_KIT_AVAILABLE = _ISAAC_AVAILABLE and _ISAACSIM is not None and _ISAACSIM.origin is not None


def _device_flag(argv: list[str]) -> str:
    """The ``--device`` flag's value: read here, since Kit launches at import, before pytest parses it."""
    for i, arg in enumerate(argv):
        if arg.startswith("--device="):
            return arg.split("=", 1)[1]
        if arg == "--device" and i + 1 < len(argv):
            return argv[i + 1]
    return "cuda:0"


DEVICE = _device_flag(sys.argv)
_APP = None
if _KIT_AVAILABLE:
    from isaaclab.app import AppLauncher

    # Kit parses sys.argv and segfaults on pytest's flags (e.g. `-m "not gpu"`); hide them for the launch.
    _argv, sys.argv = sys.argv, sys.argv[:1]
    _APP = AppLauncher(headless=True, multi_gpu=False, device=DEVICE).app
    sys.argv = _argv


def pytest_addoption(parser):
    parser.addoption("--device", default="cuda:0", help="torch device the GPU tests launch Kit on (e.g. cuda:3)")


def pytest_terminal_summary(terminalreporter):
    # names the physical card, so a GPU result shows which card it ran on
    torch = sys.modules.get("torch")
    if DEVICE.startswith("cuda") and torch is not None and torch.cuda.is_initialized():
        props = torch.cuda.get_device_properties(torch.device(DEVICE))
        kit = "Kit" if _APP is not None else "kitless"
        terminalreporter.write_line(f"[conftest] tests ran on {DEVICE}: {props.name} GPU-{props.uuid} ({kit})")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: heavier check that instantiates env cfgs (needs a GPU)")


@pytest.fixture(scope="session")
def device():
    """The torch device Kit launched on (``--device``)."""
    return DEVICE


@pytest.fixture(scope="session")
def sim_app():
    if not _ISAAC_AVAILABLE:
        pytest.skip("Isaac Lab not installed")
    return _APP
'''


def _files(name: str, org: str) -> dict[str, str]:
    """Return the {relative_path: content} scaffold for a ``<name>_tasks`` repo."""
    pkg = f"{name}_tasks"
    Pkg = "".join(p.capitalize() for p in name.split("_"))
    return {
        "pyproject.toml": (
            "[build-system]\n"
            'requires = ["setuptools>=61"]\n'
            'build-backend = "setuptools.build_meta"\n\n'
            "[project]\n"
            f'name = "{pkg}"\n'
            'version = "0.1.0"\n'
            f'description = "{name} task extension for hcrl Isaac Lab"\n'
            'requires-python = ">=3.11"\n'
            'dependencies = ["hcrl_isaaclab"]\n\n'
            "[tool.setuptools.packages.find]\n"
            f'include = ["{pkg}*"]\n'
        ),
        "dependencies.yaml": (
            "# Direct deps of this repo; the manager resolver hoists + dedups these workspace-wide.\n"
            "deps:\n"
            "  - name: hcrl_isaaclab\n"
            "    ref: main\n"
            f"  # - name: {name}_robots   # uncomment if this project has its own robot assets\n"
            "  #   ref: main\n"
            "  # uncomment if tasks load motion data; optional: setup skips it for a user who can't read it\n"
            "  # - name: motion_datasets\n"
            "  #   git: https://huggingface.co/datasets/hcrl-isaac/motion_datasets\n"
            "  #   ref: main\n"
            "  #   optional: true\n"
        ),
        f"{pkg}/__init__.py": (
            f'"""The {pkg} extension: {name}-project tasks, namespaced under ``{name}/``."""\n\n'
            "from isaaclab_tasks.utils import import_packages\n\n"
            "# import every sub-package so its register_task() calls run (skip helpers/mdp)\n"
            '_BLACKLIST_PKGS = ["utils", ".mdp"]\n'
            "import_packages(__name__, _BLACKLIST_PKGS)\n"
        ),
        f"{pkg}/example/__init__.py": (
            "from hcrl_isaaclab.tasks_registry import register_task\n\n"
            "# Registers as '" + name + "/Example-v0' (source auto-derived from the package name).\n"
            "register_task(\n"
            '    id="Example-v0",\n'
            '    entry_point="hcrl_isaaclab.envs:ManagerBasedRLEnv",\n'
            "    disable_env_checker=True,\n"
            "    kwargs={\n"
            f'        "env_cfg_entry_point": f"{{__name__}}.example_cfg:{Pkg}ExampleTaskCfg",\n'
            f'        "rsl_rl_cfg_entry_point": f"{{__name__}}.example_cfg:{Pkg}ExamplePPORunnerCfg",\n'
            "    },\n"
            ")\n"
        ),
        f"{pkg}/example/example_cfg.py": (
            '"""Example task: T1 velocity tracking, subclassed so a freshly generated repo registers, builds and trains.\n\n'
            "Replace it with this project's tasks; override per-task terms in the subclasses.\n"
            '"""\n\n'
            "from isaaclab.utils import configclass\n\n"
            "from hcrl_isaaclab.tasks.locomotion.t1.ppo_cfg import T1VelocityPPORunnerCfg\n"
            "from hcrl_isaaclab.tasks.locomotion.t1.task_cfg import T1VelocityTaskCfg\n\n\n"
            "@configclass\n"
            f"class {Pkg}ExampleTaskCfg(T1VelocityTaskCfg):\n"
            '    """The example task\'s env cfg."""\n\n\n'
            "@configclass\n"
            f"class {Pkg}ExamplePPORunnerCfg(T1VelocityPPORunnerCfg):\n"
            '    """The example task\'s PPO runner cfg."""\n\n'
            f'    experiment_name = "{name}_example"\n'
        ),
        "README.md": (
            f"# {pkg}\n\n"
            f"`{name}` task extension for the hcrl Isaac Lab workspace. Tasks register under the "
            f"`{name}/` source namespace (via `hcrl_isaaclab.tasks_registry.register_task`) and run "
            "against the shared `hcrl_isaaclab` core, coexisting with the other project task packages.\n\n"
            "## Domains\n\n"
            "- `example/` -- replace with this project's task domains.\n\n"
            "## Install\n\n"
            f"Normally installed as part of the workspace via the manager: add `{name}` to "
            "`workspace.defaults.yaml`'s `available_projects` (or, for a repo outside the manager's org, to your "
            f"`workspace.yaml` as `projects: [{{name: {name}, git: <clone URL>}}]`), then run `pls setup`. "
            "Standalone, with core already in the env: `pip install -e .`.\n\n"
            "## Run\n\n"
            "```bash\n"
            f"python scripts/train.py --task <Task-id> --source {name}   # --source only needed on a shared id\n"
            "```\n\n"
            "## Dependencies\n\n"
            f"Core `hcrl_isaaclab` (and `{name}_robots` if this project has its own robots) -- see "
            "`dependencies.yaml`.\n"
        ),
        ".github/PULL_REQUEST_TEMPLATE.md": (
            "## Summary\n\n"
            "<!-- What changed and why. -->\n\n"
            "## Related PRs\n\n"
            "<!-- Cross-repo refs to related PRs, one per line (e.g. `hcrl-isaac/hcrl_isaaclab#8`). Delete this section "
            "if none. -->\n\n"
            "## Checklist\n\n"
            f"- [ ] Changes fit within this repo's scope -- {name} tasks under the `{name}/` namespace. "
            "Shared infra/robots belong upstream (`hcrl_isaaclab` / `hcrl_robots`).\n"
            f"- [ ] CPU tests pass: `pls test {pkg}` (registration, cfg build, config legibility; CI runs it).\n"
            "- [ ] Ran the GPU test suite locally (`pytest -m gpu`).\n"
            "- [ ] Added tests for any new functionality not already covered by the registration/build "
            "smoke (usually unnecessary -- the smoke tests cover every registered task automatically).\n"
        ),
        "pytest.ini": "[pytest]\ntestpaths = tests\nmarkers =\n    gpu: heavier check that instantiates env cfgs (needs a GPU)\n",
        "tests/conftest.py": CONFTEST,
        ".pre-commit-config.yaml": (
            "repos:\n"
            "  - repo: https://github.com/astral-sh/ruff-pre-commit\n"
            "    rev: v0.14.0\n"
            "    hooks:\n"
            "      - id: ruff-check\n"
            "      - id: ruff-format\n"
            "  - repo: https://github.com/codespell-project/codespell\n"
            "    rev: v2.2.6\n"
            "    hooks:\n"
            "      - id: codespell\n"
            "        additional_dependencies:\n"
            "        - tomli\n"
            "  - repo: https://github.com/pre-commit/pygrep-hooks\n"
            "    rev: v1.10.0\n"
            "    hooks:\n"
            "      - id: rst-backticks\n"
            "      - id: rst-directive-colons\n"
            "      - id: rst-inline-touching-normal\n"
        ),
        "ruff.toml": (
            'line-length = 120\ntarget-version = "py311"\npreview = true\n\n'
            "[lint]\n"
            'select = ["E", "W", "F", "UP", "N", "B", "SIM", "TID", "ANN", "I", "PERF", "RUF"]\n'
            'ignore = ["B006", "B007", "B008", "B028", "ANN401", "N801", "N802", "N803", "N806", "N813", "E402", '
            '"E501", "E741", "RUF012"]\n'
            'per-file-ignores = {"*/__init__.py" = ["F401", "F403"], "tests/*" = ["ANN"]}\n\n'
            "[lint.isort]\n"
            'section-order = ["future", "standard-library", "third-party", "omniverse-extensions", "isaaclab", '
            '"first-party", "local-folder"]\n'
            'extra-standard-library = ["numpy", "torch", "tensordict", "warp", "typing_extensions", "git"]\n'
            f'known-first-party = ["hcrl_isaaclab", "{pkg}"]\n\n'
            "[lint.isort.sections]\n"
            '"omniverse-extensions" = ["isaacsim", "omni", "pxr", "carb", "usdrt"]\n'
            '"isaaclab" = ["isaaclab", "isaaclab_assets", "isaaclab_rl", "isaaclab_tasks"]\n'
        ),
        "CLAUDE.md": (
            f"# CLAUDE.md: {pkg}\n\n"
            f"Tasks for the `{name}` project, registered under the `{name}/` namespace. This repo is one of the sibling\n"
            "repos the manager composes under `resources/`; the workspace-wide guide (install, running, compute,\n"
            "conventions, skills) is the manager's `CLAUDE.md` (`../../CLAUDE.md` from this repo). Read that first.\n\n"
            "## What's here\n\n"
            f"- `{pkg}/<domain>/`: task domains; each registers its ids from its `__init__.py`.\n\n"
            "## Rules specific to this repo\n\n"
            "- (none yet)\n\n"
            "## Checks\n\n"
            "```bash\n"
            f"pls test {pkg}            # CPU smoke: every id registers and its cfgs build (CI runs it too)\n"
            'VIRTUAL_ENV="" uvx pre-commit run --all-files   # push gate, as CI runs it\n'
            "```\n"
        ),
        "tests/test_smoke.py": (
            f'"""Smoke tests for {pkg} (CPU: register, build, config legibility; GPU: create + reset)."""\n\n'
            "import pytest\n\n"
            "from hcrl_isaaclab import testing\n\n"
            f'PACKAGE = "{pkg}"\n'
            f'SOURCE = "{name}"\n\n\n'
            "def test_tasks_register(sim_app):\n"
            "    testing.run_registration_smoke(PACKAGE, SOURCE, min_expected=1)\n\n\n"
            "def test_tasks_build(sim_app):\n"
            "    testing.run_build_smoke(PACKAGE, SOURCE)\n\n\n"
            "def test_configs_are_legible(sim_app):\n"
            "    testing.run_config_legibility_check(PACKAGE, SOURCE)\n\n\n"
            "@pytest.mark.gpu\n"
            "def test_tasks_run(sim_app, device):\n"
            "    testing.run_gpu_smoke(PACKAGE, SOURCE, device=device)\n"
        ),
        ".github/workflows/ci.yml": (
            "name: ci\n\n"
            "on:\n  pull_request:\n  push:\n    branches: [main]\n\n"
            "jobs:\n"
            "  lint:\n"
            "    runs-on: ubuntu-latest\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "      - uses: actions/setup-python@v5\n"
            '        with:\n          python-version: "3.11"\n'
            "      - run: python -m pip install pre-commit\n"
            "      - run: pre-commit run --all-files --show-diff-on-failure\n\n"
            "  cpu-tests:\n"
            "    # CPU tests on a kit-less Isaac Lab 3 venv built as `pls setup` builds it (the manager's reusable workflow)\n"
            "    uses: hcrl-isaac/hcrl_isaac_manager/.github/workflows/workspace-tests.yml@main\n"
            "    with:\n"
            f"      repo: {pkg}\n"
            "      siblings: hcrl_isaaclab robot_rl hcrl_robots\n"
            "      manager_ref: main\n"
            "    secrets:\n"
            "      read_token: ${{ secrets.WORKSPACE_READ_TOKEN }}\n"
        ),
        ".gitignore": "__pycache__/\n*.pyc\n*.egg-info/\nlogs/\noutputs/\n.artifacts/\nwandb/\n\n# Claude working docs (local)\n.claude/\n",
        ".gitattributes": "".join(
            f"*.{ext} filter=lfs diff=lfs merge=lfs -text\n"
            for ext in ("pt", "jit", "onnx", "usd", "usda", "obj", "dae", "stl", "STL", "hdf5", "npz", "mp4", "gif")
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="Project name (without the _tasks suffix), e.g. 'foo' -> foo_tasks.")
    ap.add_argument("--org", default="hcrl-isaac")
    ap.add_argument("--dest", default=None, help="Output dir (default: resources/<name>_tasks).")
    args = ap.parse_args()

    name = args.name.removesuffix("_tasks")
    dest = Path(args.dest) if args.dest else MANAGER_DIR / "resources" / f"{name}_tasks"
    if dest.exists():
        raise SystemExit(f"[new] {dest} already exists; refusing to overwrite.")

    for rel, content in _files(name, args.org).items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    # its own repo from the start, so git inside it never reaches the enclosing manager checkout
    subprocess.run(["git", "init", "-q", "-b", "main", str(dest)], check=True)
    print(f"[new] scaffolded {dest} ({name}/ namespace) as a new git repo on main.")
    print("[new] CI's cpu-tests job reads the private workspace repos: give the repo a WORKSPACE_READ_TOKEN secret.")
    print(
        f"[new] next: commit and push it, and register it. A repo in {args.org}: add '{name}' to\n"
        "      workspace.defaults.yaml available_projects, then pick it in `pls setup`. A repo elsewhere: add it to\n"
        "      your gitignored workspace.yaml as\n"
        f"      `projects: [{{name: {name}, git: <its clone URL>, ref: main}}]`, then `pls setup`. Until it is registered\n"
        "      one of these ways, `pls run --wt <set>` and remote runs skip it (they stage only resolved repos); then\n"
        f"      `pls test {name}_tasks` is its CPU smoke."
    )


if __name__ == "__main__":
    main()
