"""Resolve a named worktree set to per-repo paths.

Each resource repo may keep worktrees under ``resources/<repo>/worktrees/<name>``. A worktree SET is
every repo's ``<name>`` worktree where one exists, with the main checkout as the per-repo fallback --
so one name selects a coherent cross-repo feature line. Prints shell exports:

  WT_PYTHONPATH  colon list of the worktree'd package roots (prepend to PYTHONPATH: it precedes the
                 editable installs of the main checkouts, so only diverging repos are overridden); a repo in
                 ``SRC_LAYOUT`` contributes its package dir inside the repo rather than the repo root
  WT_CORE        the hcrl_isaaclab root whose scripts/ should be used

With no name (or an empty one) both fall back to the main checkouts, so callers can eval it
unconditionally.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

from renamed_projects import RENAMED_PROJECTS

MANAGER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _resources_dir() -> str:
    """This checkout's resources/, or the main checkout's when run from a manager worktree that has none."""
    own = os.path.join(MANAGER_DIR, "resources")
    if os.path.isdir(own):
        return own
    try:  # git is absent in some images
        res = subprocess.run(
            ["git", "-C", MANAGER_DIR, "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return own
    common = res.stdout.strip()
    ok = res.returncode == 0 and os.path.isabs(common) and os.path.isdir(common)
    return os.path.join(os.path.dirname(common), "resources") if ok else own


RESOURCES_DIR = _resources_dir()
# repos that join a set only through a worktree of their own; without one, the installed package is imported (a card
# run still ships hcrl_sim2real's main checkout). hcrl_retargeting leads holosoma: both provide holosoma_retargeting
WT_ONLY_REPOS = ("hcrl_retargeting", "hcrl_vlm", "hcrl_sim2real", "holosoma")
# repo -> its importable package root inside the repo, where that is not the repo root (the kinematic retargeting
# package the workspace installs editable; hcrl_retargeting replaces holosoma); every other repo imports from its root
SRC_LAYOUT = {"holosoma": "src/holosoma_retargeting", "hcrl_retargeting": "holosoma_retargeting"}
# robot deployment repos that hcrl_sim2real's deploy sim reads, shipped but never installed or imported: repo -> the
# variable a run finds it by
DEPLOY_REPOS = {"booster-deploy": "BOOSTER_DEPLOY_ROOT"}
# packages with a compiled extension: a run imports the venv's build, not a worktree's (a CPU-only batch job builds its
# own)
BUILT_PACKAGES = {"hcrl_retargeting": "cafe_mpc"}
# a renamed project's old task repo -> its current one: a set's worktree under the old checkout stands in for the new
LEGACY_REPOS = {f"{old}_tasks": f"{new}_tasks" for old, new in RENAMED_PROJECTS.items()}
_noted: set[str] = set()


def import_root(root: str, repo: str) -> str:
    """The PYTHONPATH entry that imports ``repo`` from its checkout, or staged copy, at ``root``."""
    sub = SRC_LAYOUT.get(repo)
    return f"{root}/{sub}" if sub else root


def repo_root(entry: str, repo: str) -> str:
    """The checkout (or staged copy) whose ``import_root`` is the PYTHONPATH entry ``entry``."""
    sub = SRC_LAYOUT.get(repo)
    return entry.removesuffix(f"/{sub}") if sub else entry


def workspace_repos(resources: str = RESOURCES_DIR) -> list[str]:
    """Name the repos that form a worktree set, in a fixed order: core, RL package, ``*_tasks``, ``*_robots``.

    Args:
        resources: The workspace ``resources/`` directory to glob the per-project repos from.

    Returns:
        Repo directory names (not checked for existence), limited to the ``gitman.yaml`` sources when it exists.
    """
    listed = _gitman_names(os.path.join(os.path.dirname(os.path.abspath(resources)), "gitman.yaml"))
    repos = ["hcrl_isaaclab", "robot_rl"]
    for pattern in ("*_tasks", "*_robots"):
        found = sorted(os.path.basename(p) for p in glob.glob(os.path.join(resources, pattern)))
        for r in found:
            if listed is None or r in listed:
                repos.append(r)
            else:
                print(f"[worktree_env] skipping resources/{r}: not a gitman.yaml source", file=sys.stderr)
    return repos


def _gitman_names(path: str) -> set[str] | None:
    """Repo names in the resolved ``gitman.yaml`` (a retired checkout left in resources/ is unlisted), or None."""
    try:
        with open(path) as f:
            lines = [line.strip().removeprefix("- ") for line in f]
        return {line.split(":", 1)[1].strip() for line in lines if line.startswith("name:")}
    except OSError:
        return None


def set_worktree(resources: str, repo: str, name: str) -> str:
    """The set ``name``'s worktree of ``repo``, looked up under the repo's pre-rename checkouts too.

    Args:
        resources: The workspace ``resources/`` directory.
        repo: The repo's current name.
        name: Worktree-set name, or empty for none.

    Returns:
        The worktree path, or "" when the set has none. An old checkout counts only once ``gitman.yaml`` drops it.
    """
    if not name:
        return ""
    listed = _gitman_names(os.path.join(os.path.dirname(os.path.abspath(resources)), "gitman.yaml"))
    retired = [old for old, new in LEGACY_REPOS.items() if new == repo and listed is not None and old not in listed]
    found = [d for r in (repo, *retired) if os.path.isdir(d := os.path.join(resources, r, "worktrees", name))]
    if not found:
        return ""
    wt = found[0]
    old = os.path.basename(os.path.dirname(os.path.dirname(wt)))
    if len(found) > 1 and found[1] not in _noted:
        _noted.add(found[1])
        print(f"[worktree] {name}: {repo} from {wt}, not the retired {found[1]}", file=sys.stderr)
    if old != repo and wt not in _noted:
        _noted.add(wt)
        note = f"[worktree] {name}: {repo} from {wt} (its checkout's pre-rename name is {old})"
        if not os.path.isdir(os.path.join(wt, repo)) and os.path.isdir(os.path.join(wt, old)):
            note += f"; its package is still {old}, which a current hcrl_isaaclab skips: merge {repo} main into it"
        print(note, file=sys.stderr)
    return wt


def note_unused(resources: str, name: str, used: dict[str, str], builds: bool = False) -> None:
    """Name on stderr, once each, the set's worktrees (or compiled packages in them) that a run does not use.

    Args:
        resources: The workspace ``resources/`` directory.
        name: Worktree-set name, or empty for none.
        used: Repo name -> path of the repos the run takes from the set or a main checkout.
        builds: The run builds ``BUILT_PACKAGES`` from the set itself (a CPU-only batch job).
    """
    if not name:
        return
    for wt in sorted(glob.glob(os.path.join(resources, "*", "worktrees", glob.escape(name)))):
        repo = os.path.relpath(wt, resources).split(os.sep)[0]
        built = "" if builds else BUILT_PACKAGES.get(repo, "")
        if repo not in used and repo not in LEGACY_REPOS:
            note = f"{repo} is not in this run's worktree set: {wt} is NOT used"
        elif built and os.path.isdir(os.path.join(wt, built)):
            note = f"{built} is a compiled package: the installed build is imported, NOT {wt}/{built}"
        else:
            continue
        if note not in _noted:
            _noted.add(note)
            print(f"[worktree] {name}: {note}", file=sys.stderr)


def deploy_env(name: str) -> dict[str, str]:
    """The ``DEPLOY_REPOS`` variables of a run on the set ``name``: an hcrl_sim2real worktree has none beside it.

    Args:
        name: Worktree-set name, or empty for none (the main checkouts find each other).

    Returns:
        Variable -> the set's worktree of the repo, else its main checkout; one the environment sets is left out.
    """
    if not name:
        return {}
    found = {
        var: set_worktree(RESOURCES_DIR, repo, name) or os.path.join(RESOURCES_DIR, repo)
        for repo, var in DEPLOY_REPOS.items()
        if not os.environ.get(var)
    }
    return {var: path for var, path in found.items() if os.path.isdir(path)}


def resolve(name: str) -> tuple[dict[str, str], list[str]]:
    """Map each workspace repo to its resolved root for the named worktree set.

    Args:
        name: Worktree-set name, or empty for main checkouts only.

    Returns:
        ``(paths, overridden)``: repo name -> resolved root, and the repos taken from a worktree; a
        ``WT_ONLY_REPOS`` repo is listed only when the set has a worktree of it.
    """
    paths, overridden = {}, []
    for repo in workspace_repos():
        main = os.path.join(RESOURCES_DIR, repo)
        if not os.path.isdir(main):
            continue
        wt = set_worktree(RESOURCES_DIR, repo, name)
        if wt:
            paths[repo] = wt
            overridden.append(repo)
        else:
            paths[repo] = main
    for repo in WT_ONLY_REPOS:
        wt = os.path.join(RESOURCES_DIR, repo, "worktrees", name)
        if name and os.path.isdir(wt):
            paths[repo] = wt
            overridden.append(repo)
    return paths, overridden


def select(name: str) -> tuple[str, str, list[str]]:
    """``(WT_PYTHONPATH, WT_CORE, overridden repos)`` for a worktree set; a name no repo has is an error."""
    paths, overridden = resolve(name)
    if name and not overridden:
        raise SystemExit(f"[worktree] no repo has worktrees/{name}; nothing to select")
    # read, never imported: motion_datasets through the run's resources view, a deploy repo through deploy_env
    note_unused(RESOURCES_DIR, name, {**paths, "motion_datasets": "", **dict.fromkeys(DEPLOY_REPOS, "")})
    return ":".join(import_root(paths[r], r) for r in overridden), paths["hcrl_isaaclab"], overridden


def main() -> None:
    """Print eval-able exports for the requested worktree set."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "name",
        nargs="?",
        default="",
        help="Worktree-set name (empty = main checkouts).",
    )
    args = ap.parse_args()
    pypath, core, overridden = select(args.name)
    print(f'export WT_PYTHONPATH="{pypath}"')
    print(f'export WT_CORE="{core}"')
    if overridden:
        print(f'echo "[worktree] {args.name}: {", ".join(overridden)} (others from main checkouts)" >&2')


if __name__ == "__main__":
    main()
