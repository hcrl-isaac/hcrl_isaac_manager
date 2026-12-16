#!/usr/bin/env python3
"""Give a new manager worktree the main checkout's local, untracked state: resources/, the ilab venv and the config.

Each is a symlink to the main checkout's copy, made once per worktree by Git's ``post-index-change`` hook (Git LFS
owns ``post-checkout``), so ``pls``, ``deploy.sh`` and the tests work there. A path the worktree already has is left
alone, and the main checkout is never touched.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

LOCAL = (
    "resources",
    "ilab",
    "workspace.yaml",
    "gitman.yaml",
    "CLAUDE.local.md",
    "scripts/.env.wandb",
    "scripts/ray/.env.ray",
    "scripts/cluster/config",
    "scripts/cluster/res/compute.local.toml",
)
"""Gitignored paths a checkout needs to run, relative to its root."""
HOOK = "post-index-change"
MARK = "# manager worktrees link the main checkout's local state"
DONE = "local-links"
"""Marker in a worktree's own git dir: it was linked once, so a link removed on purpose stays removed."""


def _git(cwd: str | Path, *args: str) -> str:
    """Output of a git command in ``cwd`` (raises on failure)."""
    out = subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return os.fsdecode(out.stdout)


def _main_checkout(checkout: str | Path) -> Path:
    """The repo's main checkout, the first that ``git worktree list`` names.

    Args:
        checkout: Any checkout of the repo.

    Returns:
        The main checkout's top directory.
    """
    first = _git(checkout, "worktree", "list", "--porcelain").splitlines()[0]
    return Path(first.split(" ", 1)[1])


def _exclude(common: Path) -> None:
    """Make Git ignore the links in every worktree, whatever the checked-out branch's .gitignore says."""
    exclude = common / "info" / "exclude"
    have = exclude.read_text().splitlines() if exclude.exists() else []
    missing = [f"/{rel}" for rel in LOCAL if f"/{rel}" not in have]
    if missing:
        exclude.parent.mkdir(exist_ok=True)
        text = exclude.read_text() if exclude.exists() else ""
        exclude.write_text(text + ("" if text.endswith("\n") or not text else "\n") + "\n".join(missing) + "\n")


def link(worktree: str | Path) -> list[str]:
    """Link each local path the main checkout has and the worktree lacks, once per worktree.

    Args:
        worktree: Top directory of a manager checkout; the main checkout is left alone.

    Returns:
        The paths linked, relative to the worktree.
    """
    own, common = (
        Path(worktree, p).resolve() for p in _git(worktree, "rev-parse", "--git-dir", "--git-common-dir").splitlines()
    )
    if own == common or (own / DONE).exists():
        return []
    _exclude(common)
    main, made = _main_checkout(worktree), []
    for rel in LOCAL:
        src, dst = main / rel, Path(worktree, rel)
        if not src.exists() or dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
        made.append(rel)
    (own / DONE).write_text("\n".join(made) + "\n")
    return made


def install(repo: Path) -> bool:
    """Install the hook, which runs the main checkout's copy of this script.

    Args:
        repo: Any checkout of the manager.

    Returns:
        False when the repo has a ``post-index-change`` hook of someone else's, which is kept.
    """
    hooks = Path(repo, _git(repo, "rev-parse", "--git-path", "hooks").strip())
    hook = hooks / HOOK
    if hook.exists() and MARK not in hook.read_text():
        return False
    script = shlex.quote(str(_main_checkout(repo) / "scripts" / Path(__file__).name))
    hooks.mkdir(exist_ok=True)
    new = hooks / f"{HOOK}.{os.getpid()}"
    new.write_text(
        f"#!/bin/sh\n{MARK}; $1 is 1 when the command updated the working tree\n"
        f'[ "$1" = 1 ] && [ -f {script} ] && python3 {script} >/dev/null 2>&1\nexit 0\n'
    )
    new.chmod(0o755)
    new.replace(hook)
    return True


def main() -> None:
    """Link the current worktree (the hook), or with ``--install`` set up the hook and link existing worktrees."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true", help="install the hook and link the manager's worktrees now")
    args = ap.parse_args()
    if not args.install:
        link(_git(".", "rev-parse", "--show-toplevel").strip())
        return
    repo = Path(__file__).resolve().parents[1]
    if not install(repo):
        print(f"[worktree][WARN] the manager has its own {HOOK} hook; new worktrees get no links", file=sys.stderr)
        return
    listed = _git(repo, "worktree", "list", "--porcelain").splitlines()
    for path in (line.split(" ", 1)[1] for line in listed if line.startswith("worktree ")):
        if os.path.isdir(path):
            try:
                if made := link(path):
                    print(f"[worktree] {path}: linked {', '.join(made)}")
            except (OSError, ValueError, subprocess.CalledProcessError) as e:
                print(f"[worktree][WARN] {path}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
