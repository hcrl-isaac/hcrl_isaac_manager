#!/usr/bin/env python3
"""Give a new manager worktree the main checkout's local, untracked state: resources/, the ilab venv and the config.

Each is a symlink to the main checkout's copy, made by Git's ``post-checkout`` hook, so ``pls``, ``deploy.sh`` and
the tests work in the worktree. A path the worktree already has is left alone; the main checkout is never touched.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
HOOK = "post-checkout"
MARK = "# manager worktrees link the main checkout's local state"


def _git(cwd: str | Path, *args: str) -> str:
    """Output of a git command in ``cwd`` (raises on failure)."""
    out = subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return os.fsdecode(out.stdout)


def _main_checkout(worktree: str | Path) -> Path | None:
    """The repo's main checkout, or None when ``worktree`` is that checkout."""
    own, common = (
        Path(worktree, p).resolve() for p in _git(worktree, "rev-parse", "--git-dir", "--git-common-dir").split()
    )
    if own == common:
        return None
    first = _git(worktree, "worktree", "list", "--porcelain").splitlines()[0]
    return Path(first.split(" ", 1)[1])


def link(worktree: str | Path) -> list[str]:
    """Link each local path the main checkout has and the worktree lacks.

    Args:
        worktree: Top directory of a manager checkout; the main checkout is left alone.

    Returns:
        The paths linked, relative to the worktree.
    """
    main = _main_checkout(worktree)
    if main is None:
        return []
    made = []
    for rel in LOCAL:
        src, dst = main / rel, Path(worktree, rel)
        if not src.exists() or dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
        made.append(rel)
    return made


def install(repo: Path) -> bool:
    """Install the hook in a repo; a ``post-checkout`` hook of someone else's is kept, and False returned."""
    hooks = Path(repo, _git(repo, "rev-parse", "--git-path", "hooks").strip())
    hook = hooks / HOOK
    if hook.exists() and MARK not in hook.read_text():
        return False
    script = shlex.quote(str(Path(__file__).resolve()))
    hooks.mkdir(exist_ok=True)
    new = hooks / f"{HOOK}.{os.getpid()}"
    new.write_text(
        f"#!/bin/sh\n{MARK}; $3 is 1 on a branch checkout, which `git worktree add` is\n"
        f'[ "$3" = 1 ] && [ -f {script} ] && python3 {script} >/dev/null 2>&1\nexit 0\n'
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
    if not install(ROOT):
        print(f"[worktree][WARN] the manager has its own {HOOK} hook; new worktrees get no links", file=sys.stderr)
        return
    listed = _git(ROOT, "worktree", "list", "--porcelain").splitlines()
    for path in (line.split(" ", 1)[1] for line in listed if line.startswith("worktree ")):
        if os.path.isdir(path):
            try:
                if made := link(path):
                    print(f"[worktree] {path}: linked {', '.join(made)}")
            except (OSError, subprocess.CalledProcessError) as e:
                print(f"[worktree][WARN] {path}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
