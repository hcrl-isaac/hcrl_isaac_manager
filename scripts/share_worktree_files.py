#!/usr/bin/env python3
"""Make a repo's worktrees share one read-only copy of each large data file, instead of holding one each.

A file becomes a hardlink to the repo's Git LFS object, or to a copy kept under its ``.git/`` by blob id. Git's
``post-index-change`` hook runs this after every checkout; the main checkout's own files are never touched.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

RESOURCES = Path(__file__).resolve().parents[1] / "resources"
SUFFIXES = {".pt", ".onnx", ".npz", ".npy", ".stl", ".obj", ".dae"}
"""Data that runs only read. USD and URDF files are left out: a URDF -> USD conversion rewrites them in place."""
MIN_BYTES = 100_000
STORE = "shared-worktree-files"
HOOK = "post-index-change"
MARK = "# worktrees share large files"


def _git(cwd: str | Path, *args: str) -> str:
    """Output of a git command in ``cwd`` (raises on failure)."""
    out = subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return os.fsdecode(out.stdout)


def _git_dirs(checkout: str | Path) -> tuple[Path, Path]:
    """The checkout's own git dir and the one all of the repo's worktrees share."""
    own, common = _git(checkout, "rev-parse", "--git-dir", "--git-common-dir").splitlines()
    return Path(checkout, own).resolve(), Path(checkout, common).resolve()


def _refresh(worktree: str | Path) -> None:
    """Re-read the files' stat data into the index, so ``git status`` need not hash them again."""
    cmd = ["git", "update-index", "-q", "--refresh"]
    subprocess.run(cmd, cwd=worktree, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _lfs_objects(worktree: str | Path, common: Path) -> dict[str, Path]:
    """The stored LFS object of each LFS file of the checked-out commit."""
    if not (common / "lfs" / "objects").is_dir():
        return {}
    try:
        lines = _git(worktree, "lfs", "ls-files", "-l").splitlines()
    except subprocess.CalledProcessError:
        return {}
    rows = (line.split(" ", 2) for line in lines)
    return {name: common / "lfs" / "objects" / oid[:2] / oid[2:4] / oid for oid, _, name in rows}


def share(worktree: str | Path) -> int:
    """Replace a worktree's unmodified large data files with links to the repo's shared copies.

    Args:
        worktree: Top directory of a checkout; a repo's main checkout is left alone.

    Returns:
        The bytes of duplicate copies removed.
    """
    own, common = _git_dirs(worktree)
    if own == common:
        return 0
    store, tmp = common / STORE, own / f"share.{os.getpid()}"
    store.mkdir(exist_ok=True)
    files = []
    for entry in filter(None, _git(worktree, "ls-files", "-s", "-z").split("\0")):
        head, name = entry.split("\t", 1)
        mode, blob, stage = head.split()
        path = Path(worktree, name)
        if stage != "0" or not mode.startswith("100") or path.suffix.lower() not in SUFFIXES or not path.exists():
            continue
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size >= MIN_BYTES:
            files.append((name, path, info, blob, mode == "100755"))
    freed = 0
    if files:
        _refresh(worktree)
        modified = set(_git(worktree, "diff-files", "--name-only", "-z").split("\0"))
        lfs = _lfs_objects(worktree, common)
        for name, path, info, blob, executable in files:
            if name in modified:
                continue
            shared = store / (blob + ("-x" if executable else ""))
            if not executable and name in lfs and lfs[name].is_file():
                shared = lfs[name]
            try:
                if not shared.exists():
                    os.link(path, shared)
                if not os.path.samefile(path, shared):
                    if not filecmp.cmp(path, shared, shallow=False):
                        continue
                    os.link(shared, tmp)
                    os.replace(tmp, path)
                    freed += info.st_size if info.st_nlink == 1 else 0
                # read-only, so a write in place fails rather than changing the file in every worktree
                shared.chmod(0o555 if executable else 0o444)
            except OSError:  # another filesystem, or a copy pruned meanwhile: this file stays a copy of its own
                tmp.unlink(missing_ok=True)
        _refresh(worktree)
    for copy in store.iterdir():
        if copy.stat().st_nlink == 1:  # no worktree uses it any more
            copy.unlink(missing_ok=True)
    return freed


def install(repo: Path) -> bool:
    """Install the hook in a repo; a ``post-index-change`` hook of someone else's is kept, and False returned."""
    hooks = Path(repo, _git(repo, "rev-parse", "--git-path", "hooks").strip())
    hook = hooks / HOOK
    if hook.exists() and MARK not in hook.read_text():
        return False
    script = shlex.quote(str(Path(__file__).resolve()))
    hooks.mkdir(exist_ok=True)
    new = hooks / f"{HOOK}.{os.getpid()}"
    new.write_text(
        f'#!/bin/sh\n{MARK}; $1 is 1 when the command updated the working tree\n[ "$1" = 1 ] && [ -f {script} ] &&'
        f" python3 {script} >/dev/null 2>&1\nexit 0\n"
    )
    new.chmod(0o755)
    new.replace(hook)
    # a new link changes the ctime of every other link, which would make git hash those files again
    _git(repo, "config", "core.trustctime", "false")
    return True


def main() -> None:
    """Share the current worktree's files (the hook), or with ``--install`` set up every repo under resources/."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true", help="install the hook in every repo and share its worktrees now")
    ap.add_argument("repos", nargs="*", type=Path, help="with --install: only these repos (default: resources/*)")
    args = ap.parse_args()
    if not args.install:
        share(_git(".", "rev-parse", "--show-toplevel").strip())
        return
    for repo in args.repos or sorted(p for p in RESOURCES.iterdir() if (p / ".git").is_dir() and not p.is_symlink()):
        if not install(repo):
            print(
                f"[share][WARN] {repo.name}: has its own {HOOK} hook; its worktrees keep full copies", file=sys.stderr
            )
            continue
        freed = 0
        listed = _git(repo, "worktree", "list", "--porcelain").splitlines()
        for path in (line.split(" ", 1)[1] for line in listed if line.startswith("worktree ")):
            if os.path.isdir(path):
                try:
                    freed += share(path)
                except (OSError, subprocess.CalledProcessError) as e:
                    print(f"[share][WARN] {path}: {e}", file=sys.stderr)
        if freed:
            print(f"[share] {repo.name}: its worktrees now share {freed / 1e9:.1f} GB they each held a copy of")


if __name__ == "__main__":
    main()
