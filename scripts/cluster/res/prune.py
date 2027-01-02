"""Free the disk that finished `pls run` runs hold under an ssh box's ``<scratch>/res-eval``.

evaluate.py sends this file's text to the box, whose python3 runs it detached: standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shutil
import socket
import stat
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

KEEP_DAYS = 7  # a run is finished once nothing in its dirs changed for this long; a snapshot is unused as long
EVERY_S = 86400.0  # launches start a prune at most this often
STAGE_ID = re.compile(r"[0-9a-f]{8}")
STAGE_REF = re.compile(r"res-eval/(?:work/)?([0-9a-f]{8})(?![\w-])")
CODE_REF = re.compile(r"res-eval/code/([\w.-]+)")
DOWNLOAD = re.compile(r"model_\d+\.pt")
TEXT = (".sh", ".json", ".yaml", ".yml", ".txt", ".toml", ".pth", ".py", ".cfg", "")
TEXT_MAX = 5 << 20
KEEP_HOSTS = ".pls-no-prune"  # in the account's home on the box, so it binds launches from every checkout
DOOMED = ".pruning."  # a leading dot keeps a half-deleted snapshot out of a launch's `<repo>-*` search


def log(text: str) -> None:
    """Print a line; a full disk, which holds the log too, must not stop the prune that frees it."""
    with contextlib.suppress(OSError):
        print(f"{time.strftime('%FT%T%z')} {text}", flush=True)


def host_kept() -> str:
    """Why nothing on this host may be pruned, or "" when it may: ``~/.pls-no-prune`` lists hosts, one per line."""
    home, host = Path.home(), socket.gethostname().split(".")[0].lower()
    try:
        lines = (home / KEEP_HOSTS).read_text().splitlines()
    except FileNotFoundError as exc:
        if (home / KEEP_HOSTS).is_symlink():
            return f"{home / KEEP_HOSTS} is a broken link: {exc}"
        return "" if home.is_dir() else f"no home dir {home} to look for {KEEP_HOSTS} in"
    except (OSError, UnicodeDecodeError) as exc:
        return f"could not read {home / KEEP_HOSTS}: {exc}"
    names = {line.split("#")[0].strip().split(".")[0].lower() for line in lines}
    return f"{home / KEEP_HOSTS} lists {host}" if host in names else ""


def in_use() -> tuple[set[str], set[str]]:
    """The stage ids and snapshot names that any process readable here has in its arguments, environment or files."""
    ids, code = set(), set()
    for proc in Path("/proc").glob("[0-9]*"):
        text = []
        for name in ("cmdline", "environ", "maps"):
            try:
                text.append((proc / name).read_bytes().decode(errors="replace"))
            except OSError:  # gone, or another user's
                continue
        try:
            links = [proc / "cwd", proc / "exe", *(proc / "fd").iterdir()]
        except OSError:
            links = [proc / "cwd", proc / "exe"]
        for link in links:
            try:
                text.append(os.readlink(link))
            except OSError:
                continue
        found = "\n".join(text)
        ids.update(STAGE_REF.findall(found))
        code.update(CODE_REF.findall(found))
    return ids, code


def entries(top: Path, onerror: Callable[[OSError], None] | None = None) -> Iterator[Path]:
    """``top`` and everything under it, following no symlink; ``onerror`` gets the error of a dir it cannot list."""
    yield top
    for root, dirs, files in os.walk(top, onerror=onerror):
        yield from (Path(root) / name for name in dirs + files)


def newest(top: Path) -> float:
    """The latest modification time in ``top``; infinite when part of it cannot be read."""
    errors: list[OSError] = []
    latest = 0.0
    for path in entries(top, errors.append):
        try:
            latest = max(latest, path.lstat().st_mtime)
        except OSError as exc:
            errors.append(exc)
    return latest if all(isinstance(exc, FileNotFoundError) for exc in errors) else float("inf")


def code_refs(top: Path) -> tuple[set[str], list[OSError]]:
    """Snapshot names that the symlinks and small text files in ``top`` mention, and the errors of unreadable ones."""
    names: set[str] = set()
    errors: list[OSError] = []
    for path in entries(top, errors.append):
        try:
            st = path.lstat()
            if stat.S_ISLNK(st.st_mode):
                names.update(CODE_REF.findall(os.readlink(path)))
            elif stat.S_ISREG(st.st_mode) and st.st_size < TEXT_MAX and path.suffix in TEXT:
                names.update(CODE_REF.findall(path.read_text(errors="replace")))
        except OSError as exc:
            errors.append(exc)
    return names, [exc for exc in errors if not isinstance(exc, FileNotFoundError)]


def remove(top: Path) -> None:
    """Delete a dir tree, read-only dirs included; file modes stay, since other snapshots share the inodes."""
    for root, _, _ in os.walk(top):
        os.chmod(root, stat.S_IMODE(os.lstat(root).st_mode) | 0o700)
    shutil.rmtree(top)


def subdirs(top: Path) -> dict[str, Path]:
    """The real dirs in ``top`` by name; empty when it does not exist."""
    return {p.name: p for p in sorted(top.iterdir()) if p.is_dir() and not p.is_symlink()} if top.is_dir() else {}


def downloads(work: Path) -> list[Path]:
    """Checkpoints a finished run downloaded from W&B: ``model_<it>.pt`` in a ``models`` dir under its ``logs``.

    The run's own checkpoints are in its log dir, never under ``models``.
    """
    return [
        path
        for path in entries(work / "logs")
        if DOWNLOAD.fullmatch(path.name)
        and "models" in path.relative_to(work).parts[1:-1]
        and path.is_file()
        and not path.is_symlink()
    ]


class Prune:
    """One pass over a ``res-eval`` dir.

    Args:
        root: The ``res-eval`` dir.
        leased: Stage ids that leases name, never touched.
        dry_run: Report what would go and delete nothing.
    """

    def __init__(self, root: Path, leased: set[str], dry_run: bool = False) -> None:
        self.root = root
        self.leased = leased
        self.dry_run = dry_run
        self.before = time.time() - KEEP_DAYS * 86400
        self.failed = 0
        self.unread = 0

    def drop(self, path: Path) -> None:
        """Delete one file or dir, going on after an error."""
        log(f"{'would remove' if self.dry_run else 'removing'} {path}")
        if self.dry_run:
            return
        try:
            remove(path) if path.is_dir() else path.unlink()
        except OSError as exc:
            self.failed += 1
            log(f"could not remove {path}: {exc}")

    def refs(self, top: Path) -> set[str]:
        """The snapshots a kept dir mentions; what it cannot read is logged and counted."""
        names, errors = code_refs(top)
        self.unread += len(errors)
        for exc in errors:
            log(f"could not read {exc.filename}: {exc.strerror}")
        return names

    def finished(self, name: str, dirs: list[Path]) -> bool:
        """True when no lease or process names the stage and nothing in its dirs is recent."""
        return name not in self.leased and max(map(newest, dirs)) < self.before and name not in in_use()[0]

    def runs(self) -> set[str]:
        """Remove finished runs' stages and downloaded checkpoints; returns the snapshots the other runs use."""
        stages, works = subdirs(self.root), subdirs(self.root / "work")
        used = set()
        for name in sorted(set(stages) | set(works)):
            dirs = [d[name] for d in (stages, works) if name in d]
            if name in ("code", "cache", "work"):
                continue
            if not STAGE_ID.fullmatch(name) or not self.finished(name, dirs):
                used.update(*map(self.refs, dirs))
                continue
            for path in downloads(works[name]) if name in works else ():
                self.drop(path)
            if name in stages:
                self.drop(stages[name])
        return used

    def code(self, used: set[str]) -> None:
        """Remove the snapshots nothing uses, and what interrupted uploads and prunes left.

        An unreadable file may name any snapshot, so one keeps them all.
        """
        if self.unread:
            log(f"kept every code snapshot: {self.unread} unreadable file(s) or dir(s), listed above, may name one")
            return
        for name, path in subdirs(self.root / "code").items():
            try:
                self.snapshot(name, path, used)
            except OSError as exc:
                self.failed += 1
                log(f"could not check {path}: {exc}")

    def snapshot(self, name: str, path: Path, used: set[str]) -> None:
        """Remove one snapshot if nothing uses it."""
        if name.startswith(DOOMED):
            self.drop(path)
            return
        mark = path / ".complete"  # a launch that reuses the snapshot touches it
        seen = (mark if mark.is_file() else path).stat().st_mtime
        if name in used or seen >= self.before or name in in_use()[1]:
            return
        if self.dry_run or not mark.is_file():
            self.drop(path)
            return
        doomed = path.with_name(DOOMED + name)
        path.rename(doomed)  # at once, so no launch finds a half-deleted snapshot complete
        if (doomed / ".complete").stat().st_mtime != seen:
            doomed.rename(path)  # a launch took it since
            return
        self.drop(doomed)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="the box's <scratch>/res-eval")
    ap.add_argument("--leased", default="", help="comma-separated stage ids that leases name")
    ap.add_argument("--force", action="store_true", help="prune even if the last one was within a day")
    ap.add_argument("--dry-run", action="store_true", help="print what would go, delete nothing")
    args = ap.parse_args(argv)
    if kept := host_kept():
        log(f"pruned nothing: {kept}")
        return 0
    last = args.root / ".prune.last"
    if not (args.force or args.dry_run) and last.exists() and time.time() - last.stat().st_mtime < EVERY_S:
        return 0
    prune = Prune(args.root, set(filter(None, args.leased.split(","))), args.dry_run)
    prune.code(prune.runs())
    if not args.dry_run:
        try:
            last.touch()
        except OSError as exc:
            log(f"could not mark this prune done: {exc}")
    return 1 if prune.failed or prune.unread else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
