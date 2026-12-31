"""Start a process on this machine that outlives whatever stops the process that launched it."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO

SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
VERBATIM = "--expand-environment=no"  # systemd 254+ rewrites `$` in the command without it; older ones refuse it
# the shell exits at once, so the command is no descendant of the launcher: its own session alone does not hide it from
# a kill that walks the process tree
_LAUNCH = 'setsid "$@" &'
_REPORT = 'echo $$; exec "$@" >&2'  # runs inside the scope, so a pid comes back only once the command starts


def _ask(*cmd: str) -> str:
    """A query's stdout, or "" when it fails."""
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _scope() -> list[str]:
    """The prefix giving a command its own systemd scope, or [] when this user's systemd manager ends at logout."""
    if _ask("loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value").strip() != "yes":
        return []
    return [*SCOPE, *([VERBATIM] if VERBATIM.split("=")[0] in _ask("systemd-run", "--help") else []), "--"]


def _env() -> dict[str, str]:
    """This environment, with the runtime dir a cron job or system service lacks and `systemd-run --user` needs."""
    runtime = f"/run/user/{os.getuid()}"
    return {**({"XDG_RUNTIME_DIR": runtime} if Path(runtime).is_dir() else {}), **os.environ}


def start(cmd: Sequence[str], log: IO | int = subprocess.DEVNULL) -> int:
    """Start ``cmd`` in its own session and, where systemd allows, its own cgroup, as no child of this process.

    Args:
        cmd: The command and its arguments.
        log: Where its stdout and stderr go, and why a scope could not be made.

    Returns:
        Its pid, which is also its process group. Raises ``ChildProcessError`` when the shell that
        runs it did not start.
    """
    scope = _scope()
    for prefix in [scope, []] if scope else [[]]:
        if not prefix:
            print("[res] started without a systemd scope: it stops if the service this launch runs in does",
                  file=sys.stderr)  # fmt: skip
        out = subprocess.run(
            ["bash", "-c", _LAUNCH, "detach", *prefix, "bash", "-c", _REPORT, "detach", *cmd],
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        ).stdout.strip()
        if out:
            return int(out)
    raise ChildProcessError(f"could not start {cmd[0]}")
