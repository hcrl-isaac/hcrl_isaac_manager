"""Start a process on this machine that outlives whatever stops the process that launched it."""

from __future__ import annotations

import functools
import subprocess
from collections.abc import Sequence
from typing import IO

SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
VERBATIM = "--expand-environment=no"  # systemd 254+ rewrites `$` in the command without it; older ones refuse it
# the shell exits at once, so the command is no descendant of the launcher: its own session alone does not hide it from
# a kill that walks the process tree
_LAUNCH = 'setsid "$@" >&2 & echo $!'


@functools.cache
def _scope() -> list[str]:
    """The prefix giving a command its own systemd scope, or [] where this user has no systemd manager to ask."""
    for prefix in ([*SCOPE, VERBATIM, "--"], [*SCOPE, "--"]):
        try:
            probe = subprocess.run([*prefix, "true"], stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if probe.returncode == 0:
            return prefix
    return []


def start(cmd: Sequence[str], log: IO | int = subprocess.DEVNULL) -> int:
    """Start ``cmd`` in its own session and, where systemd allows, its own cgroup, as no child of this process.

    Args:
        cmd: The command and its arguments.
        log: Where its stdout and stderr go.

    Returns:
        Its pid, which is also its process group.
    """
    out = subprocess.run(
        ["bash", "-c", _LAUNCH, "detach", *_scope(), *cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
        check=True,
    )
    return int(out.stdout)
