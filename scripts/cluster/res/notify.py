"""Announce a detached run's milestones (finished, cut, resumed, resume failed, ended early) to its owning project.

A session waiting on a long run is not woken by a watch it no longer hears, so each milestone goes to the run's
project through `pls announce`, whose mailbox wakes that project's coordinator. Each (stage, milestone) is
announced once, however many watches see it.
"""

from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING

import leases as ls
from inventory import MANAGER_DIR

if TYPE_CHECKING:
    from evaluate import Stage

SENT = ls.STORE.parent / "announced.json"
PROJECT_FILE = "project"  # in a run's stage: the project its milestones go to
EXPIRES = "3d"  # a weekend's runs still reach a project that reads its mail on Monday
SEND_S = 90.0
WORDS = {
    "finished": "finished",
    "cut": "was cut by its hold's end",
    "resumed": "was resumed",
    "resume_unconfirmed": "was relaunched, but its resume is NOT confirmed",
    "resume_failed": "was NOT resumed",
    "ended": "ended before its target",
    "unwatched": "is no longer watched (stalled, or its log went unreadable); it may still be running",
    "continued": "was not resumed: another stage already continues its W&B run",
}


# watch_run.sh's failure lines, so the announcement quotes what ended the run
FAILURE = (
    "Traceback|error running python|Error executing|CUDA out of memory|Could not override|No contact sensors"
    "|Segmentation fault|Killed|srun: error|Disk quota exceeded|[A-Za-z]+Error:"
)


def facts(stage: Stage) -> dict[str, str]:
    """The run's W&B run, last ``Learning iteration k/N`` and last few failure lines, read from its log in one probe."""
    import follow

    log = shlex.quote(f"{stage.dir}/log")
    out = follow._probe(
        stage,
        f"grep -oE 'https://[^ ]+/runs/[A-Za-z0-9]+' {log} | tail -n 1; echo __IT__; grep -oE 'Learning iteration [0-9]+/[0-9]+'"
        f" {log} | tail -n 1; echo __ERR__; grep -E {shlex.quote(FAILURE)} {log} | tail -n 3",
    )
    url, _, rest = out.partition("__IT__")
    it, _, err = rest.partition("__ERR__")
    return {
        "wandb": url.strip(),
        "iteration": it.strip().removeprefix("Learning iteration "),
        "log": " | ".join(x.strip()[:200] for x in err.strip().splitlines()),
    }


def owner(stage: Stage, holder: str) -> str:
    """The run's project: its stage's ``project`` file, else PLS_PROJECT, else the holder's project part."""
    import move

    raw = (move.read_stage(stage, PROJECT_FILE) or "").strip()
    return raw or os.environ.get("PLS_PROJECT", "").strip() or holder.split("/", 1)[0].strip()


def text(kind: str, label: str, holder: str, fields: dict[str, object]) -> str:
    """The announcement: a first line naming the run and what happened, then one ``key: value`` line per field."""
    lines = [f"[run] {label} ({holder}) {WORDS.get(kind, kind)}"]
    lines += [f"{k}: {v}" for k, v in fields.items() if v not in (None, "")]
    return "\n".join(lines)


def _mark(key: str, sent: bool = True) -> bool:
    """Record ``key`` as announced (or, with ``sent`` False, as not); False when that changes nothing."""
    SENT.parent.mkdir(parents=True, exist_ok=True)
    with (SENT.parent / "announced.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = json.loads(SENT.read_text()) if SENT.is_file() else []
        if (key in done) == sent:
            return False
        SENT.write_text(json.dumps([*done[-2000:], key] if sent else [k for k in done if k != key]))
        return True


def send(project: str, body: str) -> bool:
    """`pls announce --to <project> --from <project> <body>`; never raises (a watch outlives a failed send)."""
    path = os.pathsep.join(filter(None, [str(MANAGER_DIR / "src"), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PYTHONPATH": path}
    argv = [sys.executable, "-m", "hcrl_cli.announce", "--to", project, "--from", project, "--expires", EXPIRES, body]
    try:
        out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=SEND_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[notify] announcing to {project} failed: {e}", file=sys.stderr)
        return False
    if out.returncode != 0:
        print(f"[notify] announcing to {project} failed: {(out.stderr or out.stdout).strip()}", file=sys.stderr)
        return False
    return True


def milestone(kind: str, stage: Stage, holder: str, label: str, **fields: object) -> None:
    """Announce ``kind`` for ``stage``'s run to its project, once per (stage, kind).

    Args:
        kind: A key of ``WORDS``.
        stage: The run's stage (for a resume, the cut run's).
        holder: The run's holder.
        label: The watch's name for the run.
        fields: Extra ``key: value`` lines (W&B run, hold job, checkpoint, why).
    """
    key = f"{stage.dir}:{kind}"
    if not holder or not _mark(key):
        return
    project = owner(stage, holder)
    base = {"cluster": stage.t.pool, "job": stage.t.job or None, "card": f"{stage.t.host}:gpu{stage.t.gpu}",
            "stage": stage.dir}  # fmt: skip
    body = text(kind, label, holder, {**fields, **base})
    if send(project, body):
        print(f"[notify] {label}: announced '{WORDS.get(kind, kind)}' to {project}", file=sys.stderr)
    else:  # the next watch that sees it tries again
        _mark(key, sent=False)


def write_owner(stage: Stage, project: str) -> None:
    """Record the run's project in its stage, so its watches and resumes announce to it."""
    if project:
        stage.write(project.strip() + "\n", PROJECT_FILE, mode=0o644)
