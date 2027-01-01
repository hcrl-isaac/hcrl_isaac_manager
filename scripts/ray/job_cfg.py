"""Write the serialized env and agent cfgs a Ray job will build, for the preflight to read which files it needs.

Runs in the ilab venv from a scratch directory (Hydra writes its outputs there), with PYTHONPATH routing a worktree set.

Usage:
    python scripts/ray/job_cfg.py <output file> <the job's arguments>
"""

from __future__ import annotations

import argparse
import re
import sys

OVERRIDE = re.compile(r"[+~]*(env|agent)\.|(physics|presets|renderer)=")


def parse_job(tokens: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """The task selection and cfg overrides in one job's arguments, as train.py reads them.

    Args:
        tokens: The arguments after the script name.

    Returns:
        ``(args, overrides)``: ``args.task`` is None when the job names no task.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument("--task")
    parser.add_argument("--source")
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--resources")  # artifact keys the job fetches whatever its cfgs reference
    for free_text in ("--run_name", "--run_group"):  # their values can look like overrides
        parser.add_argument(free_text)
    args, rest = parser.parse_known_args(tokens)
    return args, [t for t in rest if OVERRIDE.match(t)]


def main() -> None:
    """Build the job's cfgs with its overrides and write them to the output file."""
    out, *tokens = sys.argv[1:]
    args, overrides = parse_job(tokens)

    import hcrl_isaaclab.tasks  # noqa: F401
    from hcrl_isaaclab.tasks_registry import import_sources, resolve
    from hcrl_isaaclab.utils.artifacts import _blob
    from hcrl_isaaclab.utils.hydra import hydra_task_config

    import_sources()
    sys.argv = [sys.argv[0], *overrides]

    @hydra_task_config(resolve(args.task, args.source), args.agent)
    def write(env_cfg: object, agent_cfg: object) -> None:
        with open(out, "w") as f:
            f.write(_blob((env_cfg, agent_cfg)))

    write()


if __name__ == "__main__":
    main()
