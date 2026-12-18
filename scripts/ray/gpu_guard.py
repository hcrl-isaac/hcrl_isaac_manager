"""Hold a Ray node's GPUs while processes outside Ray fill them, so Ray queues jobs instead of stacking them there.

Ray counts GPUs logically. This guard runs on each node (inside the Ray container, after `ray start`), polls
`nvidia-smi`, and keeps one placeholder actor (`num_gpus=1`, pinned to the node) per card that non-Ray work occupies.
It never stops a running job, releases a hold only after the cards stay quiet for a few polls, and exits once its
node leaves the cluster (a restarted head), so a restart's new guard is the only one.

usage: gpu_guard.py [--address auto] [--hold-mib 1024] [--interval 30] [--release-after 3] [--max-failures 10]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

# the threshold `pls res` uses for a card in use (scripts/cluster/res/probe.py HELD_MIB); a desktop session sits below
HOLD_MIB = 1024
HOLD_PREFIX = "gpu-guard-"


def card_memory_mib() -> list[int]:
    """Memory used on each of this node's cards, in MiB.

    Returns:
        One entry per card, in nvidia-smi order.
    """
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    return [int(line.strip()) for line in out.splitlines() if line.strip()]


def external_cards(used_mib: list[int], ray_gpus: float, hold_mib: int) -> int:
    """Cards busy with work Ray did not place: the busy cards beyond those Ray's own jobs hold.

    Args:
        used_mib: Memory used per card.
        ray_gpus: GPUs that Ray jobs (not this guard) hold on the node.
        hold_mib: Memory at or above which a card counts as busy.

    Returns:
        How many cards the guard should hold.
    """
    busy = sum(1 for used in used_mib if used >= hold_mib)
    return max(0, busy - int(-(-ray_gpus // 1)))


class Holds:
    """How many cards the guard holds, growing at once and shrinking only after `release_after` quiet polls."""

    def __init__(self, release_after: int) -> None:
        self.release_after = release_after
        self.held = 0
        self.quiet = 0

    def step(self, wanted: int) -> int:
        """The hold count after one poll that wants `wanted` cards held.

        Args:
            wanted: Cards that non-Ray work occupies at this poll.

        Returns:
            The number of cards to hold now.
        """
        if wanted >= self.held:
            self.held, self.quiet = wanted, 0
        else:
            self.quiet += 1
            if self.quiet >= self.release_after:
                self.held, self.quiet = wanted, 0
        return self.held


def ray_job_gpus(node_id: str) -> float:
    """GPUs that live Ray actors and running tasks other than the guard's hold on this node."""
    from ray.util.state import list_actors, list_tasks

    total = 0.0
    for actor in list_actors(filters=[("state", "=", "ALIVE"), ("node_id", "=", node_id)], detail=True, limit=10000):
        if not (actor.name or "").startswith(HOLD_PREFIX):
            total += float((actor.required_resources or {}).get("GPU", 0))
    for task in list_tasks(filters=[("state", "=", "RUNNING"), ("node_id", "=", node_id)], detail=True, limit=10000):
        if task.type == "NORMAL_TASK":
            total += float((task.required_resources or {}).get("GPU", 0))
    return total


def node_alive(node_id: str) -> bool:
    """Whether this node is alive in the cluster the dashboard serves now (a restarted head gives new node ids)."""
    from ray.util.state import list_nodes

    return any(n.state == "ALIVE" for n in list_nodes(filters=[("node_id", "=", node_id)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--address", default="auto", help="the Ray cluster to join (default: this node's)")
    ap.add_argument("--hold-mib", type=int, default=HOLD_MIB, help="memory at which a card counts as busy")
    ap.add_argument("--interval", type=float, default=30.0, help="seconds between polls")
    ap.add_argument("--release-after", type=int, default=3, help="quiet polls before a hold is released")
    ap.add_argument("--max-failures", type=int, default=10, help="failed polls in a row before the guard exits")
    args = ap.parse_args()

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address=args.address, namespace="gpu_guard", log_to_driver=False)
    node_id = ray.get_runtime_context().get_node_id()
    strategy = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)

    @ray.remote(num_gpus=1, num_cpus=0)
    class GpuHold:
        def ping(self) -> bool:
            return True

    actors: list = []
    holds = Holds(args.release_after)
    print(f"[gpu_guard] node {node_id[:12]}: hold at >= {args.hold_mib} MiB, poll every {args.interval:g}s", flush=True)
    failures = 0
    while True:
        try:
            if not node_alive(node_id):
                # `ray up` restarts the cluster but not this nohup'd process: leave rather than spin on a dead one
                sys.exit(f"[gpu_guard] node {node_id[:12]} is gone from the cluster; exiting")
            used = card_memory_mib()
            wanted = external_cards(used, ray_job_gpus(node_id), args.hold_mib)
        except Exception as exc:  # a failed read changes nothing: keep the holds as they are
            failures += 1
            print(f"[gpu_guard] poll failed ({exc}); holds unchanged at {len(actors)}", file=sys.stderr, flush=True)
            if failures >= args.max_failures:
                sys.exit(f"[gpu_guard] {failures} polls failed in a row; exiting")
            time.sleep(args.interval)
            continue
        failures = 0
        target = holds.step(wanted)
        while len(actors) < target:
            name = f"{HOLD_PREFIX}{node_id[:12]}-{time.time_ns()}"
            actors.append(GpuHold.options(name=name, scheduling_strategy=strategy).remote())
            print(f"[gpu_guard] card memory {used} MiB: holding {len(actors)} card(s)", flush=True)
        while len(actors) > target:
            ray.kill(actors.pop())
            print(f"[gpu_guard] card memory {used} MiB: holding {len(actors)} card(s)", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
