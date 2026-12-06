"""RoundRobin baseline scheduler (carbon-unaware)."""

from __future__ import annotations

from macsea.baselines.base import (
    QueuePolicy,
    first_feasible_server,
    resolve_queue_policy,
    snapshot_resources,
)
from macsea.sim.models import TaskSpec
from macsea.sim.resources import ResourceTracker


class RoundRobinScheduler:
    """Cycles across servers in a persistent round-robin ring (carbon-unaware)."""

    name = "RoundRobin"

    def __init__(
        self,
        queue_policy: QueuePolicy = "non_blocking_fifo",
        strict_fifo: bool | None = None,
    ) -> None:
        self.queue_policy = resolve_queue_policy(queue_policy, strict_fifo)
        self._cursor = 0

    def schedule(
        self,
        pending_tasks: list[TaskSpec],
        tracker: ResourceTracker,
        now: float,
    ) -> list[tuple[TaskSpec, str]]:
        server_ids = tracker.server_ids
        n_servers = len(server_ids)
        avail_cores, avail_mem, _ = snapshot_resources(tracker)
        decisions: list[tuple[TaskSpec, str]] = []

        for task in pending_tasks:
            rotated_order = [
                server_ids[(self._cursor + offset) % n_servers] for offset in range(n_servers)
            ]
            chosen = first_feasible_server(task, rotated_order, avail_cores, avail_mem)
            if chosen is None:
                if self.queue_policy == "strict_fifo":
                    break
                continue
            chosen_idx = server_ids.index(chosen)
            self._cursor = (chosen_idx + 1) % n_servers
            avail_cores[chosen] -= task.cpu_cores
            avail_mem[chosen] -= task.memory_gb
            decisions.append((task, chosen))

        return decisions
