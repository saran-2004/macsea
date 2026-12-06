"""FirstFit baseline scheduler (carbon-unaware)."""

from __future__ import annotations

from macsea.baselines.base import (
    QueuePolicy,
    first_feasible_server,
    resolve_queue_policy,
    snapshot_resources,
)
from macsea.sim.models import TaskSpec
from macsea.sim.resources import ResourceTracker


class FirstFitScheduler:
    """Assigns tasks in FIFO order to the first server with sufficient capacity."""

    name = "FirstFit"

    def __init__(
        self,
        queue_policy: QueuePolicy = "non_blocking_fifo",
        strict_fifo: bool | None = None,
    ) -> None:
        self.queue_policy = resolve_queue_policy(queue_policy, strict_fifo)

    def schedule(
        self,
        pending_tasks: list[TaskSpec],
        tracker: ResourceTracker,
        now: float,
    ) -> list[tuple[TaskSpec, str]]:
        avail_cores, avail_mem, _ = snapshot_resources(tracker)
        decisions: list[tuple[TaskSpec, str]] = []

        for task in pending_tasks:
            chosen = first_feasible_server(task, tracker.server_ids, avail_cores, avail_mem)
            if chosen is None:
                if self.queue_policy == "strict_fifo":
                    break
                continue
            avail_cores[chosen] -= task.cpu_cores
            avail_mem[chosen] -= task.memory_gb
            decisions.append((task, chosen))

        return decisions
