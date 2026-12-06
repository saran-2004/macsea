"""HEFT-style Earliest Finish Time (EFT) scheduler for independent tasks (carbon-unaware).

Notes
-----
In classical HEFT (Topcuoglu et al., 2002), DAG tasks are prioritized by upward rank
:math:`\\text{rank}_u(i) = \\bar{w}_i + \\max_{j \\in \\text{succ}(i)}(\\bar{c}_{ij} + \\text{rank}_u(j))`
and assigned greedily to the processor yielding the Earliest Finish Time (EFT).

Because MACSEA's task workload consists of **independent tasks without DAG precedence
edges** (:math:`\\text{succ}(i) = \\emptyset`, :math:`\\bar{c}_{ij} = 0`), upward rank
reduces to the mean execution cost across cluster servers:
:math:`\\text{rank}_u(i) = \\text{duration}_i \\cdot \\frac{1}{|S|} \\sum_{s \\in S} \\frac{1}{\\text{speed}_s}`
(monotonically equivalent to sorting by ``duration_s`` descending, breaking ties in
FIFO order), and HEFT reduces to EFT assignment in descending-rank order.
"""

from __future__ import annotations

from macsea.baselines.base import (
    QueuePolicy,
    earliest_finish_server,
    resolve_queue_policy,
    select_eligible_tasks,
    snapshot_resources,
)
from macsea.sim.models import TaskSpec
from macsea.sim.resources import ResourceTracker


class HEFTScheduler:
    """HEFT-style Earliest Finish Time (EFT) scheduler for independent tasks."""

    name = "EFT (HEFT w/o DAG)"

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
        eligible = select_eligible_tasks(pending_tasks, tracker, self.queue_policy)
        if not eligible:
            return []

        avail_cores, avail_mem, specs = snapshot_resources(tracker)
        mean_inv_speed = sum(1.0 / s.speed_factor for s in specs.values()) / len(specs)

        # Upward rank for independent tasks reduces to duration_s * mean(1 / speed_factor);
        # Python's Timsort preserves FIFO tie-breaking when we sort by -rank.
        ranked = sorted(
            eligible,
            key=lambda t: -(t.duration_s * mean_inv_speed),
        )

        decisions: list[tuple[TaskSpec, str]] = []
        for task in ranked:
            eft = earliest_finish_server(
                task, tracker.server_ids, avail_cores, avail_mem, specs, now
            )
            if eft is None:
                continue
            best_sid, _ = eft
            avail_cores[best_sid] -= task.cpu_cores
            avail_mem[best_sid] -= task.memory_gb
            decisions.append((task, best_sid))

        return decisions
