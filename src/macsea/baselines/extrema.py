"""MinMin and MaxMin batch heuristic schedulers (carbon-unaware)."""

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


def _extrema_min_completion_schedule(
    pending_tasks: list[TaskSpec],
    tracker: ResourceTracker,
    now: float,
    queue_policy: QueuePolicy,
    pick_max: bool,
) -> list[tuple[TaskSpec, str]]:
    """Shared MinMin / MaxMin allocation loop over eligible pending tasks."""
    eligible = select_eligible_tasks(pending_tasks, tracker, queue_policy)
    if not eligible:
        return []

    avail_cores, avail_mem, specs = snapshot_resources(tracker)
    server_ids = tracker.server_ids
    max_c = max(avail_cores.values()) + 1e-9
    max_m = max(avail_mem.values()) + 1e-9
    # Prune tasks that cannot fit any server even before placements start
    remaining: list[TaskSpec] = [
        t for t in eligible if t.cpu_cores <= max_c and t.memory_gb <= max_m
    ]
    decisions: list[tuple[TaskSpec, str]] = []

    while remaining:
        max_c = max(avail_cores.values()) + 1e-9
        max_m = max(avail_mem.values()) + 1e-9
        best_idx: int | None = None
        best_sid: str | None = None
        best_metric: float = float("-inf") if pick_max else float("inf")
        next_remaining: list[TaskSpec] = []

        for task in remaining:
            if task.cpu_cores > max_c or task.memory_gb > max_m:
                continue
            eft = earliest_finish_server(
                task, server_ids, avail_cores, avail_mem, specs, now
            )
            if eft is None:
                continue
            sid, finish_t = eft
            cur_idx = len(next_remaining)
            next_remaining.append(task)
            better = (finish_t > best_metric) if pick_max else (finish_t < best_metric)
            if better:
                best_metric = finish_t
                best_idx = cur_idx
                best_sid = sid

        if best_idx is None or best_sid is None:
            break

        chosen_task = next_remaining.pop(best_idx)
        avail_cores[best_sid] -= chosen_task.cpu_cores
        avail_mem[best_sid] -= chosen_task.memory_gb
        decisions.append((chosen_task, best_sid))
        remaining = next_remaining

    return decisions


class MinMinScheduler:
    """Assigns the task with the globally smallest minimum finish time first."""

    name = "MinMin"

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
        return _extrema_min_completion_schedule(
            pending_tasks, tracker, now, self.queue_policy, pick_max=False
        )


class MaxMinScheduler:
    """Assigns the task with the largest minimum finish time to its fastest server first."""

    name = "MaxMin"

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
        return _extrema_min_completion_schedule(
            pending_tasks, tracker, now, self.queue_policy, pick_max=True
        )
