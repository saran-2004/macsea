"""Shared queue-policy and feasibility helpers for MACSEA schedulers."""

from __future__ import annotations

from typing import Literal

from macsea.sim.models import ServerSpec, TaskSpec
from macsea.sim.resources import ResourceTracker

QueuePolicy = Literal["non_blocking_fifo", "strict_fifo"]
_EPS = 1e-9


def snapshot_resources(
    tracker: ResourceTracker,
) -> tuple[dict[str, float], dict[str, float], dict[str, ServerSpec]]:
    """Return mutable available cores/memory dicts and static server specs."""
    avail_cores = {sid: tracker.available_cores(sid) for sid in tracker.server_ids}
    avail_mem = {sid: tracker.available_memory_gb(sid) for sid in tracker.server_ids}
    specs = {sid: tracker.spec(sid) for sid in tracker.server_ids}
    return avail_cores, avail_mem, specs


def can_fit_local(
    sid: str,
    task: TaskSpec,
    avail_cores: dict[str, float],
    avail_mem: dict[str, float],
) -> bool:
    return (
        avail_cores[sid] + _EPS >= task.cpu_cores
        and avail_mem[sid] + _EPS >= task.memory_gb
    )


def first_feasible_server(
    task: TaskSpec,
    server_order: list[str] | tuple[str, ...],
    avail_cores: dict[str, float],
    avail_mem: dict[str, float],
) -> str | None:
    """Return the first server in ``server_order`` that can fit ``task``."""
    for sid in server_order:
        if can_fit_local(sid, task, avail_cores, avail_mem):
            return sid
    return None


def earliest_finish_server(
    task: TaskSpec,
    server_order: tuple[str, ...],
    avail_cores: dict[str, float],
    avail_mem: dict[str, float],
    specs: dict[str, ServerSpec],
    now: float,
) -> tuple[str, float] | None:
    """Return ``(server_id, finish_time_s)`` minimizing completion time among feasible servers."""
    best_sid: str | None = None
    best_finish = float("inf")
    for sid in server_order:
        if not can_fit_local(sid, task, avail_cores, avail_mem):
            continue
        finish_t = now + task.duration_s / specs[sid].speed_factor
        if finish_t < best_finish - _EPS:
            best_finish = finish_t
            best_sid = sid
    if best_sid is None:
        return None
    return best_sid, best_finish


def resolve_queue_policy(
    queue_policy: QueuePolicy = "non_blocking_fifo",
    strict_fifo: bool | None = None,
) -> QueuePolicy:
    """Normalize queue policy parameter with optional legacy ``strict_fifo`` boolean."""
    if strict_fifo is not None:
        return "strict_fifo" if strict_fifo else "non_blocking_fifo"
    if queue_policy not in ("non_blocking_fifo", "strict_fifo"):
        raise ValueError(f"Unknown queue_policy {queue_policy!r}")
    return queue_policy


def select_eligible_tasks(
    pending_tasks: list[TaskSpec],
    tracker: ResourceTracker,
    queue_policy: QueuePolicy,
) -> list[TaskSpec]:
    """Return tasks eligible for batch scheduling under ``queue_policy``.

    - ``non_blocking_fifo``: all pending tasks may be considered (backfill allowed).
    - ``strict_fifo``: only the longest contiguous FIFO prefix starting at index 0
      that can be co-scheduled onto current free resources is exposed, preventing
      later tasks from jumping ahead of a blocked head-of-line task.
    """
    if queue_policy == "non_blocking_fifo":
        return list(pending_tasks)

    avail_cores, avail_mem, _ = snapshot_resources(tracker)
    prefix: list[TaskSpec] = []
    for task in pending_tasks:
        sid = first_feasible_server(task, tracker.server_ids, avail_cores, avail_mem)
        if sid is None:
            break
        avail_cores[sid] -= task.cpu_cores
        avail_mem[sid] -= task.memory_gb
        prefix.append(task)
    return prefix
