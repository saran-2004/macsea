"""Trivial FirstFit baseline scheduler to exercise the discrete-event simulator."""

from __future__ import annotations

from macsea.sim.models import TaskSpec
from macsea.sim.resources import ResourceTracker

_EPS = 1e-9


class FirstFitScheduler:
    """Assigns tasks from the FIFO pending queue to the first feasible server.

    Parameters
    ----------
    strict_fifo:
        When ``True`` (default), stops scanning the pending queue at the first task
        that cannot currently fit on any server (preserving strict FIFO head-of-line order).
        When ``False``, scans through the FIFO queue and schedules any subsequent tasks
        that fit (non-blocking FIFO / backfill).
    """

    def __init__(self, strict_fifo: bool = True) -> None:
        self.strict_fifo = strict_fifo

    def select_allocations(
        self,
        pending_queue: list[TaskSpec],
        tracker: ResourceTracker,
        now_s: float,
    ) -> list[tuple[TaskSpec, str]]:
        # Track remaining capacity locally within this decision batch.
        avail_cores = {sid: tracker.available_cores(sid) for sid in tracker.server_ids}
        avail_mem = {sid: tracker.available_memory_gb(sid) for sid in tracker.server_ids}

        decisions: list[tuple[TaskSpec, str]] = []
        for task in pending_queue:
            chosen: str | None = None
            for sid in tracker.server_ids:
                if (
                    avail_cores[sid] + _EPS >= task.cpu_cores
                    and avail_mem[sid] + _EPS >= task.memory_gb
                ):
                    chosen = sid
                    break

            if chosen is None:
                if self.strict_fifo:
                    break
                continue

            avail_cores[chosen] -= task.cpu_cores
            avail_mem[chosen] -= task.memory_gb
            decisions.append((task, chosen))

        return decisions
