"""Discrete-event simulation engine for MACSEA."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from macsea.sim.models import ServerSpec, SimulationResult, TaskRecord, TaskSpec
from macsea.sim.resources import ResourceTracker

# Lower order processes first at the exact same timestamp.
_EVENT_FINISH = 0
_EVENT_ARRIVAL = 1


class Scheduler(Protocol):
    """Interface for schedulers invoked at discrete decision points."""

    def schedule(
        self,
        pending_tasks: list[TaskSpec],
        tracker: ResourceTracker,
        now: float,
    ) -> list[tuple[TaskSpec, str]]:
        """Choose ``(task, server_id)`` placements from the FIFO pending queue."""


@dataclass(frozen=True)
class _RunningTask:
    task: TaskSpec
    server_id: str
    start_s: float
    finish_s: float
    exec_duration_s: float


class DiscreteEventSimulator:
    """Discrete-event cluster simulator with FIFO pending queue and strict resource guards.

    Processes ``FINISH`` events before ``ARRIVAL`` events at equal timestamps, drains all
    events sharing a timestamp ``now_s``, and triggers one scheduling decision point on the
    FIFO pending queue whenever tasks arrive or resources are freed.
    """

    def __init__(self, servers: list[ServerSpec], sim_start_s: float = 0.0) -> None:
        self._servers = list(servers)
        self._sim_start_s = float(sim_start_s)

    def run(self, tasks: list[TaskSpec], scheduler: Scheduler) -> SimulationResult:
        tracker = ResourceTracker(self._servers, sim_start_s=self._sim_start_s)
        if not tasks:
            return SimulationResult(
                tasks=(),
                intervals=tracker.finalize(self._sim_start_s),
                servers=tuple(self._servers),
                sim_start_s=self._sim_start_s,
                makespan_s=self._sim_start_s,
                total_tasks=0,
                completed_tasks=0,
                failed_tasks=0,
            )

        sorted_tasks = sorted(tasks, key=lambda t: (t.arrival_s, t.job_id, t.task_index))
        if sorted_tasks[0].arrival_s < self._sim_start_s:
            raise ValueError(
                f"Task arrival {sorted_tasks[0].arrival_s} precedes sim_start_s {self._sim_start_s}"
            )

        # Event heap items: (time_s, event_kind, seq_id, payload)
        heap: list[tuple[float, int, int, object]] = []
        seq = 0
        for task in sorted_tasks:
            heapq.heappush(heap, (task.arrival_s, _EVENT_ARRIVAL, seq, task))
            seq += 1

        pending: deque[TaskSpec] = deque()
        records: list[TaskRecord] = []
        last_event_s = self._sim_start_s

        while heap:
            now_s = heap[0][0]
            last_event_s = max(last_event_s, now_s)

            # Drain all events occurring at timestamp `now_s` (FINISH before ARRIVAL).
            while heap and heap[0][0] == now_s:
                _, kind, _, payload = heapq.heappop(heap)
                if kind == _EVENT_FINISH:
                    running: _RunningTask = payload  # type: ignore[assignment]
                    tracker.release(
                        running.server_id,
                        running.task.cpu_cores,
                        running.task.memory_gb,
                        now_s,
                    )
                    records.append(
                        TaskRecord(
                            job_id=running.task.job_id,
                            task_index=running.task.task_index,
                            arrival_s=running.task.arrival_s,
                            duration_s=running.task.duration_s,
                            cpu_cores=running.task.cpu_cores,
                            memory_gb=running.task.memory_gb,
                            priority=running.task.priority,
                            server_id=running.server_id,
                            start_s=running.start_s,
                            finish_s=running.finish_s,
                            wait_s=running.start_s - running.task.arrival_s,
                            status="COMPLETED",
                            exec_duration_s=running.exec_duration_s,
                        )
                    )
                else:
                    arriving: TaskSpec = payload  # type: ignore[assignment]
                    if not tracker.can_ever_fit_anywhere(arriving.cpu_cores, arriving.memory_gb):
                        records.append(
                            TaskRecord(
                                job_id=arriving.job_id,
                                task_index=arriving.task_index,
                                arrival_s=arriving.arrival_s,
                                duration_s=arriving.duration_s,
                                cpu_cores=arriving.cpu_cores,
                                memory_gb=arriving.memory_gb,
                                priority=arriving.priority,
                                server_id=None,
                                start_s=None,
                                finish_s=None,
                                wait_s=None,
                                status="UNALLOCATABLE",
                            )
                        )
                    else:
                        pending.append(arriving)

            if pending:
                decisions = scheduler.schedule(list(pending), tracker, now_s)
                if decisions:
                    allocated_keys: set[tuple[int, int]] = set()
                    for task, server_id in decisions:
                        if task.key in allocated_keys:
                            raise ValueError(f"Scheduler selected duplicate task {task.key}")
                        tracker.allocate(server_id, task.cpu_cores, task.memory_gb, now_s)
                        speed = tracker.spec(server_id).speed_factor
                        exec_dur = task.duration_s / speed
                        finish_s = now_s + exec_dur
                        running_task = _RunningTask(
                            task=task,
                            server_id=server_id,
                            start_s=now_s,
                            finish_s=finish_s,
                            exec_duration_s=exec_dur,
                        )
                        heapq.heappush(heap, (finish_s, _EVENT_FINISH, seq, running_task))
                        seq += 1
                        allocated_keys.add(task.key)
                    pending = deque(t for t in pending if t.key not in allocated_keys)

        # Any remaining queued tasks at simulation end (if scheduler refused all placements)
        for leftover in pending:
            records.append(
                TaskRecord(
                    job_id=leftover.job_id,
                    task_index=leftover.task_index,
                    arrival_s=leftover.arrival_s,
                    duration_s=leftover.duration_s,
                    cpu_cores=leftover.cpu_cores,
                    memory_gb=leftover.memory_gb,
                    priority=leftover.priority,
                    server_id=None,
                    start_s=None,
                    finish_s=None,
                    wait_s=None,
                    status="UNALLOCATABLE",
                )
            )

        makespan_s = last_event_s
        intervals = tracker.finalize(makespan_s)

        records_sorted = tuple(
            sorted(records, key=lambda r: (r.arrival_s, r.job_id, r.task_index))
        )
        completed_cnt = sum(1 for r in records_sorted if r.status == "COMPLETED")
        failed_cnt = len(records_sorted) - completed_cnt

        return SimulationResult(
            tasks=records_sorted,
            intervals=intervals,
            servers=tuple(self._servers),
            sim_start_s=self._sim_start_s,
            makespan_s=makespan_s,
            total_tasks=len(records_sorted),
            completed_tasks=completed_cnt,
            failed_tasks=failed_cnt,
        )
