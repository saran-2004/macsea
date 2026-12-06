"""Core data models for the MACSEA discrete-event cluster simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

TaskStatus = Literal["COMPLETED", "UNALLOCATABLE"]


@dataclass(frozen=True)
class ServerSpec:
    """Static capacity, power profile, speed factor, and grid region of a server."""

    server_id: str
    cpu_cores: float
    memory_gb: float
    region: str
    idle_watts: float
    peak_watts: float
    speed_factor: float = 1.0


@dataclass(frozen=True)
class TaskSpec:
    """Immutable task arrival specification in physical units (cores, GB, seconds)."""

    job_id: int
    task_index: int
    arrival_s: float
    duration_s: float
    cpu_cores: float
    memory_gb: float
    priority: int

    @property
    def key(self) -> tuple[int, int]:
        return (self.job_id, self.task_index)


@dataclass(frozen=True)
class ServerInterval:
    """Piecewise-constant utilization interval on one server."""

    server_id: str
    start_s: float
    end_s: float
    allocated_cores: float
    allocated_memory_gb: float
    utilization: float


@dataclass(frozen=True)
class TaskRecord:
    """Simulation outcome for a single submitted task."""

    job_id: int
    task_index: int
    arrival_s: float
    duration_s: float
    cpu_cores: float
    memory_gb: float
    priority: int
    server_id: str | None
    start_s: float | None
    finish_s: float | None
    wait_s: float | None
    status: TaskStatus
    exec_duration_s: float | None = None


@dataclass(frozen=True)
class SimulationResult:
    """Complete output of a discrete-event simulation run."""

    tasks: tuple[TaskRecord, ...]
    intervals: tuple[ServerInterval, ...]
    servers: tuple[ServerSpec, ...]
    sim_start_s: float
    makespan_s: float
    total_tasks: int
    completed_tasks: int
    failed_tasks: int


def servers_from_dataframe(df: pd.DataFrame) -> list[ServerSpec]:
    """Convert a validated servers DataFrame (from ``load_servers``) into ``ServerSpec`` list."""
    has_speed = "speed_factor" in df.columns
    return [
        ServerSpec(
            server_id=str(row.server_id),
            cpu_cores=float(row.cpu_cores),
            memory_gb=float(row.memory_gb),
            region=str(row.region),
            idle_watts=float(row.idle_watts),
            peak_watts=float(row.peak_watts),
            speed_factor=float(row.speed_factor) if has_speed else 1.0,
        )
        for row in df.itertuples(index=False)
    ]


def tasks_from_dataframe(
    df: pd.DataFrame,
    reference_cpu_cores: float = 64.0,
    reference_memory_gb: float = 256.0,
) -> list[TaskSpec]:
    """Convert a validated ``tasks_completed`` DataFrame into ``TaskSpec`` objects.

    Uses ``cpu_cores`` / ``memory_gb`` directly when already present; otherwise scales
    normalized Google trace units ``cpu_req`` / ``mem_req`` by the provided reference
    server capacity.
    """
    has_phys = "cpu_cores" in df.columns and "memory_gb" in df.columns
    tasks: list[TaskSpec] = []
    for row in df.itertuples(index=False):
        cpu_c = float(row.cpu_cores) if has_phys else float(row.cpu_req) * float(reference_cpu_cores)
        mem_g = float(row.memory_gb) if has_phys else float(row.mem_req) * float(reference_memory_gb)
        tasks.append(
            TaskSpec(
                job_id=int(row.job_id),
                task_index=int(row.task_index),
                arrival_s=float(row.arrival_s),
                duration_s=float(row.duration_s),
                cpu_cores=cpu_c,
                memory_gb=mem_g,
                priority=int(row.priority),
            )
        )
    return tasks
