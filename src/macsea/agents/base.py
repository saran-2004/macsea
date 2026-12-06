"""Base agent interfaces, cluster state snapshot, and shared physics helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

from macsea.eval.sla import SlaConfig
from macsea.sim.models import ServerSpec, TaskSpec

_EPS = 1e-9
_JOULES_PER_KWH = 3_600_000.0


class AgentOutput(NamedTuple):
    """Normalized [0, 1] server scores (1 = best) paired with an interpretable reason."""

    scores: dict[str, float]
    reason: str


class ResourceView(Protocol):
    """Read-only resource availability interface exposed to agents."""

    @property
    def server_ids(self) -> tuple[str, ...]: ...

    def spec(self, server_id: str) -> ServerSpec: ...

    def available_cores(self, server_id: str) -> float: ...

    def available_memory_gb(self, server_id: str) -> float: ...

    def allocated_cores(self, server_id: str) -> float: ...

    def can_fit(self, server_id: str, cpu_cores: float, memory_gb: float) -> bool: ...


@dataclass(frozen=True)
class ClusterState:
    """Immutable cluster snapshot passed to scoring agents (no inter-agent visibility)."""

    now: float
    tracker: ResourceView
    carbon_intensities: dict[str, float]
    carbon_month: str
    sla_config: SlaConfig
    cluster_horizon_s: float = 0.0
    running_tasks_by_server: dict[str, tuple[tuple[float, float, float], ...]] = field(
        default_factory=dict
    )

    def predict_queue_wait_s(self, server_id: str, task: TaskSpec) -> float:
        """Predict additional wait before ``server_id`` has free capacity for ``task``."""
        if self.tracker.can_fit(server_id, task.cpu_cores, task.memory_gb):
            return 0.0

        spec = self.tracker.spec(server_id)
        if task.cpu_cores > spec.cpu_cores + _EPS or task.memory_gb > spec.memory_gb + _EPS:
            return float("inf")

        avail_c = self.tracker.available_cores(server_id)
        avail_m = self.tracker.available_memory_gb(server_id)
        running = sorted(self.running_tasks_by_server.get(server_id, ()), key=lambda x: x[0])
        for finish_s, req_c, req_m in running:
            avail_c += req_c
            avail_m += req_m
            if avail_c + _EPS >= task.cpu_cores and avail_m + _EPS >= task.memory_gb:
                return max(0.0, finish_s - self.now)
        return float("inf")


class ScoringAgent(Protocol):
    """Common interface implemented by server-scoring MACSEA agents."""

    name: str

    def score(
        self,
        task: TaskSpec,
        candidate_servers: list[ServerSpec],
        state: ClusterState,
    ) -> AgentOutput:
        """Return ``({server_id: score in [0, 1]}, reason)`` where 1.0 is best."""


def marginal_energy_kwh(
    task: TaskSpec,
    server: ServerSpec,
    state: ClusterState,
) -> float:
    """Compute marginal energy (kWh) of placing ``task`` on ``server``.

    Under the linear Fan et al. (2007) active+idle power model
    ``P_s(u) = P_idle,s + (P_peak,s - P_idle,s) * u`` and SPECpower speed factor,
    adding utilization ``du = task.cpu_cores / server.cpu_cores`` for
    ``exec_s = task.duration_s / server.speed_factor`` adds marginal energy:
    ``(P_peak,s - P_idle,s) * du * exec_s / 3.6e6`` kWh.
    """
    exec_s = task.duration_s / server.speed_factor
    du = task.cpu_cores / server.cpu_cores
    dyn_j = (server.peak_watts - server.idle_watts) * du * exec_s
    return dyn_j / _JOULES_PER_KWH


def normalize_lower_is_better(values: dict[str, float]) -> dict[str, float]:
    """Min-max normalize cost values into ``[0, 1]`` where lowest cost maps to ``1.0``."""
    if not values:
        return {}
    vmin = min(values.values())
    vmax = max(values.values())
    span = vmax - vmin
    if span <= 1e-12:
        return {sid: 1.0 for sid in values}
    return {sid: max(0.0, min(1.0, (vmax - val) / span)) for sid, val in values.items()}
