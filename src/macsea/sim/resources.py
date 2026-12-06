"""Per-server resource capacity tracker with strict over-allocation guards."""

from __future__ import annotations

from dataclasses import dataclass

from macsea.sim.models import ServerInterval, ServerSpec

_EPS = 1e-9


class OverAllocationError(RuntimeError):
    """Raised if an allocation would exceed a server's CPU or memory capacity."""


@dataclass
class _ServerAllocationState:
    spec: ServerSpec
    allocated_cores: float = 0.0
    allocated_memory_gb: float = 0.0
    last_change_s: float = 0.0


class ResourceTracker:
    """Tracks per-server allocated CPU cores and RAM GB and logs utilization intervals."""

    def __init__(self, servers: list[ServerSpec], sim_start_s: float = 0.0) -> None:
        if not servers:
            raise ValueError("ResourceTracker requires at least one server")
        self._states: dict[str, _ServerAllocationState] = {}
        self._server_order: list[str] = []
        for s in servers:
            if s.server_id in self._states:
                raise ValueError(f"Duplicate server_id {s.server_id!r}")
            if s.cpu_cores <= 0 or s.memory_gb <= 0:
                raise ValueError(f"Server {s.server_id!r} must have positive CPU and memory")
            self._states[s.server_id] = _ServerAllocationState(
                spec=s, last_change_s=float(sim_start_s)
            )
            self._server_order.append(s.server_id)
        self._intervals: list[ServerInterval] = []
        self._sim_start_s = float(sim_start_s)

    @property
    def server_ids(self) -> tuple[str, ...]:
        return tuple(self._server_order)

    def spec(self, server_id: str) -> ServerSpec:
        return self._states[server_id].spec

    def available_cores(self, server_id: str) -> float:
        st = self._states[server_id]
        return max(0.0, st.spec.cpu_cores - st.allocated_cores)

    def available_memory_gb(self, server_id: str) -> float:
        st = self._states[server_id]
        return max(0.0, st.spec.memory_gb - st.allocated_memory_gb)

    def allocated_cores(self, server_id: str) -> float:
        return self._states[server_id].allocated_cores

    def allocated_memory_gb(self, server_id: str) -> float:
        return self._states[server_id].allocated_memory_gb

    def utilization(self, server_id: str) -> float:
        st = self._states[server_id]
        return st.allocated_cores / st.spec.cpu_cores

    def can_fit(self, server_id: str, cpu_cores: float, memory_gb: float) -> bool:
        st = self._states[server_id]
        return (
            st.allocated_cores + cpu_cores <= st.spec.cpu_cores + _EPS
            and st.allocated_memory_gb + memory_gb <= st.spec.memory_gb + _EPS
        )

    def can_ever_fit_anywhere(self, cpu_cores: float, memory_gb: float) -> bool:
        return any(
            cpu_cores <= st.spec.cpu_cores + _EPS and memory_gb <= st.spec.memory_gb + _EPS
            for st in self._states.values()
        )

    def _flush_server_interval(self, server_id: str, now_s: float) -> None:
        st = self._states[server_id]
        if now_s < st.last_change_s - _EPS:
            raise ValueError(
                f"Time moved backwards on {server_id}: {now_s} < {st.last_change_s}"
            )
        if now_s > st.last_change_s + _EPS:
            util = min(1.0, max(0.0, st.allocated_cores / st.spec.cpu_cores))
            self._intervals.append(
                ServerInterval(
                    server_id=server_id,
                    start_s=st.last_change_s,
                    end_s=float(now_s),
                    allocated_cores=st.allocated_cores,
                    allocated_memory_gb=st.allocated_memory_gb,
                    utilization=util,
                )
            )
            st.last_change_s = float(now_s)

    def allocate(self, server_id: str, cpu_cores: float, memory_gb: float, now_s: float) -> None:
        if cpu_cores <= 0 or memory_gb <= 0:
            raise ValueError(f"Allocation must be positive; got cpu={cpu_cores}, mem={memory_gb}")
        st = self._states[server_id]
        if not self.can_fit(server_id, cpu_cores, memory_gb):
            raise OverAllocationError(
                f"Over-allocation on {server_id} at t={now_s}: "
                f"req=({cpu_cores}c, {memory_gb}GB), "
                f"avail=({self.available_cores(server_id)}c, {self.available_memory_gb(server_id)}GB)"
            )
        self._flush_server_interval(server_id, now_s)
        st.allocated_cores = min(st.spec.cpu_cores, st.allocated_cores + cpu_cores)
        st.allocated_memory_gb = min(st.spec.memory_gb, st.allocated_memory_gb + memory_gb)

    def release(self, server_id: str, cpu_cores: float, memory_gb: float, now_s: float) -> None:
        st = self._states[server_id]
        new_cores = st.allocated_cores - cpu_cores
        new_mem = st.allocated_memory_gb - memory_gb
        if new_cores < -_EPS or new_mem < -_EPS:
            raise OverAllocationError(
                f"Negative allocation after release on {server_id}: cores={new_cores}, mem={new_mem}"
            )
        self._flush_server_interval(server_id, now_s)
        st.allocated_cores = 0.0 if abs(new_cores) < _EPS else new_cores
        st.allocated_memory_gb = 0.0 if abs(new_mem) < _EPS else new_mem

    def finalize(self, makespan_s: float) -> tuple[ServerInterval, ...]:
        """Flush final intervals (including idle time) up to ``makespan_s``."""
        for sid in self._server_order:
            self._flush_server_interval(sid, makespan_s)
        return tuple(self._intervals)
