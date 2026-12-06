"""Linear utilization-based server power and energy integration model.

Power Model
-----------
For server :math:`s` at CPU utilization :math:`u = \\text{allocated\\_cores}_s / \\text{total\\_cores}_s \\in [0, 1]`:

.. math::

    P_s(u) = P_{\\text{idle}, s} + (P_{\\text{peak}, s} - P_{\\text{idle}, s}) \\cdot u

Energy over piecewise-constant utilization intervals :math:`[t_k, t_{k+1}]` up to makespan is
integrated as :math:`E_s = \\sum_k P_s(u_{s,k}) \\cdot (t_{k+1} - t_k) / 3{,}600{,}000` kWh,
including all idle intervals (:math:`u = 0`, :math:`P_s(0) = P_{\\text{idle}, s}`).

References
----------
- Fan, X., Weber, W.-D., & Barroso, L. A. (2007). *Power provisioning for a warehouse-sized
  computer.* ACM SIGARCH Computer Architecture News (ISCA '07), 35(2), 13-23.
- SPECpower_ssj2008 published benchmark results for :math:`P_{\\text{idle}}` (Active Idle)
  and :math:`P_{\\text{peak}}` (100% Target Load), configured in ``config/servers_power.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass

from macsea.sim.models import ServerSpec, SimulationResult

_SECONDS_PER_HOUR = 3600.0
_WATTS_PER_KW = 1000.0


@dataclass(frozen=True)
class ServerEnergyBreakdown:
    """Integrated energy and utilization statistics for a single server."""

    server_id: str
    region: str
    duration_s: float
    idle_energy_kwh: float
    dynamic_energy_kwh: float
    total_energy_kwh: float
    total_energy_wh: float
    mean_power_w: float
    mean_utilization: float


@dataclass(frozen=True)
class ClusterEnergyReport:
    """Cluster-wide energy breakdown aggregated across all servers."""

    by_server: dict[str, ServerEnergyBreakdown]
    makespan_s: float
    total_idle_energy_kwh: float
    total_dynamic_energy_kwh: float
    total_energy_kwh: float
    total_energy_wh: float
    cluster_mean_utilization: float
    server_mean_utilization: float


def server_power_watts(utilization: float, idle_watts: float, peak_watts: float) -> float:
    """Compute instantaneous server power in Watts using Fan et al. (2007) linear model.

    ``P(u) = idle_watts + (peak_watts - idle_watts) * u``, for ``0 <= u <= 1``.
    """
    if not (0.0 <= utilization <= 1.0):
        raise ValueError(f"utilization must be in [0, 1], got {utilization}")
    if idle_watts < 0 or peak_watts < idle_watts:
        raise ValueError(
            f"Expected 0 <= idle_watts <= peak_watts, got idle={idle_watts}, peak={peak_watts}"
        )
    return float(idle_watts + (peak_watts - idle_watts) * utilization)


def integrate_cluster_energy(sim_result: SimulationResult) -> ClusterEnergyReport:
    """Integrate ``P_s(u)`` over all recorded server intervals up to ``makespan_s``."""
    server_map: dict[str, ServerSpec] = {s.server_id: s for s in sim_result.servers}
    duration_by_srv: dict[str, float] = {sid: 0.0 for sid in server_map}
    idle_j_by_srv: dict[str, float] = {sid: 0.0 for sid in server_map}
    dyn_j_by_srv: dict[str, float] = {sid: 0.0 for sid in server_map}
    util_time_by_srv: dict[str, float] = {sid: 0.0 for sid in server_map}
    alloc_core_s_total = 0.0

    for iv in sim_result.intervals:
        dt = iv.end_s - iv.start_s
        if dt <= 0:
            continue
        spec = server_map[iv.server_id]
        idle_w = spec.idle_watts
        dyn_w = (spec.peak_watts - spec.idle_watts) * iv.utilization

        duration_by_srv[iv.server_id] += dt
        idle_j_by_srv[iv.server_id] += idle_w * dt
        dyn_j_by_srv[iv.server_id] += dyn_w * dt
        util_time_by_srv[iv.server_id] += iv.utilization * dt
        alloc_core_s_total += iv.allocated_cores * dt

    j_per_kwh = _SECONDS_PER_HOUR * _WATTS_PER_KW
    by_server: dict[str, ServerEnergyBreakdown] = {}
    for sid, spec in server_map.items():
        dur = duration_by_srv[sid]
        idle_kwh = idle_j_by_srv[sid] / j_per_kwh
        dyn_kwh = dyn_j_by_srv[sid] / j_per_kwh
        tot_kwh = idle_kwh + dyn_kwh
        tot_wh = tot_kwh * _WATTS_PER_KW
        mean_p = (idle_j_by_srv[sid] + dyn_j_by_srv[sid]) / dur if dur > 0 else spec.idle_watts
        mean_u = util_time_by_srv[sid] / dur if dur > 0 else 0.0
        by_server[sid] = ServerEnergyBreakdown(
            server_id=sid,
            region=spec.region,
            duration_s=dur,
            idle_energy_kwh=idle_kwh,
            dynamic_energy_kwh=dyn_kwh,
            total_energy_kwh=tot_kwh,
            total_energy_wh=tot_wh,
            mean_power_w=mean_p,
            mean_utilization=mean_u,
        )

    span_s = max(0.0, sim_result.makespan_s - sim_result.sim_start_s)
    total_cluster_cores = sum(s.cpu_cores for s in sim_result.servers)
    cluster_mean_u = (
        alloc_core_s_total / (total_cluster_cores * span_s)
        if span_s > 0 and total_cluster_cores > 0
        else 0.0
    )
    server_mean_u = (
        sum(b.mean_utilization for b in by_server.values()) / len(by_server)
        if by_server
        else 0.0
    )

    total_idle_kwh = sum(b.idle_energy_kwh for b in by_server.values())
    total_dyn_kwh = sum(b.dynamic_energy_kwh for b in by_server.values())
    total_kwh = total_idle_kwh + total_dyn_kwh

    return ClusterEnergyReport(
        by_server=by_server,
        makespan_s=sim_result.makespan_s,
        total_idle_energy_kwh=total_idle_kwh,
        total_dynamic_energy_kwh=total_dyn_kwh,
        total_energy_kwh=total_kwh,
        total_energy_wh=total_kwh * _WATTS_PER_KW,
        cluster_mean_utilization=cluster_mean_u,
        server_mean_utilization=server_mean_u,
    )
