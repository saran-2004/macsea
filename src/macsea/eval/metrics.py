"""Aggregate evaluation metrics for MACSEA simulations."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from macsea.carbon.intensity import ClusterCarbonReport, compute_cluster_carbon
from macsea.energy.power_model import ClusterEnergyReport, integrate_cluster_energy
from macsea.eval.sla import SlaConfig, SlaReport, evaluate_sla
from macsea.sim.models import SimulationResult


@dataclass(frozen=True)
class SimulationMetrics:
    """Unified simulation metrics covering energy, carbon, timing, SLA, and capacity."""

    total_energy_kwh: float
    total_energy_wh: float
    total_carbon_gco2: float
    carbon_month: str
    makespan_s: float
    mean_completion_time_s: float
    mean_wait_time_s: float
    sla_violation_pct: float
    sla_violations: int
    mean_utilization: float
    server_mean_utilization: float
    allocation_success_rate_pct: float
    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    energy_report: ClusterEnergyReport
    carbon_report: ClusterCarbonReport
    sla_report: SlaReport


def evaluate_simulation(
    sim_result: SimulationResult,
    carbon_df: pd.DataFrame,
    month: str | None = None,
    sla_cfg: SlaConfig | None = None,
) -> SimulationMetrics:
    """Compute energy, carbon, SLA, utilization, timing, and success metrics."""
    energy_rep = integrate_cluster_energy(sim_result)
    carbon_rep = compute_cluster_carbon(energy_rep, carbon_df, month=month)
    sla_rep = evaluate_sla(sim_result.tasks, sla_cfg=sla_cfg)

    completed = [t for t in sim_result.tasks if t.status == "COMPLETED" and t.finish_s is not None]
    if completed:
        mean_comp = sum((t.finish_s - t.arrival_s) for t in completed) / len(completed)  # type: ignore[operator]
        mean_wait = sum((t.wait_s or 0.0) for t in completed) / len(completed)
    else:
        mean_comp = 0.0
        mean_wait = 0.0

    alloc_rate = (
        (sim_result.completed_tasks / sim_result.total_tasks) * 100.0
        if sim_result.total_tasks > 0
        else 100.0
    )

    return SimulationMetrics(
        total_energy_kwh=energy_rep.total_energy_kwh,
        total_energy_wh=energy_rep.total_energy_wh,
        total_carbon_gco2=carbon_rep.total_carbon_gco2,
        carbon_month=carbon_rep.month,
        makespan_s=sim_result.makespan_s,
        mean_completion_time_s=mean_comp,
        mean_wait_time_s=mean_wait,
        sla_violation_pct=sla_rep.sla_violation_pct,
        sla_violations=sla_rep.violations,
        mean_utilization=energy_rep.cluster_mean_utilization,
        server_mean_utilization=energy_rep.server_mean_utilization,
        allocation_success_rate_pct=alloc_rate,
        total_tasks=sim_result.total_tasks,
        completed_tasks=sim_result.completed_tasks,
        failed_tasks=sim_result.failed_tasks,
        energy_report=energy_rep,
        carbon_report=carbon_rep,
        sla_report=sla_rep,
    )
