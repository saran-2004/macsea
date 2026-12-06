"""Tests for MACSEA simulator core: discrete-event engine, energy, carbon, SLA, metrics, FirstFit."""

from __future__ import annotations

import pandas as pd
import pytest

from macsea.baselines.first_fit import FirstFitScheduler
from macsea.carbon.intensity import compute_cluster_carbon, get_monthly_intensities
from macsea.data.loaders import load_carbon_monthly, load_servers, load_tasks_completed
from macsea.data.sampling import sample_jobs_for_offered_load
from macsea.energy.power_model import integrate_cluster_energy, server_power_watts
from macsea.eval.metrics import evaluate_simulation
from macsea.eval.sla import SlaConfig, compute_deadline_s, evaluate_sla
from macsea.sim.engine import DiscreteEventSimulator
from macsea.sim.models import ServerSpec, TaskSpec, servers_from_dataframe, tasks_from_dataframe
from macsea.sim.resources import OverAllocationError, ResourceTracker


def _tiny_cluster() -> tuple[list[ServerSpec], pd.DataFrame]:
    servers = [
        ServerSpec(
            server_id="A",
            cpu_cores=4.0,
            memory_gb=16.0,
            region="India",
            idle_watts=100.0,
            peak_watts=300.0,
        ),
        ServerSpec(
            server_id="B",
            cpu_cores=4.0,
            memory_gb=16.0,
            region="France",
            idle_watts=50.0,
            peak_watts=150.0,
        ),
    ]
    carbon_df = pd.DataFrame(
        {
            "area": ["India", "France"],
            "iso3_code": ["IND", "FRA"],
            "year_month": ["2026-04", "2026-04"],
            "date": ["2026-04-01", "2026-04-01"],
            "co2_intensity_gco2_kwh": [700.0, 50.0],
            "unit": ["gCO2/kWh", "gCO2/kWh"],
        }
    )
    return servers, carbon_df


def test_hand_computed_two_servers_three_tasks_exact() -> None:
    """Exact verification against hand-computed timings, energy (incl. idle), and carbon."""
    servers, carbon_df = _tiny_cluster()
    tasks = [
        TaskSpec(job_id=1, task_index=0, arrival_s=0.0, duration_s=3600.0, cpu_cores=2.0, memory_gb=4.0, priority=9),
        TaskSpec(job_id=1, task_index=1, arrival_s=0.0, duration_s=1800.0, cpu_cores=4.0, memory_gb=4.0, priority=5),
        TaskSpec(job_id=2, task_index=0, arrival_s=1800.0, duration_s=3600.0, cpu_cores=4.0, memory_gb=4.0, priority=9),
    ]

    sim = DiscreteEventSimulator(servers, sim_start_s=0.0)
    result = sim.run(tasks, FirstFitScheduler(strict_fifo=True))
    metrics = evaluate_simulation(result, carbon_df, month="2026-04")

    # Verify exact task placements & timings
    by_key = {(t.job_id, t.task_index): t for t in result.tasks}
    assert by_key[(1, 0)].server_id == "A"
    assert (by_key[(1, 0)].start_s, by_key[(1, 0)].finish_s, by_key[(1, 0)].wait_s) == (0.0, 3600.0, 0.0)

    assert by_key[(1, 1)].server_id == "B"
    assert (by_key[(1, 1)].start_s, by_key[(1, 1)].finish_s, by_key[(1, 1)].wait_s) == (0.0, 1800.0, 0.0)

    # T2 finished at 1800s before T3 arrived at 1800s, so B has 4 free cores at t=1800s
    assert by_key[(2, 0)].server_id == "B"
    assert (by_key[(2, 0)].start_s, by_key[(2, 0)].finish_s, by_key[(2, 0)].wait_s) == (1800.0, 5400.0, 0.0)

    assert metrics.makespan_s == pytest.approx(5400.0)
    assert metrics.mean_completion_time_s == pytest.approx(3000.0)
    assert metrics.mean_wait_time_s == pytest.approx(0.0)
    assert metrics.allocation_success_rate_pct == pytest.approx(100.0)
    assert metrics.sla_violation_pct == pytest.approx(0.0)

    # Server A: [0, 3600] @ 200W (0.200 kWh) + [3600, 5400] idle @ 100W (0.050 kWh) = 0.250 kWh
    srv_a = metrics.energy_report.by_server["A"]
    assert srv_a.total_energy_kwh == pytest.approx(0.250)
    assert srv_a.idle_energy_kwh == pytest.approx(0.150)
    assert srv_a.dynamic_energy_kwh == pytest.approx(0.100)
    assert srv_a.mean_utilization == pytest.approx(1.0 / 3.0)

    # Server B: [0, 1800] @ 150W (0.075 kWh) + [1800, 5400] @ 150W (0.150 kWh) = 0.225 kWh
    srv_b = metrics.energy_report.by_server["B"]
    assert srv_b.total_energy_kwh == pytest.approx(0.225)
    assert srv_b.idle_energy_kwh == pytest.approx(0.075)
    assert srv_b.dynamic_energy_kwh == pytest.approx(0.150)
    assert srv_b.mean_utilization == pytest.approx(1.0)

    assert metrics.total_energy_kwh == pytest.approx(0.475)
    assert metrics.total_energy_wh == pytest.approx(475.0)
    assert metrics.total_carbon_gco2 == pytest.approx(0.250 * 700.0 + 0.225 * 50.0)  # 186.25 gCO2
    assert metrics.mean_utilization == pytest.approx(2.0 / 3.0)


def test_queueing_wait_and_sla_violations() -> None:
    """Verify FIFO queuing delay and priority-tier SLA violation percentage."""
    servers = [
        ServerSpec("A", cpu_cores=4.0, memory_gb=16.0, region="India", idle_watts=100.0, peak_watts=200.0),
    ]
    carbon_df = pd.DataFrame(
        {
            "area": ["India"],
            "iso3_code": ["IND"],
            "year_month": ["2026-04"],
            "date": ["2026-04-01"],
            "co2_intensity_gco2_kwh": [650.0],
            "unit": ["gCO2/kWh"],
        }
    )
    # T1 runs [0, 100] (p=9, deadline=0+2*100=200 -> SAFE)
    # T2 arrives at 0, duration=30, waits 100s -> finishes 130 (p=9, deadline=0+2*30=60 -> VIOLATED)
    # T3 arrives at 0, duration=50, waits 130s -> finishes 180 (p=1, deadline=0+5*50=250 -> SAFE)
    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=100.0, cpu_cores=4.0, memory_gb=4.0, priority=9),
        TaskSpec(2, 0, arrival_s=0.0, duration_s=30.0, cpu_cores=4.0, memory_gb=4.0, priority=9),
        TaskSpec(3, 0, arrival_s=0.0, duration_s=50.0, cpu_cores=4.0, memory_gb=4.0, priority=1),
    ]
    result = DiscreteEventSimulator(servers).run(tasks, FirstFitScheduler(strict_fifo=True))
    metrics = evaluate_simulation(result, carbon_df, month="2026-04")

    assert metrics.makespan_s == pytest.approx(180.0)
    assert metrics.mean_wait_time_s == pytest.approx((0.0 + 100.0 + 130.0) / 3.0)
    assert metrics.mean_completion_time_s == pytest.approx((100.0 + 130.0 + 180.0) / 3.0)
    assert metrics.sla_violations == 1
    assert metrics.sla_violation_pct == pytest.approx(100.0 / 3.0)

    # Direct SLA helper checks for all 3 priority tiers
    cfg = SlaConfig(k_high=2.0, k_medium=3.0, k_low=5.0)
    assert compute_deadline_s(10.0, 20.0, priority=9, sla_cfg=cfg) == pytest.approx(50.0)
    assert compute_deadline_s(10.0, 20.0, priority=2, sla_cfg=cfg) == pytest.approx(70.0)
    assert compute_deadline_s(10.0, 20.0, priority=0, sla_cfg=cfg) == pytest.approx(110.0)
    assert evaluate_sla([], sla_cfg=cfg).sla_violation_pct == 0.0


def test_resource_tracker_guards_against_over_allocation() -> None:
    servers, _ = _tiny_cluster()
    tracker = ResourceTracker(servers)
    tracker.allocate("A", cpu_cores=3.0, memory_gb=8.0, now_s=0.0)
    with pytest.raises(OverAllocationError):
        tracker.allocate("A", cpu_cores=2.0, memory_gb=4.0, now_s=0.0)

    # Memory over-allocation even when cores fit
    with pytest.raises(OverAllocationError):
        tracker.allocate("A", cpu_cores=1.0, memory_gb=9.0, now_s=0.0)

    # Buggy scheduler attempting double-allocation inside one batch is caught
    class GreedyBuggyScheduler:
        def select_allocations(self, pending_queue, tracker, now_s):
            return [(t, "A") for t in pending_queue]

    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=10.0, cpu_cores=3.0, memory_gb=4.0, priority=1),
        TaskSpec(1, 1, arrival_s=0.0, duration_s=10.0, cpu_cores=3.0, memory_gb=4.0, priority=1),
    ]
    with pytest.raises(OverAllocationError):
        DiscreteEventSimulator(servers).run(tasks, GreedyBuggyScheduler())


def test_unallocatable_task_lowers_allocation_success_rate() -> None:
    servers, carbon_df = _tiny_cluster()
    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=10.0, cpu_cores=2.0, memory_gb=4.0, priority=2),
        TaskSpec(2, 0, arrival_s=1.0, duration_s=10.0, cpu_cores=8.0, memory_gb=4.0, priority=2),
    ]
    result = DiscreteEventSimulator(servers).run(tasks, FirstFitScheduler())
    metrics = evaluate_simulation(result, carbon_df, month="2026-04")
    assert metrics.total_tasks == 2
    assert metrics.completed_tasks == 1
    assert metrics.failed_tasks == 1
    assert metrics.allocation_success_rate_pct == pytest.approx(50.0)


def test_power_and_carbon_unit_checks() -> None:
    assert server_power_watts(0.0, 43.5, 112.0) == pytest.approx(43.5)
    assert server_power_watts(1.0, 43.5, 112.0) == pytest.approx(112.0)
    assert server_power_watts(0.5, 100.0, 300.0) == pytest.approx(200.0)
    with pytest.raises(ValueError):
        server_power_watts(1.2, 100.0, 300.0)

    carbon_df = load_carbon_monthly()
    intensities = get_monthly_intensities(carbon_df, month="2026-04")
    assert set(intensities.keys()) == {"India", "Germany", "France"}
    with pytest.raises(KeyError):
        get_monthly_intensities(carbon_df, month="1900-01")


def test_end_to_end_real_sampled_workload_05_load() -> None:
    """Smoke/integration test running FirstFit on real 0.5 offered-load sample."""
    srv_df = load_servers()
    tasks_df = load_tasks_completed(
        servers_df=srv_df, unit_mode="reference_server", reference_server_id="S5"
    )
    carbon_df = load_carbon_monthly()

    sampled_df, _ = sample_jobs_for_offered_load(tasks_df, target_load=0.5, seed=42)
    servers = servers_from_dataframe(srv_df)
    tasks = tasks_from_dataframe(sampled_df)

    result = DiscreteEventSimulator(servers).run(tasks, FirstFitScheduler(strict_fifo=True))
    metrics = evaluate_simulation(result, carbon_df, month="2026-04")

    assert metrics.total_tasks == len(sampled_df)
    assert metrics.allocation_success_rate_pct == pytest.approx(100.0)
    assert metrics.total_energy_kwh > 0.0
    assert metrics.total_carbon_gco2 > 0.0
    assert 0.0 < metrics.mean_utilization < 1.0
    assert 0.0 <= metrics.sla_violation_pct <= 100.0
