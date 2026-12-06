"""Tests for Phase 3 carbon-unaware baseline schedulers and queue policies."""

from __future__ import annotations

import pandas as pd
import pytest

from macsea.baselines import (
    DEFAULT_BASELINES,
    FirstFitScheduler,
    HEFTScheduler,
    MaxMinScheduler,
    MinMinScheduler,
    RoundRobinScheduler,
    build_scheduler,
)
from macsea.data.loaders import load_carbon_monthly, load_servers, load_tasks_completed
from macsea.data.sampling import sample_jobs_for_offered_load
from macsea.eval.metrics import evaluate_simulation
from macsea.sim.engine import DiscreteEventSimulator
from macsea.sim.models import ServerSpec, TaskSpec, servers_from_dataframe, tasks_from_dataframe


def _hetero_two_servers() -> list[ServerSpec]:
    return [
        ServerSpec(
            server_id="Fast",
            cpu_cores=4.0,
            memory_gb=16.0,
            region="India",
            idle_watts=50.0,
            peak_watts=150.0,
            speed_factor=2.0,
        ),
        ServerSpec(
            server_id="Slow",
            cpu_cores=4.0,
            memory_gb=16.0,
            region="France",
            idle_watts=50.0,
            peak_watts=150.0,
            speed_factor=1.0,
        ),
    ]


def test_minmin_and_maxmin_differ_on_hand_checked_case() -> None:
    servers = _hetero_two_servers()
    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=10.0, cpu_cores=4.0, memory_gb=4.0, priority=2),
        TaskSpec(2, 0, arrival_s=0.0, duration_s=100.0, cpu_cores=4.0, memory_gb=4.0, priority=2),
    ]

    min_res = DiscreteEventSimulator(servers).run(tasks, MinMinScheduler())
    max_res = DiscreteEventSimulator(servers).run(tasks, MaxMinScheduler())

    min_by_job = {r.job_id: r for r in min_res.tasks}
    max_by_job = {r.job_id: r for r in max_res.tasks}

    # MinMin puts short task on Fast (10/2 = 5s) and long task on Slow (100/1 = 100s)
    assert min_by_job[1].server_id == "Fast"
    assert min_by_job[1].finish_s == pytest.approx(5.0)
    assert min_by_job[2].server_id == "Slow"
    assert min_by_job[2].finish_s == pytest.approx(100.0)
    assert min_res.makespan_s == pytest.approx(100.0)

    # MaxMin puts long task on Fast (100/2 = 50s) and short task on Slow (10/1 = 10s)
    assert max_by_job[2].server_id == "Fast"
    assert max_by_job[2].finish_s == pytest.approx(50.0)
    assert max_by_job[1].server_id == "Slow"
    assert max_by_job[1].finish_s == pytest.approx(10.0)
    assert max_res.makespan_s == pytest.approx(50.0)


def test_heft_eft_prioritizes_longest_task_onto_fastest_server() -> None:
    servers = _hetero_two_servers()
    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=10.0, cpu_cores=4.0, memory_gb=4.0, priority=2),
        TaskSpec(2, 0, arrival_s=0.0, duration_s=100.0, cpu_cores=4.0, memory_gb=4.0, priority=2),
    ]
    res = DiscreteEventSimulator(servers).run(tasks, HEFTScheduler())
    by_job = {r.job_id: r for r in res.tasks}

    assert by_job[2].server_id == "Fast"
    assert by_job[2].exec_duration_s == pytest.approx(50.0)
    assert by_job[1].server_id == "Slow"
    assert by_job[1].exec_duration_s == pytest.approx(10.0)
    assert res.makespan_s == pytest.approx(50.0)


def test_round_robin_rotates_cursor_across_decision_points() -> None:
    servers = _hetero_two_servers()
    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=5.0, cpu_cores=2.0, memory_gb=4.0, priority=2),
        TaskSpec(2, 0, arrival_s=1.0, duration_s=5.0, cpu_cores=2.0, memory_gb=4.0, priority=2),
        TaskSpec(3, 0, arrival_s=10.0, duration_s=5.0, cpu_cores=2.0, memory_gb=4.0, priority=2),
    ]
    res = DiscreteEventSimulator(servers).run(tasks, RoundRobinScheduler())
    by_job = {r.job_id: r for r in res.tasks}
    assert [by_job[1].server_id, by_job[2].server_id, by_job[3].server_id] == [
        "Fast",
        "Slow",
        "Fast",
    ]


@pytest.mark.parametrize("sched_name", list(DEFAULT_BASELINES))
def test_queue_policy_non_blocking_backfill_vs_strict_fifo(sched_name: str) -> None:
    """Verify non-blocking backfill allows T2 to overtake blocked T1, while strict_fifo blocks."""
    servers = [
        ServerSpec("S1", cpu_cores=4.0, memory_gb=16.0, region="India", idle_watts=50.0, peak_watts=150.0)
    ]
    # T0 occupies 2 cores for [0, 10]. T1 (needs 4c) arrives at t=1 and must wait until t=10.
    # T2 (needs 2c) arrives at t=2 while T1 is blocked in queue.
    tasks = [
        TaskSpec(1, 0, arrival_s=0.0, duration_s=10.0, cpu_cores=2.0, memory_gb=4.0, priority=2),
        TaskSpec(2, 0, arrival_s=1.0, duration_s=10.0, cpu_cores=4.0, memory_gb=4.0, priority=2),
        TaskSpec(3, 0, arrival_s=2.0, duration_s=5.0, cpu_cores=2.0, memory_gb=4.0, priority=2),
    ]

    res_backfill = DiscreteEventSimulator(servers).run(
        tasks, build_scheduler(sched_name, queue_policy="non_blocking_fifo")
    )
    bf = {r.job_id: r for r in res_backfill.tasks}
    assert bf[3].start_s == pytest.approx(2.0)
    assert bf[3].finish_s == pytest.approx(7.0)
    assert bf[2].start_s == pytest.approx(10.0)

    res_strict = DiscreteEventSimulator(servers).run(
        tasks, build_scheduler(sched_name, queue_policy="strict_fifo")
    )
    st = {r.job_id: r for r in res_strict.tasks}
    assert st[2].start_s == pytest.approx(10.0)
    assert st[2].finish_s == pytest.approx(20.0)
    assert st[3].start_s == pytest.approx(20.0)
    assert st[3].finish_s == pytest.approx(25.0)


@pytest.mark.parametrize("sched_name", list(DEFAULT_BASELINES))
def test_baseline_determinism_same_seed(sched_name: str) -> None:
    srv_df = load_servers()
    tasks_df = load_tasks_completed(
        servers_df=srv_df, unit_mode="reference_server", reference_server_id="S5"
    )
    carbon_df = load_carbon_monthly()
    sampled, _ = sample_jobs_for_offered_load(tasks_df, target_load=0.5, seed=3)

    servers = servers_from_dataframe(srv_df)
    tasks = tasks_from_dataframe(sampled)

    res_a = DiscreteEventSimulator(servers).run(tasks, build_scheduler(sched_name))
    res_b = DiscreteEventSimulator(servers).run(tasks, build_scheduler(sched_name))
    m_a = evaluate_simulation(res_a, carbon_df, month="2026-04")
    m_b = evaluate_simulation(res_b, carbon_df, month="2026-04")

    assert m_a.total_energy_kwh == pytest.approx(m_b.total_energy_kwh)
    assert m_a.total_carbon_gco2 == pytest.approx(m_b.total_carbon_gco2)
    assert m_a.sla_violation_pct == pytest.approx(m_b.sla_violation_pct)
    assert m_a.makespan_s == pytest.approx(m_b.makespan_s)
    assert m_a.mean_completion_time_s == pytest.approx(m_b.mean_completion_time_s)
