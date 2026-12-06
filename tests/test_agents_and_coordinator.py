"""Unit and integration tests for MACSEA agents, coordinator, ablations, and decision log."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from macsea.agents import (
    CarbonReductionAgent,
    ClusterState,
    DynamicResourceAllocationAgent,
    EnergyOptimizationAgent,
    LatencyManagementAgent,
    WorkloadPlanningAgent,
)
from macsea.coordinator import MACSEACoordinator
from macsea.data.loaders import load_carbon_monthly, load_servers, load_tasks_completed
from macsea.data.sampling import sample_jobs_for_offered_load
from macsea.eval.metrics import evaluate_simulation
from macsea.eval.sla import SlaConfig
from macsea.sim.engine import DiscreteEventSimulator
from macsea.sim.models import ServerSpec, TaskSpec, servers_from_dataframe, tasks_from_dataframe
from macsea.sim.resources import ResourceTracker


def _two_server_setup() -> tuple[list[ServerSpec], pd.DataFrame, dict[str, float]]:
    # S_IN: 8 cores, 32 GB, India (700 gCO2/kWh), idle=100W, peak=300W, speed=1.0
    # S_FR: 8 cores, 32 GB, France (50 gCO2/kWh), idle=50W, peak=150W, speed=2.0
    servers = [
        ServerSpec("S_IN", cpu_cores=8.0, memory_gb=32.0, region="India", idle_watts=100.0, peak_watts=300.0, speed_factor=1.0),
        ServerSpec("S_FR", cpu_cores=8.0, memory_gb=32.0, region="France", idle_watts=50.0, peak_watts=150.0, speed_factor=2.0),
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
    return servers, carbon_df, {"India": 700.0, "France": 50.0}


def test_wpa_classifies_tasks_and_never_scores_servers() -> None:
    wpa = WorkloadPlanningAgent(small_max_cores=2.0, medium_max_cores=8.0, short_max_s=400.0)
    assert not hasattr(wpa, "score")

    p_ss = wpa.classify(TaskSpec(1, 0, 0.0, 100.0, 1.0, 2.0, 2))
    assert (p_ss.cpu_class, p_ss.duration_class, p_ss.profile_name) == ("small", "short", "short_small")

    p_lm = wpa.classify(TaskSpec(1, 1, 0.0, 500.0, 4.0, 8.0, 2))
    assert (p_lm.cpu_class, p_lm.duration_class, p_lm.profile_name) == ("medium", "long", "long_medium")

    p_ll = wpa.classify(TaskSpec(1, 2, 0.0, 800.0, 16.0, 16.0, 9))
    assert (p_ll.cpu_class, p_ll.duration_class, p_ll.profile_name) == ("large", "long", "long_large")


def test_draa_feasibility_and_exact_headroom_two_servers() -> None:
    servers, _, intensities = _two_server_setup()
    tracker = ResourceTracker(servers)
    # Use 6 cores, 16 GB on S_IN so only 2 cores, 16 GB remain on S_IN; S_FR is empty (8c, 32GB).
    tracker.allocate("S_IN", cpu_cores=6.0, memory_gb=16.0, now_s=0.0)
    state = ClusterState(
        now=0.0,
        tracker=tracker,
        carbon_intensities=intensities,
        carbon_month="2026-04",
        sla_config=SlaConfig(),
    )
    draa = DynamicResourceAllocationAgent()

    # Task needs 2 cores, 8 GB -> fits both; S_IN rem=(0/8, 8/32)->0.125; S_FR rem=(6/8, 24/32)->0.75
    t_fit_both = TaskSpec(1, 0, 0.0, 100.0, 2.0, 8.0, 2)
    out1 = draa.score(t_fit_both, servers, state)
    assert out1.scores["S_IN"] == pytest.approx(0.125)
    assert out1.scores["S_FR"] == pytest.approx(0.75)

    # Task needs 4 cores -> S_IN infeasible and excluded from returned scores
    t_only_fr = TaskSpec(1, 1, 0.0, 100.0, 4.0, 8.0, 2)
    out2 = draa.score(t_only_fr, servers, state)
    assert "S_IN" not in out2.scores
    assert out2.scores["S_FR"] == pytest.approx(0.5 * (4.0 / 8.0 + 24.0 / 32.0))


def test_eoa_and_cera_on_hand_computed_two_servers() -> None:
    servers, _, intensities = _two_server_setup()
    tracker = ResourceTracker(servers)
    state = ClusterState(
        now=0.0,
        tracker=tracker,
        carbon_intensities=intensities,
        carbon_month="2026-04",
        sla_config=SlaConfig(),
        cluster_horizon_s=1000.0,  # large horizon so makespan extension = 0 for both
    )
    task = TaskSpec(1, 0, 0.0, 100.0, 4.0, 8.0, 2)

    # S_IN: (300-100)*(4/8)*(100/1) = 10,000 J
    # S_FR: (150-50)*(4/8)*(100/2)  = 2,500 J
    eoa_out = EnergyOptimizationAgent().score(task, servers, state)
    assert eoa_out.scores["S_FR"] == pytest.approx(1.0)
    assert eoa_out.scores["S_IN"] == pytest.approx(0.0)

    # Carbon: S_IN = 10,000 J * 700, S_FR = 2,500 J * 50 -> S_FR is 1.0, S_IN is 0.0
    cera_out = CarbonReductionAgent().score(task, servers, state)
    assert cera_out.scores["S_FR"] == pytest.approx(1.0)
    assert cera_out.scores["S_IN"] == pytest.approx(0.0)


def test_lma_deadline_scoring_and_zero_on_miss() -> None:
    servers, _, intensities = _two_server_setup()
    tracker = ResourceTracker(servers)
    # Task arrives at t=0, duration=100, priority=9 (k=2 -> deadline=200).
    # Evaluated at now=120:
    # - On S_IN (speed=1.0): pred_finish = 120 + 100 = 220 > 200 -> MISS -> score 0.0
    # - On S_FR (speed=2.0): pred_finish = 120 + 50 = 170 <= 200 -> SAFE (slack=30) -> score > 0
    state = ClusterState(
        now=120.0,
        tracker=tracker,
        carbon_intensities=intensities,
        carbon_month="2026-04",
        sla_config=SlaConfig(k_high=2.0, k_medium=3.0, k_low=5.0),
    )
    task = TaskSpec(1, 0, arrival_s=0.0, duration_s=100.0, cpu_cores=2.0, memory_gb=4.0, priority=9)
    lma_out = LatencyManagementAgent().score(task, servers, state)

    assert lma_out.scores["S_IN"] == 0.0
    assert lma_out.scores["S_FR"] == pytest.approx(0.05 + 0.95 * (30.0 / 200.0))


def test_coordinator_lma_veto_overrides_carbon_preference(tmp_path: Path) -> None:
    """Even with CERA=0.99, LMA hard veto must pick deadline-safe dirty server over late clean server."""
    # DirtyFast finishes in 50s (deadline safe); CleanSlow finishes in 200s (misses deadline)
    servers = [
        ServerSpec("DirtyFast", cpu_cores=8.0, memory_gb=32.0, region="India", idle_watts=100.0, peak_watts=300.0, speed_factor=2.0),
        ServerSpec("CleanSlow", cpu_cores=8.0, memory_gb=32.0, region="France", idle_watts=20.0, peak_watts=40.0, speed_factor=0.5),
    ]
    carbon_df = pd.DataFrame(
        {
            "area": ["India", "France"],
            "iso3_code": ["IND", "FRA"],
            "year_month": ["2026-04", "2026-04"],
            "date": ["2026-04-01", "2026-04-01"],
            "co2_intensity_gco2_kwh": [700.0, 20.0],
            "unit": ["gCO2/kWh", "gCO2/kWh"],
        }
    )
    log_path = tmp_path / "decisions.jsonl"
    coord = MACSEACoordinator(
        carbon_df=carbon_df,
        carbon_month="2026-04",
        sla_config=SlaConfig(k_high=2.0, k_medium=3.0, k_low=5.0),
        base_weights={"DRAA": 0.01, "EOA": 0.01, "CERA": 0.97, "LMA": 0.01},
        disabled_agents={"WPA"},
        decision_log_path=log_path,
    )
    # Arrived at 0, evaluated at 110 -> deadline=200. DirtyFast finishes at 160 (safe); CleanSlow at 310 (miss!)
    tasks = [TaskSpec(1, 0, arrival_s=0.0, duration_s=100.0, cpu_cores=2.0, memory_gb=4.0, priority=9)]
    tracker = ResourceTracker(servers, sim_start_s=0.0)
    decisions = coord.schedule(tasks, tracker, now=110.0)

    assert len(decisions) == 1
    assert decisions[0][1] == "DirtyFast"

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["task_id"] == "1:0"
    assert rec["lma_veto_applied"] is True
    assert rec["chosen_server"] == "DirtyFast"
    assert rec["runner_up"] is None
    assert set(rec["agent_scores"].keys()) == {"DRAA", "EOA", "CERA", "LMA"}
    assert set(rec["agent_reasons"].keys()) == {"WPA", "DRAA", "EOA", "CERA", "LMA"}


@pytest.mark.parametrize("disabled", ["WPA", "DRAA", "EOA", "CERA", "LMA"])
def test_ablation_zeroes_disabled_agent_and_renormalizes_weights(tmp_path: Path, disabled: str) -> None:
    servers, carbon_df, _ = _two_server_setup()
    log_path = tmp_path / f"ablate_{disabled}.jsonl"
    coord = MACSEACoordinator(
        carbon_df=carbon_df,
        carbon_month="2026-04",
        disabled_agents={disabled},
        decision_log_path=log_path,
    )
    tasks = [TaskSpec(1, 0, arrival_s=0.0, duration_s=100.0, cpu_cores=2.0, memory_gb=4.0, priority=2)]
    res = DiscreteEventSimulator(servers).run(tasks, coord)
    assert res.completed_tasks == 1

    rec = json.loads(log_path.read_text(encoding="utf-8").strip())
    weights = rec["weights"]
    assert sum(weights.values()) == pytest.approx(1.0)
    if disabled != "WPA":
        assert weights[disabled] == 0.0
    else:
        assert rec["wpa_profile"] == "disabled"


def test_macsea_tie_breaks_by_server_id_and_is_deterministic(tmp_path: Path) -> None:
    servers = [
        ServerSpec("S2", cpu_cores=8.0, memory_gb=32.0, region="France", idle_watts=50.0, peak_watts=150.0, speed_factor=1.0),
        ServerSpec("S1", cpu_cores=8.0, memory_gb=32.0, region="France", idle_watts=50.0, peak_watts=150.0, speed_factor=1.0),
    ]
    carbon_df = pd.DataFrame(
        {
            "area": ["France"],
            "iso3_code": ["FRA"],
            "year_month": ["2026-04"],
            "date": ["2026-04-01"],
            "co2_intensity_gco2_kwh": [24.11],
            "unit": ["gCO2/kWh"],
        }
    )
    coord = MACSEACoordinator(carbon_df=carbon_df, carbon_month="2026-04", decision_log_path=tmp_path / "tie.jsonl")
    t = TaskSpec(1, 0, arrival_s=0.0, duration_s=50.0, cpu_cores=2.0, memory_gb=4.0, priority=2)
    decisions = coord.schedule([t], ResourceTracker(servers), now=0.0)
    assert decisions[0][1] == "S1"

    # Real trace determinism test (seed 3, load 0.5)
    srv_df = load_servers()
    tasks_df = load_tasks_completed(servers_df=srv_df, unit_mode="reference_server", reference_server_id="S5")
    real_carbon = load_carbon_monthly()
    sampled, _ = sample_jobs_for_offered_load(tasks_df, target_load=0.5, seed=3)

    s_specs = servers_from_dataframe(srv_df)
    t_specs = tasks_from_dataframe(sampled)

    log_a = tmp_path / "run_a.jsonl"
    log_b = tmp_path / "run_b.jsonl"
    res_a = DiscreteEventSimulator(s_specs).run(
        t_specs, MACSEACoordinator(carbon_df=real_carbon, decision_log_path=log_a)
    )
    res_b = DiscreteEventSimulator(s_specs).run(
        t_specs, MACSEACoordinator(carbon_df=real_carbon, decision_log_path=log_b)
    )
    m_a = evaluate_simulation(res_a, real_carbon, month="2026-04")
    m_b = evaluate_simulation(res_b, real_carbon, month="2026-04")

    assert m_a.total_energy_kwh == pytest.approx(m_b.total_energy_kwh)
    assert m_a.total_carbon_gco2 == pytest.approx(m_b.total_carbon_gco2)
    assert m_a.sla_violation_pct == pytest.approx(m_b.sla_violation_pct)
    assert log_a.read_text(encoding="utf-8") == log_b.read_text(encoding="utf-8")
