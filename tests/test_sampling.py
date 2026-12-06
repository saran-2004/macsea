"""Tests for macsea.data.sampling (offered load and seeded whole-job sampling)."""

from __future__ import annotations

import pandas as pd
import pytest

from macsea.data.loaders import load_servers, load_tasks_completed
from macsea.data.sampling import (
    compute_offered_load,
    sample_jobs_for_offered_load,
    sample_nested_loads,
)


def test_compute_offered_load_exact_synthetic() -> None:
    df = pd.DataFrame(
        {
            "job_id": [1, 1, 2],
            "task_index": [0, 1, 0],
            "arrival_s": [0.0, 0.0, 100.0],
            "duration_s": [50.0, 50.0, 100.0],
            "cpu_cores": [8.0, 8.0, 8.0],
        }
    )
    # Work = 8*50 + 8*50 + 8*100 = 1600 core-s; span=100s; cluster=16 cores -> 1600/(16*100) = 1.0
    assert compute_offered_load(df, cluster_cpu_cores=16.0) == pytest.approx(1.0)


@pytest.mark.parametrize("target_load", [0.5, 0.7, 0.9])
def test_sample_jobs_for_offered_load_preserves_whole_jobs_and_timings(target_load: float) -> None:
    srv = load_servers()
    tasks = load_tasks_completed(
        servers_df=srv, unit_mode="reference_server", reference_server_id="S5"
    )
    sampled_a, report_a = sample_jobs_for_offered_load(tasks, target_load=target_load, seed=42)
    sampled_b, report_b = sample_jobs_for_offered_load(tasks, target_load=target_load, seed=42)

    assert report_a == report_b
    assert sampled_a.equals(sampled_b)
    assert abs(report_a.actual_offered_load - target_load) <= 0.02

    # Verify whole jobs (no split jobs) and unaltered arrivals/durations
    full_counts = tasks.groupby("job_id").size().to_dict()
    for jid, grp in sampled_a.groupby("job_id"):
        assert len(grp) == full_counts[jid]
        orig = tasks[tasks["job_id"] == jid].sort_values(["arrival_s", "task_index"]).reset_index(drop=True)
        sub = grp.sort_values(["arrival_s", "task_index"]).reset_index(drop=True)
        assert sub["arrival_s"].equals(orig["arrival_s"])
        assert sub["duration_s"].equals(orig["duration_s"])


@pytest.mark.parametrize("seed", [0, 1, 9])
def test_sample_nested_loads_strict_subset_property(seed: int) -> None:
    srv = load_servers()
    tasks = load_tasks_completed(
        servers_df=srv, unit_mode="reference_server", reference_server_id="S5"
    )
    nested = sample_nested_loads(tasks, target_loads=(0.5, 0.7, 0.9), seed=seed)

    jobs_05 = set(nested[0.5][0]["job_id"].unique())
    jobs_07 = set(nested[0.7][0]["job_id"].unique())
    jobs_09 = set(nested[0.9][0]["job_id"].unique())

    assert jobs_05 < jobs_07 < jobs_09
    for lv in (0.5, 0.7, 0.9):
        assert abs(nested[lv][1].actual_offered_load - lv) <= 0.02
