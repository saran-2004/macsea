"""Tests for macsea.data.prepare (task_events and Ember monthly extraction)."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

from macsea.data.prepare import extract_completed_tasks, extract_monthly_carbon


def _write_gz_events(path: Path, rows: list[list[object]]) -> None:
    lines = [",".join("" if v is None else str(v) for v in r) for r in rows]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def test_extract_completed_tasks_rules_and_censoring(tmp_path: Path) -> None:
    gz_path = tmp_path / "task_events.csv.gz"
    out_csv = tmp_path / "tasks_completed.csv"

    # Columns: t, missing, job_id, task_idx, machine, ev, user, sc, prio, cpu, mem, disk, diff
    rows = [
        # Job 100, task 0: SUBMIT at 1s, SCHEDULE at 2s, rescheduled SCHEDULE at 5s, FINISH at 15s -> dur=10s
        [1_000_000, None, 100, 0, None, 0, "u1", 1, 9, 0.125, 0.05, 0.01, 0],
        [2_000_000, None, 100, 0, 1, 1, "u1", 1, 9, 0.125, 0.05, 0.01, 0],
        [5_000_000, None, 100, 0, 2, 1, "u1", 1, 9, 0.125, 0.05, 0.01, 0],
        [15_000_000, None, 100, 0, 2, 4, "u1", 1, 9, 0.125, 0.05, 0.01, 0],
        # Job 100, task 1: zero cpu_request -> dropped
        [1_500_000, None, 100, 1, None, 0, "u1", 1, 2, 0.0, 0.05, 0.01, 0],
        [2_500_000, None, 100, 1, 1, 1, "u1", 1, 2, 0.0, 0.05, 0.01, 0],
        [8_500_000, None, 100, 1, 1, 4, "u1", 1, 2, 0.0, 0.05, 0.01, 0],
        # Job 100, task 2: NaN cpu_request -> dropped
        [1_600_000, None, 100, 2, None, 0, "u1", 1, 2, None, 0.05, 0.01, 0],
        [2_600_000, None, 100, 2, 1, 1, "u1", 1, 2, None, 0.05, 0.01, 0],
        [9_600_000, None, 100, 2, 1, 4, "u1", 1, 2, None, 0.05, 0.01, 0],
        # Job 200, task 0: censored (SUBMIT + SCHEDULE only, no FINISH)
        [3_000_000, None, 200, 0, None, 0, "u2", 0, 1, 0.25, 0.10, 0.01, 0],
        [4_000_000, None, 200, 0, 3, 1, "u2", 0, 1, 0.25, 0.10, 0.01, 0],
    ]
    _write_gz_events(gz_path, rows)

    completed, report, true_counts = extract_completed_tasks(gz_path, out_csv)

    assert out_csv.exists()
    assert report.total_unique_jobs == 2
    assert report.total_unique_tasks == 4
    assert report.tasks_with_schedule_and_finish == 3
    assert report.censored_tasks == 1
    assert report.censored_jobs == 1
    assert report.dropped_nonpositive_or_nan_cpu == 2
    assert report.completed_tasks_written == 1
    assert report.completed_jobs_written == 1

    assert list(completed.columns) == [
        "job_id",
        "task_index",
        "arrival_s",
        "duration_s",
        "cpu_req",
        "mem_req",
        "priority",
    ]
    row = completed.iloc[0]
    assert row["job_id"] == 100
    assert row["task_index"] == 0
    assert row["arrival_s"] == 1.0
    assert row["duration_s"] == 10.0  # 15s - 5s (last SCHEDULE before FINISH)
    assert row["cpu_req"] == 0.125
    assert row["mem_req"] == 0.05
    assert row["priority"] == 9

    tc_map = dict(zip(true_counts["job_id"], true_counts["true_num_tasks"]))
    assert tc_map == {100: 3, 200: 1}


def test_extract_monthly_carbon_filters_window_and_regions(tmp_path: Path) -> None:
    ember_csv = tmp_path / "ember.csv"
    out_csv = tmp_path / "carbon_monthly.csv"

    df = pd.DataFrame(
        [
            {"Area": "India", "ISO 3 code": "IND", "Date": "01/12/2018", "Variable": "CO2 intensity", "Unit": "gCO2/kWh", "Value": 740.0},
            {"Area": "India", "ISO 3 code": "IND", "Date": "01/01/2019", "Variable": "CO2 intensity", "Unit": "gCO2/kWh", "Value": 749.16},
            {"Area": "France", "ISO 3 code": "FRA", "Date": "01/01/2019", "Variable": "CO2 intensity", "Unit": "gCO2/kWh", "Value": 77.2},
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "01/04/2026", "Variable": "CO2 intensity", "Unit": "gCO2/kWh", "Value": 310.5},
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "01/05/2026", "Variable": "CO2 intensity", "Unit": "gCO2/kWh", "Value": 295.0},
            {"Area": "Norway", "ISO 3 code": "NOR", "Date": "01/01/2019", "Variable": "CO2 intensity", "Unit": "gCO2/kWh", "Value": 30.0},
            {"Area": "India", "ISO 3 code": "IND", "Date": "01/01/2019", "Variable": "Demand", "Unit": "TWh", "Value": 100.0},
        ]
    )
    df.to_csv(ember_csv, index=False)

    out = extract_monthly_carbon(ember_csv, out_csv)
    assert out_csv.exists()
    assert len(out) == 3
    assert set(out["area"]) == {"India", "France", "Germany"}
    assert (out["year_month"] >= "2019-01").all()
    assert (out["year_month"] <= "2026-04").all()
    assert (out["unit"] == "gCO2/kWh").all()
