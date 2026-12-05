"""Reproducible dataset preparation from raw Google trace and Ember monthly CSVs.

Generates:
1. ``data/tasks_completed.csv`` from ``data/google_trace/task_events.csv.gz``
2. ``data/carbon_monthly.csv`` from ``data/monthly_full_release_long_format.csv``

Existing input files (including ``data/processed_jobs.csv``) are never modified.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

TASK_EVENTS_COLUMNS: list[str] = [
    "timestamp",
    "missing_info",
    "job_id",
    "task_index",
    "machine_id",
    "event_type",
    "user",
    "scheduling_class",
    "priority",
    "cpu_request",
    "memory_request",
    "disk_request",
    "different_machine_constraint",
]

EVENT_SUBMIT = 0
EVENT_SCHEDULE = 1
EVENT_FINISH = 4

DEFAULT_CARBON_AREAS: tuple[str, ...] = ("India", "France", "Germany")
DEFAULT_START_MONTH = "2019-01"
DEFAULT_END_MONTH = "2026-04"


@dataclass(frozen=True)
class TaskExtractionReport:
    """Summary statistics and censoring counts from task_events extraction."""

    total_event_rows: int
    total_unique_jobs: int
    total_unique_tasks: int
    tasks_with_schedule_and_finish: int
    jobs_with_schedule_and_finish: int
    censored_tasks: int
    censored_jobs: int
    dropped_missing_submit: int
    dropped_nonpositive_or_nan_cpu: int
    dropped_nonpositive_or_nan_mem: int
    dropped_nonpositive_duration: int
    completed_tasks_written: int
    completed_jobs_written: int


def extract_completed_tasks(
    task_events_gz_path: Path | str,
    output_csv_path: Path | str | None = None,
) -> tuple[pd.DataFrame, TaskExtractionReport, pd.DataFrame]:
    """Extract task-level records with SCHEDULE and FINISH events.

    Rules:
    - Keep ``(job_id, task_index)`` pairs having both ``SCHEDULE`` (1) and ``FINISH`` (4).
    - If a task has multiple ``FINISH`` events, use the earliest ``FINISH`` timestamp.
    - ``duration_s = (finish_ts - last_schedule_before_finish_ts) / 1e6``.
    - ``arrival_s = first_submit_ts / 1e6`` (from earliest ``SUBMIT`` (0) event).
    - ``cpu_req``, ``mem_req``, ``priority`` come from that earliest ``SUBMIT`` event.
    - Drop tasks with ``cpu_req`` NaN or ``<= 0`` (and verify ``mem_req > 0``, ``duration_s > 0``).
    - Also return true distinct ``num_tasks`` per job across the trace without altering
      ``data/processed_jobs.csv``.
    """
    task_events_gz_path = Path(task_events_gz_path)
    with gzip.open(task_events_gz_path, "rt", encoding="utf-8") as fh:
        raw = pd.read_csv(fh, header=None, names=TASK_EVENTS_COLUMNS)

    total_event_rows = int(len(raw))
    total_unique_jobs = int(raw["job_id"].nunique())
    total_unique_tasks = int(raw.groupby(["job_id", "task_index"]).ngroups)

    true_job_task_counts = (
        raw.groupby("job_id", as_index=False)
        .agg(
            true_num_tasks=("task_index", "nunique"),
            event_row_count=("task_index", "size"),
        )
        .sort_values("job_id")
        .reset_index(drop=True)
    )

    sub = raw[raw["event_type"] == EVENT_SUBMIT].sort_values("timestamp")
    sch = raw[raw["event_type"] == EVENT_SCHEDULE].sort_values("timestamp")
    fin = raw[raw["event_type"] == EVENT_FINISH].sort_values("timestamp")

    first_sub = sub.groupby(["job_id", "task_index"], as_index=False).first()
    first_fin = fin.groupby(["job_id", "task_index"], as_index=False).first()

    sch_fin = sch.merge(
        first_fin[["job_id", "task_index", "timestamp"]],
        on=["job_id", "task_index"],
        suffixes=("_sch", "_fin"),
    )
    sch_before_fin = sch_fin[sch_fin["timestamp_sch"] < sch_fin["timestamp_fin"]]
    last_sch = (
        sch_before_fin.sort_values("timestamp_sch")
        .groupby(["job_id", "task_index"], as_index=False)
        .last()
    )

    tasks_with_sf = int(len(last_sch))
    jobs_with_sf = int(last_sch["job_id"].nunique())
    censored_tasks = total_unique_tasks - tasks_with_sf
    censored_jobs = total_unique_jobs - jobs_with_sf

    merged = last_sch[["job_id", "task_index", "timestamp_sch", "timestamp_fin"]].merge(
        first_sub[
            ["job_id", "task_index", "timestamp", "cpu_request", "memory_request", "priority"]
        ],
        on=["job_id", "task_index"],
        how="left",
    )

    missing_submit_mask = merged["timestamp"].isna()
    dropped_missing_submit = int(missing_submit_mask.sum())
    merged = merged[~missing_submit_mask].copy()

    bad_cpu_mask = merged["cpu_request"].isna() | (merged["cpu_request"] <= 0)
    dropped_bad_cpu = int(bad_cpu_mask.sum())
    merged = merged[~bad_cpu_mask].copy()

    bad_mem_mask = merged["memory_request"].isna() | (merged["memory_request"] <= 0)
    dropped_bad_mem = int(bad_mem_mask.sum())
    merged = merged[~bad_mem_mask].copy()

    merged["arrival_s"] = merged["timestamp"].astype(float) / 1_000_000.0
    merged["duration_s"] = (
        merged["timestamp_fin"].astype(float) - merged["timestamp_sch"].astype(float)
    ) / 1_000_000.0

    bad_dur_mask = merged["duration_s"] <= 0
    dropped_bad_dur = int(bad_dur_mask.sum())
    merged = merged[~bad_dur_mask].copy()

    completed = pd.DataFrame(
        {
            "job_id": merged["job_id"].astype("int64"),
            "task_index": merged["task_index"].astype("int64"),
            "arrival_s": merged["arrival_s"].astype("float64"),
            "duration_s": merged["duration_s"].astype("float64"),
            "cpu_req": merged["cpu_request"].astype("float64"),
            "mem_req": merged["memory_request"].astype("float64"),
            "priority": merged["priority"].astype("int64"),
        }
    )
    completed = completed.sort_values(["arrival_s", "job_id", "task_index"]).reset_index(drop=True)

    completed_job_counts = (
        completed.groupby("job_id", as_index=False)
        .agg(completed_num_tasks=("task_index", "nunique"))
    )
    true_job_task_counts = true_job_task_counts.merge(
        completed_job_counts, on="job_id", how="left"
    )
    true_job_task_counts["completed_num_tasks"] = (
        true_job_task_counts["completed_num_tasks"].fillna(0).astype("int64")
    )

    if output_csv_path is not None:
        out = Path(output_csv_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        completed.to_csv(out, index=False)

    report = TaskExtractionReport(
        total_event_rows=total_event_rows,
        total_unique_jobs=total_unique_jobs,
        total_unique_tasks=total_unique_tasks,
        tasks_with_schedule_and_finish=tasks_with_sf,
        jobs_with_schedule_and_finish=jobs_with_sf,
        censored_tasks=censored_tasks,
        censored_jobs=censored_jobs,
        dropped_missing_submit=dropped_missing_submit,
        dropped_nonpositive_or_nan_cpu=dropped_bad_cpu,
        dropped_nonpositive_or_nan_mem=dropped_bad_mem,
        dropped_nonpositive_duration=dropped_bad_dur,
        completed_tasks_written=int(len(completed)),
        completed_jobs_written=int(completed["job_id"].nunique()),
    )
    return completed, report, true_job_task_counts


def extract_monthly_carbon(
    ember_csv_path: Path | str,
    output_csv_path: Path | str | None = None,
    areas: Iterable[str] = DEFAULT_CARBON_AREAS,
    start_month: str = DEFAULT_START_MONTH,
    end_month: str = DEFAULT_END_MONTH,
) -> pd.DataFrame:
    """Extract monthly gCO2/kWh carbon intensity from the Ember long-format CSV.

    Strictly monthly granularity; never synthesizes or interpolates hourly values.
    """
    ember_csv_path = Path(ember_csv_path)
    area_list = list(areas)

    ember = pd.read_csv(
        ember_csv_path,
        usecols=["Area", "ISO 3 code", "Date", "Variable", "Unit", "Value"],
        low_memory=False,
    )
    filtered = ember[
        (ember["Area"].isin(area_list))
        & (ember["Variable"] == "CO2 intensity")
        & (ember["Unit"] == "gCO2/kWh")
    ].copy()

    parsed_dates = pd.to_datetime(filtered["Date"], format="%d/%m/%Y", errors="raise")
    filtered["year_month"] = parsed_dates.dt.strftime("%Y-%m")
    filtered["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    windowed = filtered[
        (filtered["year_month"] >= start_month) & (filtered["year_month"] <= end_month)
    ].copy()

    out_df = pd.DataFrame(
        {
            "area": windowed["Area"].astype(str),
            "iso3_code": windowed["ISO 3 code"].astype(str),
            "year_month": windowed["year_month"].astype(str),
            "date": windowed["date"].astype(str),
            "co2_intensity_gco2_kwh": windowed["Value"].astype("float64"),
            "unit": windowed["Unit"].astype(str),
        }
    )
    out_df = out_df.sort_values(["area", "year_month"]).reset_index(drop=True)

    if output_csv_path is not None:
        out = Path(output_csv_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out, index=False)

    return out_df


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    tasks_df, report, job_counts = extract_completed_tasks(
        root / "data" / "google_trace" / "task_events.csv.gz",
        root / "data" / "tasks_completed.csv",
    )
    carbon_df = extract_monthly_carbon(
        root / "data" / "monthly_full_release_long_format.csv",
        root / "data" / "carbon_monthly.csv",
    )
    print("Task extraction report:", report)
    print(
        "True num_tasks summary across all 4,895 jobs: "
        f"sum={int(job_counts['true_num_tasks'].sum())}, "
        f"min={int(job_counts['true_num_tasks'].min())}, "
        f"median={float(job_counts['true_num_tasks'].median())}, "
        f"max={int(job_counts['true_num_tasks'].max())}"
    )
    print(
        "Carbon monthly extracted:",
        len(carbon_df),
        "rows across",
        carbon_df["area"].value_counts().to_dict(),
    )
