"""Seeded whole-job workload sampling to hit target offered load levels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SampledWorkloadReport:
    """Summary of a whole-job sample targeting a desired cluster offered load."""

    target_offered_load: float
    actual_offered_load: float
    sample_span_offered_load: float
    seed: int
    n_jobs: int
    n_tasks: int
    total_core_seconds: float
    reference_trace_span_s: float
    sample_arrival_span_s: float


def compute_offered_load(
    tasks_df: pd.DataFrame,
    cluster_cpu_cores: float = 160.0,
    reference_cpu_cores: float = 64.0,
    trace_span_s: float | None = None,
) -> float:
    """Compute offered CPU load = sum(cpu_req_cores * duration_s) / (cluster_cores * span_s)."""
    if cluster_cpu_cores <= 0:
        raise ValueError(f"cluster_cpu_cores must be > 0, got {cluster_cpu_cores}")
    if tasks_df.empty:
        return 0.0

    cpu_cores = (
        tasks_df["cpu_cores"].astype(float)
        if "cpu_cores" in tasks_df.columns
        else tasks_df["cpu_req"].astype(float) * float(reference_cpu_cores)
    )
    span = (
        float(trace_span_s)
        if trace_span_s is not None
        else float(tasks_df["arrival_s"].max() - tasks_df["arrival_s"].min())
    )
    if span <= 0:
        raise ValueError(f"trace_span_s must be > 0, got {span}")

    total_work = float((cpu_cores * tasks_df["duration_s"].astype(float)).sum())
    return total_work / (float(cluster_cpu_cores) * span)


def sample_jobs_for_offered_load(
    tasks_df: pd.DataFrame,
    target_load: float,
    seed: int = 42,
    cluster_cpu_cores: float = 160.0,
    reference_cpu_cores: float = 64.0,
    trace_span_s: float | None = None,
    tolerance: float = 0.02,
) -> tuple[pd.DataFrame, SampledWorkloadReport]:
    """Sample whole jobs (without splitting tasks or altering arrivals/durations)
    to achieve ``target_load`` of ``cluster_cpu_cores * trace_span_s``.
    """
    if target_load <= 0:
        raise ValueError(f"target_load must be > 0, got {target_load}")
    if tasks_df.empty:
        raise ValueError("Cannot sample from empty tasks_df")

    span = (
        float(trace_span_s)
        if trace_span_s is not None
        else float(tasks_df["arrival_s"].max() - tasks_df["arrival_s"].min())
    )
    if span <= 0:
        raise ValueError(f"trace_span_s must be > 0, got {span}")

    cpu_cores = (
        tasks_df["cpu_cores"].astype(float)
        if "cpu_cores" in tasks_df.columns
        else tasks_df["cpu_req"].astype(float) * float(reference_cpu_cores)
    )
    work_series = cpu_cores * tasks_df["duration_s"].astype(float)
    job_work_df = (
        pd.DataFrame({"job_id": tasks_df["job_id"], "core_s": work_series})
        .groupby("job_id", as_index=False)["core_s"]
        .sum()
        .sort_values("job_id")
        .reset_index(drop=True)
    )

    target_work = float(target_load) * float(cluster_cpu_cores) * span
    max_work = target_work * (1.0 + float(tolerance))
    total_available_work = float(job_work_df["core_s"].sum())
    if target_work > total_available_work:
        raise ValueError(
            f"Target work {target_work:.2f} core-s exceeds available {total_available_work:.2f}"
        )

    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(len(job_work_df))
    shuffled_jobs = job_work_df.iloc[perm_idx].reset_index(drop=True)

    selected_job_ids: list[int] = []
    acc_work = 0.0

    # Pass 1: greedy in seeded random order without exceeding target_work
    remaining_indices: list[int] = []
    for idx, row in shuffled_jobs.iterrows():
        w = float(row["core_s"])
        if acc_work + w <= target_work:
            selected_job_ids.append(int(row["job_id"]))
            acc_work += w
        else:
            remaining_indices.append(idx)

    # Pass 2: if still under target_work, pick remaining jobs that keep within max_work
    if acc_work < target_work and remaining_indices:
        for idx in remaining_indices:
            row = shuffled_jobs.iloc[idx]
            w = float(row["core_s"])
            if acc_work + w <= max_work:
                selected_job_ids.append(int(row["job_id"]))
                acc_work += w
                if acc_work >= target_work:
                    break

    selected_set = set(selected_job_ids)
    sampled_df = (
        tasks_df[tasks_df["job_id"].isin(selected_set)]
        .sort_values(["arrival_s", "job_id", "task_index"])
        .reset_index(drop=True)
    )
    sampled_df.attrs = dict(tasks_df.attrs)

    actual_load = compute_offered_load(
        sampled_df,
        cluster_cpu_cores=cluster_cpu_cores,
        reference_cpu_cores=reference_cpu_cores,
        trace_span_s=span,
    )
    sample_span = float(sampled_df["arrival_s"].max() - sampled_df["arrival_s"].min())
    sample_span_load = (
        compute_offered_load(
            sampled_df,
            cluster_cpu_cores=cluster_cpu_cores,
            reference_cpu_cores=reference_cpu_cores,
            trace_span_s=sample_span,
        )
        if sample_span > 0
        else actual_load
    )

    report = SampledWorkloadReport(
        target_offered_load=float(target_load),
        actual_offered_load=actual_load,
        sample_span_offered_load=sample_span_load,
        seed=int(seed),
        n_jobs=int(sampled_df["job_id"].nunique()),
        n_tasks=int(len(sampled_df)),
        total_core_seconds=acc_work,
        reference_trace_span_s=span,
        sample_arrival_span_s=sample_span,
    )
    return sampled_df, report
