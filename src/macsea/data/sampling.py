"""Seeded nested whole-job workload sampling to hit target offered load levels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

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


def _prepare_job_work(
    tasks_df: pd.DataFrame,
    reference_cpu_cores: float,
) -> pd.DataFrame:
    cpu_cores = (
        tasks_df["cpu_cores"].astype(float)
        if "cpu_cores" in tasks_df.columns
        else tasks_df["cpu_req"].astype(float) * float(reference_cpu_cores)
    )
    work_series = cpu_cores * tasks_df["duration_s"].astype(float)
    return (
        pd.DataFrame({"job_id": tasks_df["job_id"], "core_s": work_series})
        .groupby("job_id", as_index=False)["core_s"]
        .sum()
        .sort_values("job_id")
        .reset_index(drop=True)
    )


def sample_nested_loads(
    tasks_df: pd.DataFrame,
    target_loads: Iterable[float] = (0.5, 0.7, 0.9),
    seed: int = 42,
    cluster_cpu_cores: float = 160.0,
    reference_cpu_cores: float = 64.0,
    trace_span_s: float | None = None,
    tolerance: float = 0.02,
) -> dict[float, tuple[pd.DataFrame, SampledWorkloadReport]]:
    """Sample nested whole-job workloads (e.g. ``0.5 ⊂ 0.7 ⊂ 0.9``) for one seed.

    Fixes a single seeded permutation of ``job_id``s and incrementally adds whole jobs
    without replacement across increasing target loads so every smaller load level is a
    strict subset of larger load levels while preserving original ``arrival_s`` and
    ``duration_s``.
    """
    levels = sorted(float(x) for x in target_loads)
    if not levels:
        raise ValueError("target_loads must be non-empty")
    if any(lv <= 0 for lv in levels):
        raise ValueError(f"All target_loads must be > 0, got {levels}")
    if tasks_df.empty:
        raise ValueError("Cannot sample from empty tasks_df")

    span = (
        float(trace_span_s)
        if trace_span_s is not None
        else float(tasks_df["arrival_s"].max() - tasks_df["arrival_s"].min())
    )
    if span <= 0:
        raise ValueError(f"trace_span_s must be > 0, got {span}")

    job_work_df = _prepare_job_work(tasks_df, reference_cpu_cores)
    total_available_work = float(job_work_df["core_s"].sum())
    max_target_work = levels[-1] * float(cluster_cpu_cores) * span
    if max_target_work > total_available_work:
        raise ValueError(
            f"Max target work {max_target_work:.2f} core-s exceeds available {total_available_work:.2f}"
        )

    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(len(job_work_df))
    shuffled_jobs = job_work_df.iloc[perm_idx]
    shuffled_pairs = list(
        zip(shuffled_jobs["job_id"].astype(int).tolist(), shuffled_jobs["core_s"].astype(float).tolist())
    )

    selected_set: set[int] = set()
    acc_work = 0.0
    results: dict[float, tuple[pd.DataFrame, SampledWorkloadReport]] = {}

    for target_load in levels:
        target_work = target_load * float(cluster_cpu_cores) * span
        max_work = target_work * (1.0 + float(tolerance))

        skipped_pairs: list[tuple[int, float]] = []
        for jid, w in shuffled_pairs:
            if jid in selected_set:
                continue
            if acc_work + w <= target_work:
                selected_set.add(jid)
                acc_work += w
            else:
                skipped_pairs.append((jid, w))

        if acc_work < target_work and skipped_pairs:
            for jid, w in skipped_pairs:
                if jid in selected_set:
                    continue
                if acc_work + w <= max_work:
                    selected_set.add(jid)
                    acc_work += w
                    if acc_work >= target_work:
                        break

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
            target_offered_load=target_load,
            actual_offered_load=actual_load,
            sample_span_offered_load=sample_span_load,
            seed=int(seed),
            n_jobs=int(sampled_df["job_id"].nunique()),
            n_tasks=int(len(sampled_df)),
            total_core_seconds=acc_work,
            reference_trace_span_s=span,
            sample_arrival_span_s=sample_span,
        )
        results[target_load] = (sampled_df, report)

    return results


def sample_jobs_for_offered_load(
    tasks_df: pd.DataFrame,
    target_load: float,
    seed: int = 42,
    cluster_cpu_cores: float = 160.0,
    reference_cpu_cores: float = 64.0,
    trace_span_s: float | None = None,
    tolerance: float = 0.02,
    nested_levels: Iterable[float] | None = None,
) -> tuple[pd.DataFrame, SampledWorkloadReport]:
    """Sample whole jobs for a single ``target_load``.

    If ``nested_levels`` is provided (or ``target_load`` is in ``{0.5, 0.7, 0.9}`` and the
    trace supports up to ``0.9``), builds nested prefixes so ``0.5 ⊂ 0.7 ⊂ 0.9`` holds
    even across standalone calls for the same seed.
    """
    t = float(target_load)
    if nested_levels is not None:
        levels = tuple(sorted(set(float(x) for x in nested_levels) | {t}))
    elif t in (0.5, 0.7, 0.9):
        levels = tuple(x for x in (0.5, 0.7, 0.9) if x <= t)
    else:
        levels = (t,)

    nested = sample_nested_loads(
        tasks_df=tasks_df,
        target_loads=levels,
        seed=seed,
        cluster_cpu_cores=cluster_cpu_cores,
        reference_cpu_cores=reference_cpu_cores,
        trace_span_s=trace_span_s,
        tolerance=tolerance,
    )
    return nested[t]
