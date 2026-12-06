"""Paired statistical comparison against a baseline scheduler."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

DEFAULT_PAIRED_METRICS: tuple[str, ...] = (
    "total_energy_kwh",
    "total_carbon_gco2",
    "sla_violation_pct",
    "mean_completion_time_s",
    "mean_utilization",
    "makespan_s",
    "allocation_success_rate_pct",
)

DEFAULT_PAIR_KEYS: tuple[str, ...] = (
    "load_level",
    "seed",
    "rotation_step",
    "carbon_month",
    "queue_policy",
    "heterogeneous_speed",
)


def paired_analysis_vs_baseline(
    runs_df: pd.DataFrame,
    baseline: str = "MinMin",
    metric_cols: tuple[str, ...] = DEFAULT_PAIRED_METRICS,
    pair_keys: tuple[str, ...] = DEFAULT_PAIR_KEYS,
) -> pd.DataFrame:
    """Compute per-seed paired differences (scheduler - baseline), 95% CI, and Wilcoxon p-value."""
    active_keys = [k for k in pair_keys if k in runs_df.columns]
    base_df = runs_df[runs_df["scheduler"] == baseline]
    if base_df.empty:
        raise ValueError(f"Baseline {baseline!r} not found in runs_df")

    other_schedulers = [s for s in runs_df["scheduler"].unique() if s != baseline]
    rows: list[dict[str, object]] = []

    for sched in other_schedulers:
        sched_df = runs_df[runs_df["scheduler"] == sched]
        merged = sched_df.merge(
            base_df,
            on=active_keys,
            suffixes=("_sched", "_base"),
        )
        if merged.empty:
            continue

        for load_lv, grp in merged.groupby("load_level", sort=True):
            n = len(grp)
            t_crit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
            for metric in metric_cols:
                vals_s = grp[f"{metric}_sched"].astype(float).to_numpy()
                vals_b = grp[f"{metric}_base"].astype(float).to_numpy()
                diffs = vals_s - vals_b

                diff_mean = float(np.mean(diffs))
                diff_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
                diff_ci95 = t_crit * diff_std / math.sqrt(n) if n > 1 else 0.0

                base_mean = float(np.mean(vals_b))
                pct_diff = (diff_mean / base_mean * 100.0) if abs(base_mean) > 1e-12 else 0.0

                if n < 1 or np.allclose(diffs, 0.0, atol=1e-12):
                    p_val = 1.0
                else:
                    res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
                    p_val = float(res.pvalue)

                rows.append(
                    {
                        "scheduler": sched,
                        "baseline": baseline,
                        "load_level": float(load_lv),
                        "metric": metric,
                        "n_pairs": n,
                        "diff_mean": diff_mean,
                        "diff_ci95": diff_ci95,
                        "pct_diff_vs_base": pct_diff,
                        "wilcoxon_p": p_val,
                    }
                )

    return pd.DataFrame(rows)
