"""Tests for paired statistical analysis vs MinMin."""

from __future__ import annotations

import pandas as pd
import pytest

from macsea.eval.stats import paired_analysis_vs_baseline


def test_paired_analysis_vs_minmin_computes_diffs_ci_and_wilcoxon() -> None:
    rows = []
    for seed in range(6):
        rows.append(
            {
                "scheduler": "MinMin",
                "load_level": 0.5,
                "seed": seed,
                "total_energy_kwh": 2.0 + 0.05 * seed,
                "total_carbon_gco2": 500.0 + 5.0 * seed,
                "sla_violation_pct": 30.0 + seed,
                "mean_completion_time_s": 800.0,
                "mean_utilization": 0.50,
                "makespan_s": 6000.0,
                "allocation_success_rate_pct": 100.0,
            }
        )
        rows.append(
            {
                "scheduler": "MACSEA",
                "load_level": 0.5,
                "seed": seed,
                "total_energy_kwh": 1.8 + 0.05 * seed,
                "total_carbon_gco2": 300.0 + 5.0 * seed,
                "sla_violation_pct": 25.0 + seed,
                "mean_completion_time_s": 750.0,
                "mean_utilization": 0.50,
                "makespan_s": 5800.0,
                "allocation_success_rate_pct": 100.0,
            }
        )

    df = pd.DataFrame(rows)
    paired = paired_analysis_vs_baseline(df, baseline="MinMin")
    assert set(paired["scheduler"]) == {"MACSEA"}

    carb = paired[paired["metric"] == "total_carbon_gco2"].iloc[0]
    assert carb["n_pairs"] == 6
    assert carb["diff_mean"] == pytest.approx(-200.0)
    assert carb["diff_ci95"] == pytest.approx(0.0)
    assert carb["wilcoxon_p"] < 0.05

    alloc = paired[paired["metric"] == "allocation_success_rate_pct"].iloc[0]
    assert alloc["diff_mean"] == pytest.approx(0.0)
    assert alloc["wilcoxon_p"] == pytest.approx(1.0)
