"""Tests for macsea.eval.runner and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from macsea.eval.runner import main, run_experiments, summarize_ci


def test_runner_saves_metadata_and_is_deterministic(tmp_path: Path) -> None:
    out_a = tmp_path / "runs_a.csv"
    out_b = tmp_path / "runs_b.csv"

    df_a = run_experiments(
        schedulers=["FirstFit", "MinMin"],
        loads=[0.5],
        seeds=[0, 1],
        rotation_steps=[0, 1],
        output_csv_path=out_a,
    )
    df_b = run_experiments(
        schedulers=["FirstFit", "MinMin"],
        loads=[0.5],
        seeds=[0, 1],
        rotation_steps=[0, 1],
        output_csv_path=out_b,
    )

    assert out_a.exists()
    loaded = pd.read_csv(out_a)
    assert len(loaded) == 2 * 1 * 2 * 2  # 8 runs
    for col in (
        "scheduler",
        "load_level",
        "seed",
        "rotation_step",
        "region_assignment",
        "carbon_month",
        "queue_policy",
        "heterogeneous_speed",
        "total_energy_kwh",
        "total_carbon_gco2",
        "sla_violation_pct",
        "config_hash",
        "git_commit",
        "timestamp",
    ):
        assert col in loaded.columns

    # Exact reproducibility for metrics & config_hash
    for col in (
        "total_energy_kwh",
        "total_carbon_gco2",
        "sla_violation_pct",
        "makespan_s",
        "config_hash",
    ):
        assert df_a[col].equals(df_b[col])

    # Rotating regions changes carbon for the same scheduler/seed while energy is invariant
    ff_rot0 = df_a[(df_a["scheduler"] == "FirstFit") & (df_a["seed"] == 0) & (df_a["rotation_step"] == 0)].iloc[0]
    ff_rot1 = df_a[(df_a["scheduler"] == "FirstFit") & (df_a["seed"] == 0) & (df_a["rotation_step"] == 1)].iloc[0]
    assert ff_rot0["total_energy_kwh"] == pytest.approx(ff_rot1["total_energy_kwh"])
    assert ff_rot0["total_carbon_gco2"] != pytest.approx(ff_rot1["total_carbon_gco2"])

    summary = summarize_ci(df_a[df_a["rotation_step"] == 0])
    assert len(summary) == 2
    assert (summary["n_runs"] == 2).all()


def test_runner_cli_invocation(tmp_path: Path) -> None:
    out_cli = tmp_path / "cli_runs.csv"
    log_dir = tmp_path / "decisions"
    main(
        [
            "--schedulers",
            "HEFT",
            "MACSEA",
            "--loads",
            "0.5",
            "--seeds",
            "0",
            "--no-heterogeneous-speed",
            "--ablate",
            "EOA",
            "--decision-log-dir",
            str(log_dir),
            "--output",
            str(out_cli),
        ]
    )
    df = pd.read_csv(out_cli)
    assert len(df) == 2
    assert set(df["scheduler"]) == {"EFT (HEFT w/o DAG)", "MACSEA"}
    assert bool(df.loc[0, "heterogeneous_speed"]) is False
    log_file = log_dir / "macsea_load0.5_seed0_rot0.jsonl"
    assert log_file.exists()
    assert len(log_file.read_text(encoding="utf-8").strip().splitlines()) > 0
