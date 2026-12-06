"""Tests for macsea.data.loaders (schemas, unit conversions, configs, real data)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from macsea.data.loaders import (
    SchemaValidationError,
    convert_normalized_to_physical,
    load_assumptions,
    load_carbon_monthly,
    load_data_config,
    load_processed_jobs,
    load_servers,
    load_tasks_completed,
)


def test_real_configs_load() -> None:
    assumptions = load_assumptions()
    data_cfg = load_data_config()

    assert assumptions["random_seed"]["value"] == 42
    assert assumptions["google_trace_units"]["status"] == "ASSUMPTION"
    assert assumptions["carbon_month"]["default_month"] == "2026-04"
    assert data_cfg["unit_conversion"]["mode"] in ("normalized", "reference_server")
    assert data_cfg["carbon"]["granularity"] == "monthly"
    assert data_cfg["carbon"]["month"] == "2026-04"


def test_real_servers_load_and_validate() -> None:
    servers = load_servers(allowed_regions=("India", "France", "Germany"))
    assert list(servers["server_id"]) == ["S1", "S2", "S3", "S4", "S5"]
    assert list(servers["region"]) == ["India", "Germany", "France", "India", "Germany"]
    assert list(servers["cpu_cores"]) == [16, 16, 32, 32, 64]
    assert list(servers["memory_gb"]) == [64, 64, 128, 128, 256]
    assert (servers["idle_watts"] > 0).all()
    assert (servers["idle_watts"] < servers["peak_watts"]).all()
    assert servers["specpower_url"].str.startswith("https://www.spec.org/power_ssj2008/results/").all()

    rotated_1 = load_servers(rotation_step=1)
    assert list(rotated_1["region"]) == ["Germany", "France", "India", "Germany", "India"]

    rotated_2 = load_servers(rotation_step=2)
    assert list(rotated_2["region"]) == ["France", "India", "Germany", "India", "Germany"]

    assert servers.loc[servers["server_id"] == "S5", "speed_factor"].iloc[0] == pytest.approx(1.0)
    assert servers.loc[servers["server_id"] == "S1", "speed_factor"].iloc[0] == pytest.approx(1.265252)
    assert servers.loc[servers["server_id"] == "S3", "speed_factor"].iloc[0] == pytest.approx(0.860583)

    homo = load_servers(heterogeneous_speed=False)
    assert (homo["speed_factor"] == 1.0).all()


def test_real_tasks_completed_normalized_and_converted() -> None:
    servers = load_servers()
    norm = load_tasks_completed(servers_df=servers, unit_mode="normalized")
    assert len(norm) == 43044
    assert norm["job_id"].nunique() == 659
    assert "cpu_cores" not in norm.columns
    assert (norm["duration_s"] > 0).all()
    assert (norm["arrival_s"] >= 0).all()
    assert (norm["cpu_req"] > 0).all()
    assert (norm["mem_req"] > 0).all()

    phys = load_tasks_completed(
        servers_df=servers, unit_mode="reference_server", reference_server_id="S5"
    )
    assert "cpu_cores" in phys.columns
    assert "memory_gb" in phys.columns
    assert (phys["cpu_cores"] == phys["cpu_req"] * 64.0).all()
    assert (phys["memory_gb"] == phys["mem_req"] * 256.0).all()


def test_real_processed_jobs_untouched_and_convertible() -> None:
    servers = load_servers()
    jobs_norm = load_processed_jobs(servers_df=servers, unit_mode="normalized")
    assert len(jobs_norm) == 4895
    assert "avg_cpu_cores" not in jobs_norm.columns

    jobs_phys = load_processed_jobs(
        servers_df=servers, unit_mode="reference_server", reference_server_id="S5"
    )
    assert (jobs_phys["avg_cpu_cores"] == jobs_phys["avg_cpu"] * 64.0).all()
    assert (jobs_phys["avg_memory_gb"] == jobs_phys["avg_memory"] * 256.0).all()


def test_real_carbon_monthly_load() -> None:
    carbon = load_carbon_monthly(
        regions=["India", "France", "Germany"],
        start_month="2019-01",
        end_month="2026-04",
    )
    assert len(carbon) == 264
    assert carbon["area"].value_counts().to_dict() == {
        "France": 88,
        "Germany": 88,
        "India": 88,
    }
    assert (carbon["unit"] == "gCO2/kWh").all()
    assert carbon["year_month"].min() == "2019-01"
    assert carbon["year_month"].max() == "2026-04"


def test_convert_normalized_to_physical_rejects_nonpositive_capacity() -> None:
    df = pd.DataFrame({"cpu_req": [0.1], "mem_req": [0.2]})
    with pytest.raises(SchemaValidationError):
        convert_normalized_to_physical(df, "cpu_req", "mem_req", 0, 64, "cpu_cores", "memory_gb")


def test_load_tasks_completed_validation_errors(tmp_path: Path) -> None:
    bad_cols = tmp_path / "bad_cols.csv"
    pd.DataFrame({"job_id": [1], "task_index": [0]}).to_csv(bad_cols, index=False)
    with pytest.raises(SchemaValidationError, match="missing required columns"):
        load_tasks_completed(bad_cols)

    bad_cpu = tmp_path / "bad_cpu.csv"
    pd.DataFrame(
        {
            "job_id": [1],
            "task_index": [0],
            "arrival_s": [0.0],
            "duration_s": [10.0],
            "cpu_req": [0.0],
            "mem_req": [0.1],
            "priority": [1],
        }
    ).to_csv(bad_cpu, index=False)
    with pytest.raises(SchemaValidationError, match="cpu_req"):
        load_tasks_completed(bad_cpu)

    with pytest.raises(SchemaValidationError, match="Unsupported unit_conversion mode"):
        load_tasks_completed(unit_mode="invalid_mode")


def test_load_carbon_monthly_rejects_submonthly_or_wrong_unit(tmp_path: Path) -> None:
    submonthly = tmp_path / "submonthly.csv"
    pd.DataFrame(
        {
            "area": ["India"],
            "iso3_code": ["IND"],
            "year_month": ["2024-01"],
            "date": ["2024-01-15"],
            "co2_intensity_gco2_kwh": [700.0],
            "unit": ["gCO2/kWh"],
        }
    ).to_csv(submonthly, index=False)
    with pytest.raises(SchemaValidationError, match="sub-monthly"):
        load_carbon_monthly(submonthly)

    wrong_unit = tmp_path / "wrong_unit.csv"
    pd.DataFrame(
        {
            "area": ["India"],
            "iso3_code": ["IND"],
            "year_month": ["2024-01"],
            "date": ["2024-01-01"],
            "co2_intensity_gco2_kwh": [700.0],
            "unit": ["kgCO2/MWh"],
        }
    ).to_csv(wrong_unit, index=False)
    with pytest.raises(SchemaValidationError, match="gCO2/kWh"):
        load_carbon_monthly(wrong_unit)


def test_load_servers_rejects_bad_power_or_mismatch(tmp_path: Path) -> None:
    srv_csv = tmp_path / "servers.csv"
    pd.DataFrame({"server_id": ["S1"], "cpu": [16], "memory": [64]}).to_csv(srv_csv, index=False)

    bad_yaml = tmp_path / "servers_power.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "servers": {
                    "S1": {
                        "cpu_cores": 16,
                        "memory_gb": 64,
                        "region": "India",
                        "idle_watts": 200.0,
                        "peak_watts": 100.0,
                        "specpower_ssj2008": {
                            "model": "Example",
                            "url": "https://www.spec.org/power_ssj2008/results/res2024q2/x.html",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="idle_watts < peak_watts"):
        load_servers(srv_csv, bad_yaml)
