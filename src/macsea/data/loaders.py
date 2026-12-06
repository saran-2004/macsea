"""Validated data loaders and unit-conversion utilities for MACSEA.

All loaders enforce strict schema, missing-value, range, and unit checks and attach
machine-readable unit provenance in ``df.attrs``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_CONFIG_PATH = REPO_ROOT / "config" / "data.yaml"
DEFAULT_ASSUMPTIONS_PATH = REPO_ROOT / "config" / "assumptions.yaml"


class SchemaValidationError(ValueError):
    """Raised when an input dataset or config violates expected schema or units."""


def _resolve_path(path: Path | str | None, default_rel: str) -> Path:
    if path is None:
        return REPO_ROOT / default_rel
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    """Load and validate a YAML configuration mapping."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise SchemaValidationError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
    return data


def load_data_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load ``config/data.yaml`` and validate required top-level sections."""
    cfg = load_yaml_config(_resolve_path(path, "config/data.yaml"))
    for key in ("paths", "unit_conversion", "carbon"):
        if key not in cfg:
            raise SchemaValidationError(f"Missing '{key}' section in data config")
    return cfg


def load_assumptions(path: Path | str | None = None) -> dict[str, Any]:
    """Load ``config/assumptions.yaml``."""
    return load_yaml_config(_resolve_path(path, "config/assumptions.yaml"))


def _validate_required_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"{name}: missing required columns {missing}")


def _validate_no_nulls(df: pd.DataFrame, columns: list[str], name: str) -> None:
    null_counts = df[columns].isna().sum()
    bad = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if bad:
        raise SchemaValidationError(f"{name}: unexpected null values {bad}")


def convert_normalized_to_physical(
    df: pd.DataFrame,
    cpu_col: str,
    mem_col: str,
    ref_cpu_cores: float,
    ref_mem_gb: float,
    out_cpu_col: str,
    out_mem_col: str,
) -> pd.DataFrame:
    """Convert normalized Google Cluster Trace [0, 1] resource units to cores and GB.

    Google Cluster Trace v2 reports CPU and memory requests normalized to [0, 1]
    relative to the largest machine in the trace. Multiplying by a configured
    reference server capacity (``ref_cpu_cores``, ``ref_mem_gb``) maps normalized
    units onto physical cluster capacities without altering the original columns.
    """
    if ref_cpu_cores <= 0 or ref_mem_gb <= 0:
        raise SchemaValidationError(
            f"Reference capacities must be positive; got cpu={ref_cpu_cores}, mem={ref_mem_gb}"
        )
    out = df.copy()
    out[out_cpu_col] = out[cpu_col].astype("float64") * float(ref_cpu_cores)
    out[out_mem_col] = out[mem_col].astype("float64") * float(ref_mem_gb)
    return out


def _resolve_unit_settings(
    unit_mode: str | None,
    reference_server_id: str | None,
    data_config_path: Path | str | None,
) -> tuple[str, str]:
    cfg = load_data_config(data_config_path)
    uc = cfg["unit_conversion"]
    mode = unit_mode if unit_mode is not None else str(uc.get("mode", "normalized"))
    ref_id = (
        reference_server_id
        if reference_server_id is not None
        else str(uc.get("reference_server_id", "S5"))
    )
    if mode not in ("normalized", "reference_server"):
        raise SchemaValidationError(
            f"Unsupported unit_conversion mode {mode!r}; expected 'normalized' or 'reference_server'"
        )
    return mode, ref_id


def _lookup_reference_capacity(
    ref_server_id: str,
    servers_df: pd.DataFrame | None,
) -> tuple[float, float]:
    srv = servers_df if servers_df is not None else load_servers()
    match = srv[srv["server_id"] == ref_server_id]
    if match.empty:
        raise SchemaValidationError(
            f"Reference server {ref_server_id!r} not found in servers table"
        )
    row = match.iloc[0]
    return float(row["cpu_cores"]), float(row["memory_gb"])


def load_simulation_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the ``simulation`` section from ``config/data.yaml``."""
    cfg = load_data_config(path)
    sim_cfg = cfg.get("simulation", {})
    return {
        "heterogeneous_speed": bool(sim_cfg.get("heterogeneous_speed", True)),
        "queue_policy": str(sim_cfg.get("queue_policy", "non_blocking_fifo")),
    }


def apply_region_assignment(
    servers_df: pd.DataFrame,
    assignment: list[str] | tuple[str, ...] | None = None,
    rotation_step: int = 0,
) -> pd.DataFrame:
    """Apply an ordered region list (with optional cyclic rotation) to servers.

    Parameters
    ----------
    servers_df:
        Server table ordered as ``[S1, S2, ...]``.
    assignment:
        List of region names matching ``len(servers_df)``. When ``None``, reads
        ``regions.assignment`` from ``config/data.yaml``.
    rotation_step:
        Cyclic shift applied to ``assignment`` (``shifted = assignment[k:] + assignment[:k]``)
        for region-sensitivity experiments.
    """
    if assignment is None:
        cfg = load_data_config()
        reg_cfg = cfg.get("regions", {})
        assignment = reg_cfg.get("assignment")
        if rotation_step == 0:
            rotation_step = int(reg_cfg.get("rotation_step", 0))

    if assignment is None:
        return servers_df.copy()

    reg_list = [str(r).strip() for r in assignment]
    if len(reg_list) != len(servers_df):
        raise SchemaValidationError(
            f"Region assignment length {len(reg_list)} does not match server count {len(servers_df)}"
        )
    if any(not r for r in reg_list):
        raise SchemaValidationError("Region assignment contains an empty region string")

    k = int(rotation_step) % len(reg_list)
    rotated = reg_list[k:] + reg_list[:k]

    out = servers_df.copy()
    out["region"] = rotated
    out.attrs["region_rotation_step"] = int(rotation_step)
    return out


def load_servers(
    servers_csv_path: Path | str | None = None,
    servers_power_yaml_path: Path | str | None = None,
    allowed_regions: tuple[str, ...] | list[str] | None = None,
    region_assignment: list[str] | tuple[str, ...] | None = None,
    rotation_step: int | None = None,
    heterogeneous_speed: bool | None = None,
    data_config_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load ``data/servers.csv`` merged with ``config/servers_power.yaml``.

    Applies the configured region list (``config/data.yaml`` ``regions.assignment``
    and ``regions.rotation_step``) when loading from default paths unless explicit
    overrides are provided. Validates capacity positivity, power bounds
    (``0 < idle_watts < peak_watts``), SPECpower_ssj2008 citations, and regions.
    """
    csv_path = _resolve_path(servers_csv_path, "data/servers.csv")
    yaml_path = _resolve_path(servers_power_yaml_path, "config/servers_power.yaml")

    df = pd.read_csv(csv_path)
    required_cols = ["server_id", "cpu", "memory"]
    _validate_required_columns(df, required_cols, "servers.csv")
    _validate_no_nulls(df, required_cols, "servers.csv")

    if df["server_id"].duplicated().any():
        raise SchemaValidationError("servers.csv: duplicate server_id entries")
    if (df["cpu"] <= 0).any() or (df["memory"] <= 0).any():
        raise SchemaValidationError("servers.csv: cpu and memory must be > 0")

    power_cfg = load_yaml_config(yaml_path)
    if "servers" not in power_cfg or not isinstance(power_cfg["servers"], dict):
        raise SchemaValidationError(f"{yaml_path}: missing 'servers' mapping")

    power_map: dict[str, dict[str, Any]] = power_cfg["servers"]
    csv_ids = set(df["server_id"].astype(str))
    yaml_ids = set(power_map.keys())
    if csv_ids != yaml_ids:
        raise SchemaValidationError(
            f"Server ID mismatch between servers.csv {sorted(csv_ids)} "
            f"and servers_power.yaml {sorted(yaml_ids)}"
        )

    records: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        sid = str(row.server_id)
        entry = power_map[sid]
        for field in ("cpu_cores", "memory_gb", "region", "idle_watts", "peak_watts", "specpower_ssj2008"):
            if field not in entry:
                raise SchemaValidationError(f"{yaml_path} [{sid}]: missing field '{field}'")

        if int(entry["cpu_cores"]) != int(row.cpu) or int(entry["memory_gb"]) != int(row.memory):
            raise SchemaValidationError(
                f"{yaml_path} [{sid}]: capacity ({entry['cpu_cores']}c, {entry['memory_gb']}GB) "
                f"does not match servers.csv ({row.cpu}c, {row.memory}GB)"
            )

        idle_w = float(entry["idle_watts"])
        peak_w = float(entry["peak_watts"])
        if not (0.0 < idle_w < peak_w):
            raise SchemaValidationError(
                f"{yaml_path} [{sid}]: expected 0 < idle_watts < peak_watts, got {idle_w}, {peak_w}"
            )

        region = str(entry["region"]).strip()
        if not region:
            raise SchemaValidationError(f"{yaml_path} [{sid}]: empty region")

        spec = entry["specpower_ssj2008"]
        if not isinstance(spec, dict) or not spec.get("model") or not spec.get("url"):
            raise SchemaValidationError(
                f"{yaml_path} [{sid}]: specpower_ssj2008 must include 'model' and 'url'"
            )
        if not str(spec["url"]).startswith("https://www.spec.org/power_ssj2008/results/"):
            raise SchemaValidationError(
                f"{yaml_path} [{sid}]: specpower_ssj2008 URL must cite spec.org results"
            )

        speed_raw = float(entry.get("speed_factor", 1.0))
        if speed_raw <= 0.0:
            raise SchemaValidationError(
                f"{yaml_path} [{sid}]: speed_factor must be > 0, got {speed_raw}"
            )

        records.append(
            {
                "server_id": sid,
                "cpu_cores": int(row.cpu),
                "memory_gb": int(row.memory),
                "region": region,
                "idle_watts": idle_w,
                "peak_watts": peak_w,
                "speed_factor": speed_raw,
                "specpower_model": str(spec["model"]),
                "specpower_url": str(spec["url"]),
            }
        )

    out = pd.DataFrame(records)

    use_hetero_speed = heterogeneous_speed
    if use_hetero_speed is None:
        cfg = load_data_config(data_config_path)
        use_hetero_speed = bool(cfg.get("simulation", {}).get("heterogeneous_speed", True))
    if not use_hetero_speed:
        out["speed_factor"] = 1.0

    if region_assignment is not None or rotation_step is not None:
        cfg_assign = region_assignment
        if cfg_assign is None:
            cfg = load_data_config(data_config_path)
            cfg_assign = cfg.get("regions", {}).get("assignment")
        out = apply_region_assignment(
            out,
            assignment=cfg_assign,
            rotation_step=0 if rotation_step is None else rotation_step,
        )
    elif servers_csv_path is None and servers_power_yaml_path is None:
        cfg = load_data_config(data_config_path)
        reg_cfg = cfg.get("regions", {})
        if reg_cfg.get("assignment") is not None:
            out = apply_region_assignment(
                out,
                assignment=reg_cfg["assignment"],
                rotation_step=int(reg_cfg.get("rotation_step", 0)),
            )

    if allowed_regions is not None:
        bad_regions = [r for r in out["region"].tolist() if r not in allowed_regions]
        if bad_regions:
            raise SchemaValidationError(
                f"Region(s) {bad_regions} not in allowed regions {list(allowed_regions)}"
            )

    out.attrs["units"] = {
        "cpu_cores": "cores (vCPUs, ASSUMPTION from servers.csv)",
        "memory_gb": "GB (RAM, ASSUMPTION from servers.csv)",
        "idle_watts": "W (SPECpower_ssj2008 Active Idle)",
        "peak_watts": "W (SPECpower_ssj2008 100% Target Load)",
    }
    return out


def load_tasks_completed(
    tasks_csv_path: Path | str | None = None,
    servers_df: pd.DataFrame | None = None,
    unit_mode: str | None = None,
    reference_server_id: str | None = None,
    data_config_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load and validate ``data/tasks_completed.csv``.

    Note on units:
        ``cpu_req`` and ``mem_req`` are normalized Google Cluster Trace v2 units
        in ``(0, 1]`` relative to the largest machine in the trace. When
        ``unit_mode == "reference_server"`` (configured in ``config/data.yaml`` or
        passed explicitly), ``cpu_cores`` and ``memory_gb`` columns are added
        relative to ``reference_server_id``.
    """
    csv_path = _resolve_path(tasks_csv_path, "data/tasks_completed.csv")
    df = pd.read_csv(csv_path)
    required = [
        "job_id",
        "task_index",
        "arrival_s",
        "duration_s",
        "cpu_req",
        "mem_req",
        "priority",
    ]
    _validate_required_columns(df, required, "tasks_completed.csv")
    _validate_no_nulls(df, required, "tasks_completed.csv")

    if df.empty:
        raise SchemaValidationError("tasks_completed.csv: dataset is empty")
    if df.duplicated(subset=["job_id", "task_index"]).any():
        raise SchemaValidationError("tasks_completed.csv: duplicate (job_id, task_index) rows")
    if (df["arrival_s"] < 0).any():
        raise SchemaValidationError("tasks_completed.csv: negative arrival_s values")
    if (df["duration_s"] <= 0).any():
        raise SchemaValidationError("tasks_completed.csv: duration_s must be > 0")
    if (df["cpu_req"] <= 0).any() or (df["cpu_req"] > 1.0).any():
        raise SchemaValidationError("tasks_completed.csv: cpu_req must be in (0, 1]")
    if (df["mem_req"] <= 0).any() or (df["mem_req"] > 1.0).any():
        raise SchemaValidationError("tasks_completed.csv: mem_req must be in (0, 1]")
    if (df["priority"] < 0).any():
        raise SchemaValidationError("tasks_completed.csv: priority must be >= 0")

    mode, ref_id = _resolve_unit_settings(unit_mode, reference_server_id, data_config_path)
    units: dict[str, str] = {
        "arrival_s": "seconds since trace start (SUBMIT)",
        "duration_s": "seconds (FINISH - last SCHEDULE before FINISH)",
        "cpu_req": "normalized Google Cluster Trace v2 units (0, 1]",
        "mem_req": "normalized Google Cluster Trace v2 units (0, 1]",
    }

    if mode == "reference_server":
        ref_cpu, ref_mem = _lookup_reference_capacity(ref_id, servers_df)
        df = convert_normalized_to_physical(
            df,
            cpu_col="cpu_req",
            mem_col="mem_req",
            ref_cpu_cores=ref_cpu,
            ref_mem_gb=ref_mem,
            out_cpu_col="cpu_cores",
            out_mem_col="memory_gb",
        )
        units["cpu_cores"] = f"cores (ASSUMPTION: cpu_req * {ref_cpu:g} from {ref_id})"
        units["memory_gb"] = f"GB (ASSUMPTION: mem_req * {ref_mem:g} from {ref_id})"

    df.attrs["units"] = units
    df.attrs["unit_conversion"] = {"mode": mode, "reference_server_id": ref_id}
    return df


def load_processed_jobs(
    jobs_csv_path: Path | str | None = None,
    servers_df: pd.DataFrame | None = None,
    unit_mode: str | None = None,
    reference_server_id: str | None = None,
    data_config_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load and validate ``data/processed_jobs.csv`` without modifying it.

    Note on units and provenance:
        ``avg_cpu`` and ``avg_memory`` are normalized Google Cluster Trace v2 units
        in ``[0, 1]``. Note that ``num_tasks`` in ``processed_jobs.csv`` equals the
        total ``task_events`` row count per job rather than distinct ``task_index``
        count; use ``data/tasks_completed.csv`` for task-level durations and arrivals.
    """
    csv_path = _resolve_path(jobs_csv_path, "data/processed_jobs.csv")
    df = pd.read_csv(csv_path)
    required = ["job_id", "avg_cpu", "avg_memory", "num_tasks", "priority"]
    _validate_required_columns(df, required, "processed_jobs.csv")
    _validate_no_nulls(df, required, "processed_jobs.csv")

    if df["job_id"].duplicated().any():
        raise SchemaValidationError("processed_jobs.csv: duplicate job_id rows")
    if (df["avg_cpu"] < 0).any() or (df["avg_cpu"] > 1.0).any():
        raise SchemaValidationError("processed_jobs.csv: avg_cpu must be in [0, 1]")
    if (df["avg_memory"] < 0).any() or (df["avg_memory"] > 1.0).any():
        raise SchemaValidationError("processed_jobs.csv: avg_memory must be in [0, 1]")
    if (df["num_tasks"] <= 0).any():
        raise SchemaValidationError("processed_jobs.csv: num_tasks must be > 0")
    if (df["priority"] < 0).any():
        raise SchemaValidationError("processed_jobs.csv: priority must be >= 0")

    mode, ref_id = _resolve_unit_settings(unit_mode, reference_server_id, data_config_path)
    units: dict[str, str] = {
        "avg_cpu": "normalized Google Cluster Trace v2 units [0, 1]",
        "avg_memory": "normalized Google Cluster Trace v2 units [0, 1]",
    }

    if mode == "reference_server":
        ref_cpu, ref_mem = _lookup_reference_capacity(ref_id, servers_df)
        df = convert_normalized_to_physical(
            df,
            cpu_col="avg_cpu",
            mem_col="avg_memory",
            ref_cpu_cores=ref_cpu,
            ref_mem_gb=ref_mem,
            out_cpu_col="avg_cpu_cores",
            out_mem_col="avg_memory_gb",
        )
        units["avg_cpu_cores"] = f"cores (ASSUMPTION: avg_cpu * {ref_cpu:g} from {ref_id})"
        units["avg_memory_gb"] = f"GB (ASSUMPTION: avg_memory * {ref_mem:g} from {ref_id})"

    df.attrs["units"] = units
    df.attrs["unit_conversion"] = {"mode": mode, "reference_server_id": ref_id}
    return df


def load_carbon_monthly(
    carbon_csv_path: Path | str | None = None,
    regions: list[str] | tuple[str, ...] | None = None,
    start_month: str | None = None,
    end_month: str | None = None,
) -> pd.DataFrame:
    """Load and validate Ember monthly carbon intensity (``gCO2/kWh``).

    Enforces strictly monthly granularity (one row per ``(area, year_month)``,
    ``date`` on the first of each month, unit strictly ``gCO2/kWh``).
    """
    csv_path = _resolve_path(carbon_csv_path, "data/carbon_monthly.csv")
    df = pd.read_csv(csv_path)
    required = ["area", "iso3_code", "year_month", "date", "co2_intensity_gco2_kwh", "unit"]
    _validate_required_columns(df, required, "carbon_monthly.csv")
    _validate_no_nulls(df, required, "carbon_monthly.csv")

    if df.empty:
        raise SchemaValidationError("carbon_monthly.csv: dataset is empty")
    if not (df["unit"] == "gCO2/kWh").all():
        bad_units = df.loc[df["unit"] != "gCO2/kWh", "unit"].unique().tolist()
        raise SchemaValidationError(f"carbon_monthly.csv: expected unit 'gCO2/kWh', found {bad_units}")
    if (df["co2_intensity_gco2_kwh"] < 0).any():
        raise SchemaValidationError("carbon_monthly.csv: negative carbon intensity found")

    parsed_dates = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        raise SchemaValidationError("carbon_monthly.csv: invalid YYYY-MM-DD date values")
    if not (parsed_dates.dt.day == 1).all():
        raise SchemaValidationError(
            "carbon_monthly.csv: sub-monthly dates detected; Ember monthly intensity only"
        )
    if not (parsed_dates.dt.strftime("%Y-%m") == df["year_month"]).all():
        raise SchemaValidationError("carbon_monthly.csv: year_month does not match date")

    if df.duplicated(subset=["area", "year_month"]).any():
        raise SchemaValidationError("carbon_monthly.csv: duplicate (area, year_month) rows")

    if regions is not None:
        missing_regions = sorted(set(regions) - set(df["area"].unique()))
        if missing_regions:
            raise SchemaValidationError(
                f"carbon_monthly.csv: requested regions missing: {missing_regions}"
            )
        df = df[df["area"].isin(regions)].copy()

    if start_month is not None:
        df = df[df["year_month"] >= start_month].copy()
    if end_month is not None:
        df = df[df["year_month"] <= end_month].copy()

    df = df.sort_values(["area", "year_month"]).reset_index(drop=True)
    df.attrs["units"] = {
        "co2_intensity_gco2_kwh": "gCO2/kWh (Ember monthly average; no hourly values)"
    }
    return df
