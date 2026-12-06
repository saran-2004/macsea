"""Experiment runner and CLI for MACSEA baseline and policy evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from macsea.baselines import DEFAULT_BASELINES, QueuePolicy, build_scheduler
from macsea.coordinator import MACSEACoordinator, load_macsea_config
from macsea.data.loaders import (
    REPO_ROOT,
    load_carbon_monthly,
    load_data_config,
    load_servers,
    load_simulation_config,
    load_tasks_completed,
    load_yaml_config,
)
from macsea.data.sampling import sample_nested_loads
from macsea.eval.metrics import evaluate_simulation
from macsea.eval.sla import load_sla_config
from macsea.eval.stats import paired_analysis_vs_baseline
from macsea.sim.engine import DiscreteEventSimulator
from macsea.sim.models import servers_from_dataframe, tasks_from_dataframe

ALL_SCHEDULERS: tuple[str, ...] = (*DEFAULT_BASELINES, "MACSEA")


def get_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return short HEAD commit SHA or ``'unknown'`` if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def compute_config_hash(extra: dict[str, object] | None = None) -> str:
    """Compute deterministic SHA-256 hex digest of active config files and parameters."""
    data_cfg = load_data_config()
    power_cfg = load_yaml_config(REPO_ROOT / data_cfg["paths"]["servers_power"])
    assumptions_cfg = load_yaml_config(REPO_ROOT / data_cfg["paths"]["assumptions"])
    macsea_cfg = load_macsea_config()
    payload = {
        "data": data_cfg,
        "servers_power": power_cfg,
        "assumptions": assumptions_cfg,
        "macsea": macsea_cfg,
        "extra": extra or {},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def run_experiments(
    schedulers: Iterable[str] = DEFAULT_BASELINES,
    loads: Iterable[float] = (0.5, 0.7, 0.9),
    seeds: Iterable[int] = tuple(range(10)),
    rotation_steps: Iterable[int] = (0,),
    month: str | None = None,
    queue_policy: QueuePolicy | None = None,
    heterogeneous_speed: bool | None = None,
    disabled_agents: set[str] | list[str] | tuple[str, ...] | None = None,
    decision_log_dir: Path | str | None = None,
    output_csv_path: Path | str | None = REPO_ROOT / "results" / "runs.csv",
) -> pd.DataFrame:
    """Run ``schedulers x loads x seeds x rotation_steps`` and save ``results/runs.csv``."""
    data_cfg = load_data_config()
    sim_cfg = load_simulation_config()
    sla_cfg = load_sla_config()

    resolved_month = month if month is not None else str(data_cfg["carbon"]["month"])
    resolved_policy: QueuePolicy = (
        queue_policy
        if queue_policy is not None
        else sim_cfg["queue_policy"]  # type: ignore[assignment]
    )
    resolved_hetero = (
        bool(heterogeneous_speed)
        if heterogeneous_speed is not None
        else bool(sim_cfg["heterogeneous_speed"])
    )

    scheduler_names = list(schedulers)
    load_levels = sorted(float(lv) for lv in loads)
    seed_list = [int(s) for s in seeds]
    rot_list = [int(r) for r in rotation_steps]

    ref_server_id = str(data_cfg["unit_conversion"]["reference_server_id"])
    base_servers_df = load_servers(heterogeneous_speed=resolved_hetero)
    ref_row = base_servers_df[base_servers_df["server_id"] == ref_server_id].iloc[0]
    ref_cpu = float(ref_row["cpu_cores"])
    ref_mem = float(ref_row["memory_gb"])
    cluster_cores = float(base_servers_df["cpu_cores"].sum())

    tasks_df = load_tasks_completed(
        servers_df=base_servers_df,
        unit_mode="reference_server",
        reference_server_id=ref_server_id,
    )
    carbon_df = load_carbon_monthly()

    git_sha = get_git_commit()
    cfg_hash = compute_config_hash(
        {
            "month": resolved_month,
            "queue_policy": resolved_policy,
            "heterogeneous_speed": resolved_hetero,
        }
    )

    # Pre-sample nested workloads once per seed
    nested_by_seed = {
        seed: sample_nested_loads(
            tasks_df,
            target_loads=load_levels,
            seed=seed,
            cluster_cpu_cores=cluster_cores,
            reference_cpu_cores=ref_cpu,
        )
        for seed in seed_list
    }

    servers_by_rot = {
        rot: load_servers(rotation_step=rot, heterogeneous_speed=resolved_hetero)
        for rot in rot_list
    }

    rows: list[dict[str, object]] = []
    for rot in rot_list:
        srv_df = servers_by_rot[rot]
        servers = servers_from_dataframe(srv_df)
        region_str = ",".join(srv_df["region"].astype(str).tolist())

        for seed in seed_list:
            for load_lv in load_levels:
                sampled_df, sample_rep = nested_by_seed[seed][load_lv]
                task_specs = tasks_from_dataframe(
                    sampled_df, reference_cpu_cores=ref_cpu, reference_memory_gb=ref_mem
                )

                for sched_name in scheduler_names:
                    if sched_name.strip().lower() == "macsea":
                        log_path = None
                        if decision_log_dir is not None:
                            run_id = f"macsea_load{load_lv}_seed{seed}_rot{rot}"
                            log_path = Path(decision_log_dir) / f"{run_id}.jsonl"
                        scheduler = MACSEACoordinator(
                            carbon_df=carbon_df,
                            carbon_month=resolved_month,
                            sla_config=sla_cfg,
                            queue_policy=resolved_policy,
                            disabled_agents=disabled_agents,
                            decision_log_path=log_path,
                        )
                    else:
                        scheduler = build_scheduler(sched_name, queue_policy=resolved_policy)
                    canonical_name = getattr(scheduler, "name", sched_name)
                    sim = DiscreteEventSimulator(servers, sim_start_s=0.0)
                    sim_res = sim.run(task_specs, scheduler)
                    metrics = evaluate_simulation(
                        sim_res, carbon_df, month=resolved_month, sla_cfg=sla_cfg
                    )

                    rows.append(
                        {
                            "scheduler": canonical_name,
                            "load_level": load_lv,
                            "actual_offered_load": round(sample_rep.actual_offered_load, 6),
                            "seed": seed,
                            "rotation_step": rot,
                            "region_assignment": region_str,
                            "carbon_month": resolved_month,
                            "queue_policy": resolved_policy,
                            "heterogeneous_speed": resolved_hetero,
                            "n_jobs": sample_rep.n_jobs,
                            "n_tasks": sample_rep.n_tasks,
                            "completed_tasks": metrics.completed_tasks,
                            "failed_tasks": metrics.failed_tasks,
                            "allocation_success_rate_pct": metrics.allocation_success_rate_pct,
                            "total_energy_kwh": metrics.total_energy_kwh,
                            "total_energy_wh": metrics.total_energy_wh,
                            "total_carbon_gco2": metrics.total_carbon_gco2,
                            "makespan_s": metrics.makespan_s,
                            "mean_completion_time_s": metrics.mean_completion_time_s,
                            "mean_wait_time_s": metrics.mean_wait_time_s,
                            "sla_violation_pct": metrics.sla_violation_pct,
                            "sla_violations": metrics.sla_violations,
                            "mean_utilization": metrics.mean_utilization,
                            "server_mean_utilization": metrics.server_mean_utilization,
                            "config_hash": cfg_hash,
                            "git_commit": git_sha,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    )

    out_df = pd.DataFrame(rows)
    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)

    return out_df


def _t_critical_95(n: int) -> float:
    if n <= 1:
        return 0.0
    try:
        from scipy.stats import t as student_t  # type: ignore

        return float(student_t.ppf(0.975, df=n - 1))
    except Exception:
        return 1.96


def summarize_ci(
    runs_df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("scheduler", "load_level"),
    metric_cols: tuple[str, ...] = (
        "total_energy_kwh",
        "total_carbon_gco2",
        "sla_violation_pct",
        "mean_completion_time_s",
        "mean_utilization",
        "makespan_s",
        "allocation_success_rate_pct",
    ),
) -> pd.DataFrame:
    """Compute mean and 95% Student-t confidence interval half-width per group."""
    summary_rows: list[dict[str, object]] = []
    for keys, grp in runs_df.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, object] = dict(zip(group_cols, keys))
        n = len(grp)
        row["n_runs"] = n
        t_crit = _t_critical_95(n)
        for col in metric_cols:
            vals = grp[col].astype(float)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if n > 1 else 0.0
            ci95 = t_crit * std / math.sqrt(n) if n > 1 else 0.0
            row[f"{col}_mean"] = mean
            row[f"{col}_ci95"] = ci95
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MACSEA scheduling experiments.")
    parser.add_argument(
        "--schedulers",
        nargs="+",
        default=list(ALL_SCHEDULERS),
        help="Schedulers to run (default: FirstFit RoundRobin MinMin MaxMin HEFT MACSEA)",
    )
    parser.add_argument(
        "--ablate",
        nargs="*",
        default=None,
        help="Agents to ablate/disable for MACSEA (e.g. WPA DRAA EOA CERA LMA)",
    )
    parser.add_argument(
        "--decision-log-dir",
        default=None,
        help="Optional directory for MACSEA JSONL decision logs (disabled by default)",
    )
    parser.add_argument(
        "--loads",
        nargs="+",
        type=float,
        default=[0.5, 0.7, 0.9],
        help="Target offered load levels (default: 0.5 0.7 0.9)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(range(10)),
        help="Random seeds (default: 0..9)",
    )
    parser.add_argument(
        "--rotation-steps",
        nargs="+",
        type=int,
        default=[0],
        help="Region rotation steps (default: 0)",
    )
    parser.add_argument("--month", default=None, help="Ember YYYY-MM month (default from config)")
    parser.add_argument(
        "--queue-policy",
        choices=["non_blocking_fifo", "strict_fifo"],
        default=None,
        help="Queue policy (default from config/data.yaml)",
    )
    parser.add_argument(
        "--no-heterogeneous-speed",
        action="store_true",
        help="Disable SPECpower speed_factor heterogeneity (sets speed_factor=1.0)",
    )
    parser.add_argument(
        "--output",
        default="results/runs.csv",
        help="Output CSV path (default: results/runs.csv)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs_df = run_experiments(
        schedulers=args.schedulers,
        loads=args.loads,
        seeds=args.seeds,
        rotation_steps=args.rotation_steps,
        month=args.month,
        queue_policy=args.queue_policy,
        heterogeneous_speed=False if args.no_heterogeneous_speed else None,
        disabled_agents=args.ablate,
        decision_log_dir=args.decision_log_dir,
        output_csv_path=args.output,
    )
    summary = summarize_ci(runs_df)
    print(f"Completed {len(runs_df)} runs -> {args.output}")
    print(summary.to_string(index=False))
    if "MinMin" in set(runs_df["scheduler"]) and runs_df["scheduler"].nunique() > 1:
        paired = paired_analysis_vs_baseline(runs_df, baseline="MinMin")
        print("\nPaired vs MinMin (mean diff ± 95% CI, Wilcoxon p):")
        print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
