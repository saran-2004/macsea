"""MACSEA interpretable multi-agent coordinator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from macsea.agents.base import AgentOutput, ClusterState
from macsea.agents.cera import CarbonReductionAgent
from macsea.agents.draa import DynamicResourceAllocationAgent
from macsea.agents.eoa import EnergyOptimizationAgent
from macsea.agents.lma import LatencyManagementAgent
from macsea.agents.wpa import WorkloadPlanningAgent, WPAProfile
from macsea.baselines.base import (
    QueuePolicy,
    resolve_queue_policy,
    select_eligible_tasks,
    snapshot_resources,
)
from macsea.carbon.intensity import get_default_carbon_month, get_monthly_intensities
from macsea.data.loaders import REPO_ROOT, load_carbon_monthly, load_yaml_config
from macsea.eval.sla import SlaConfig, compute_deadline_s, load_sla_config
from macsea.sim.models import ServerSpec, TaskSpec
from macsea.sim.resources import ResourceTracker

_EPS = 1e-9
_SCORE_TIE_EPS = 1e-12
_SCORING_AGENT_NAMES = ("DRAA", "EOA", "CERA", "LMA")


class _BatchTrackerView:
    """Read-only resource view reflecting prior placements inside the same decision step."""

    def __init__(self, tracker: ResourceTracker) -> None:
        self._tracker = tracker
        avail_c, avail_m, specs = snapshot_resources(tracker)
        self._avail_c = avail_c
        self._avail_m = avail_m
        self._specs = specs

    @property
    def server_ids(self) -> tuple[str, ...]:
        return self._tracker.server_ids

    def spec(self, server_id: str) -> ServerSpec:
        return self._specs[server_id]

    def available_cores(self, server_id: str) -> float:
        return self._avail_c[server_id]

    def available_memory_gb(self, server_id: str) -> float:
        return self._avail_m[server_id]

    def allocated_cores(self, server_id: str) -> float:
        return max(0.0, self._specs[server_id].cpu_cores - self._avail_c[server_id])

    def can_fit(self, server_id: str, cpu_cores: float, memory_gb: float) -> bool:
        return (
            self._avail_c[server_id] + _EPS >= cpu_cores
            and self._avail_m[server_id] + _EPS >= memory_gb
        )

    def reserve(self, server_id: str, cpu_cores: float, memory_gb: float) -> None:
        self._avail_c[server_id] -= cpu_cores
        self._avail_m[server_id] -= memory_gb


def load_macsea_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load ``config/macsea.yaml``."""
    cfg_path = REPO_ROOT / "config" / "macsea.yaml" if path is None else Path(path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    return load_yaml_config(cfg_path)


class MACSEACoordinator:
    """Coordinates WPA, DRAA, EOA, CERA, and LMA via weighted scoring and hard constraints."""

    name = "MACSEA"

    def __init__(
        self,
        carbon_df: pd.DataFrame | None = None,
        carbon_month: str | None = None,
        sla_config: SlaConfig | None = None,
        macsea_config_path: Path | str | None = None,
        base_weights: dict[str, float] | None = None,
        queue_policy: QueuePolicy = "non_blocking_fifo",
        strict_fifo: bool | None = None,
        queue_order: str | None = None,
        disabled_agents: set[str] | list[str] | tuple[str, ...] | None = None,
        decision_log_path: Path | str | None = None,
    ) -> None:
        cfg = load_macsea_config(macsea_config_path)
        self.queue_policy = resolve_queue_policy(queue_policy, strict_fifo)
        coord_cfg = cfg.get("coordinator", {})
        self.queue_order = str(queue_order or coord_cfg.get("queue_order", "edf")).lower()
        if self.queue_order not in ("edf", "fifo"):
            raise ValueError(f"Unsupported coordinator queue_order {self.queue_order!r}")

        weights_cfg = base_weights if base_weights is not None else cfg["base_weights"]
        self.base_weights: dict[str, float] = {
            k: float(weights_cfg[k]) for k in _SCORING_AGENT_NAMES
        }

        ablation_cfg = coord_cfg.get("ablation", {})
        disabled = {str(a).upper() for a in (disabled_agents or ())}
        for name_key in ("WPA", "DRAA", "EOA", "CERA", "LMA"):
            if ablation_cfg.get(f"disable_{name_key.lower()}", False):
                disabled.add(name_key)
        self.disabled_agents: set[str] = disabled
        if all(a in self.disabled_agents for a in _SCORING_AGENT_NAMES):
            raise ValueError("Cannot disable all four scoring agents simultaneously")

        wpa_cfg = cfg.get("wpa", {})
        self.wpa = WorkloadPlanningAgent(
            small_max_cores=float(wpa_cfg.get("small_max_cores", 2.0)),
            medium_max_cores=float(wpa_cfg.get("medium_max_cores", 8.0)),
            short_max_s=float(wpa_cfg.get("short_max_s", 400.0)),
            profiles=wpa_cfg.get("profiles"),
        )
        self.draa = DynamicResourceAllocationAgent()
        self.eoa = EnergyOptimizationAgent()
        self.cera = CarbonReductionAgent()
        self.lma = LatencyManagementAgent()

        c_df = carbon_df if carbon_df is not None else load_carbon_monthly()
        self.carbon_month = carbon_month if carbon_month is not None else get_default_carbon_month()
        self.carbon_intensities = get_monthly_intensities(c_df, month=self.carbon_month)
        self.sla_config = sla_config if sla_config is not None else load_sla_config()

        self._active_by_server: dict[str, list[tuple[float, float, float]]] = {}
        self.decision_log_path: Path | None = (
            None if decision_log_path is None else Path(decision_log_path)
        )
        if self.decision_log_path is not None:
            if not self.decision_log_path.is_absolute():
                self.decision_log_path = REPO_ROOT / self.decision_log_path
            self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.decision_log_path.write_text("", encoding="utf-8")

    def _prune_finished(self, now: float) -> None:
        for sid, items in self._active_by_server.items():
            self._active_by_server[sid] = [x for x in items if x[0] > now + _EPS]

    def _current_horizon(self, now: float) -> float:
        horizon = now
        for items in self._active_by_server.values():
            for finish_s, _, _ in items:
                if finish_s > horizon:
                    horizon = finish_s
        return horizon

    def _effective_weights(self, wpa_profile: WPAProfile) -> dict[str, float]:
        raw: dict[str, float] = {}
        for agent_name in _SCORING_AGENT_NAMES:
            if agent_name in self.disabled_agents:
                raw[agent_name] = 0.0
            else:
                mult = wpa_profile.weight_multipliers.get(agent_name, 1.0)
                raw[agent_name] = max(0.0, self.base_weights[agent_name] * float(mult))
        total = sum(raw.values())
        if total <= 0.0:
            active = [a for a in _SCORING_AGENT_NAMES if a not in self.disabled_agents]
            return {a: (1.0 / len(active) if a in active else 0.0) for a in _SCORING_AGENT_NAMES}
        return {a: raw[a] / total for a in _SCORING_AGENT_NAMES}

    def _order_tasks(self, pending_tasks: list[TaskSpec], tracker: ResourceTracker) -> list[TaskSpec]:
        if self.queue_policy == "strict_fifo":
            return select_eligible_tasks(pending_tasks, tracker, "strict_fifo")
        if self.queue_order == "edf":
            return sorted(
                pending_tasks,
                key=lambda t: compute_deadline_s(
                    t.arrival_s, t.duration_s, t.priority, sla_cfg=self.sla_config
                ),
            )
        return list(pending_tasks)

    def _write_decision_entry(self, entry: dict[str, Any], log_fh: Any) -> None:
        if log_fh is not None:
            log_fh.write(json.dumps(entry) + "\n")

    def schedule(
        self,
        pending_tasks: list[TaskSpec],
        tracker: ResourceTracker,
        now: float,
    ) -> list[tuple[TaskSpec, str]]:
        self._prune_finished(now)
        batch_view = _BatchTrackerView(tracker)
        all_specs = [batch_view.spec(sid) for sid in batch_view.server_ids]
        max_c = max(batch_view._avail_c.values())
        max_m = max(batch_view._avail_m.values())
        if max_c <= _EPS or max_m <= _EPS:
            return []

        ordered_tasks = self._order_tasks(pending_tasks, tracker)
        if not ordered_tasks:
            return []

        decisions: list[tuple[TaskSpec, str]] = []
        state: ClusterState | None = None

        log_fh = (
            self.decision_log_path.open("a", encoding="utf-8")
            if self.decision_log_path is not None
            else None
        )
        try:
            for task in ordered_tasks:
                if task.cpu_cores > max_c + _EPS or task.memory_gb > max_m + _EPS:
                    if self.queue_policy == "strict_fifo":
                        break
                    continue

                if state is None:
                    running_snapshot = {
                        sid: tuple(self._active_by_server.get(sid, ()))
                        for sid in batch_view.server_ids
                    }
                    state = ClusterState(
                        now=now,
                        tracker=batch_view,
                        carbon_intensities=self.carbon_intensities,
                        carbon_month=self.carbon_month,
                        sla_config=self.sla_config,
                        cluster_horizon_s=self._current_horizon(now),
                        running_tasks_by_server=running_snapshot,
                    )

                # Hard feasibility constraint (DRAA always filters infeasible servers)
                draa_out = self.draa.score(task, all_specs, state)
                feasible_ids = list(draa_out.scores.keys())
                if not feasible_ids:
                    if self.queue_policy == "strict_fifo":
                        break
                    continue

                feasible_specs = [batch_view.spec(sid) for sid in feasible_ids]

                if "WPA" in self.disabled_agents:
                    wpa_profile = WPAProfile(
                        cpu_class="disabled",
                        duration_class="disabled",
                        profile_name="disabled",
                        weight_multipliers={a: 1.0 for a in _SCORING_AGENT_NAMES},
                        reason="WPA disabled (ablation); using base weights",
                    )
                else:
                    wpa_profile = self.wpa.classify(task)

                weights = self._effective_weights(wpa_profile)

                if "DRAA" in self.disabled_agents:
                    draa_logged = AgentOutput(
                        scores={sid: 0.0 for sid in feasible_ids},
                        reason="DRAA scoring disabled (ablation); feasibility filter active",
                    )
                else:
                    draa_logged = draa_out

                eoa_out = (
                    AgentOutput({sid: 0.0 for sid in feasible_ids}, "EOA disabled (ablation)")
                    if "EOA" in self.disabled_agents
                    else self.eoa.score(task, feasible_specs, state)
                )
                cera_out = (
                    AgentOutput({sid: 0.0 for sid in feasible_ids}, "CERA disabled (ablation)")
                    if "CERA" in self.disabled_agents
                    else self.cera.score(task, feasible_specs, state)
                )
                lma_out = (
                    AgentOutput({sid: 0.0 for sid in feasible_ids}, "LMA disabled (ablation)")
                    if "LMA" in self.disabled_agents
                    else self.lma.score(task, feasible_specs, state)
                )

                # LMA hard veto: keep only deadline-safe servers if at least one exists
                lma_veto_applied = False
                if "LMA" not in self.disabled_agents:
                    safe_ids = [sid for sid in feasible_ids if lma_out.scores.get(sid, 0.0) > 0.0]
                    if safe_ids:
                        lma_veto_applied = len(safe_ids) < len(feasible_ids)
                        candidate_ids = safe_ids
                    else:
                        candidate_ids = feasible_ids
                else:
                    candidate_ids = feasible_ids

                total_scores: dict[str, float] = {}
                for sid in candidate_ids:
                    total_scores[sid] = (
                        weights["DRAA"] * draa_logged.scores.get(sid, 0.0)
                        + weights["EOA"] * eoa_out.scores.get(sid, 0.0)
                        + weights["CERA"] * cera_out.scores.get(sid, 0.0)
                        + weights["LMA"] * lma_out.scores.get(sid, 0.0)
                    )

                ranked_ids = sorted(
                    candidate_ids,
                    key=lambda sid: (-round(total_scores[sid], 12), sid),
                )
                chosen_sid = ranked_ids[0]
                runner_up = ranked_ids[1] if len(ranked_ids) > 1 else None

                batch_view.reserve(chosen_sid, task.cpu_cores, task.memory_gb)
                finish_s = now + task.duration_s / batch_view.spec(chosen_sid).speed_factor
                self._active_by_server.setdefault(chosen_sid, []).append(
                    (finish_s, task.cpu_cores, task.memory_gb)
                )
                decisions.append((task, chosen_sid))
                max_c = max(batch_view._avail_c.values())
                max_m = max(batch_view._avail_m.values())
                state = None

                if log_fh is not None:
                    self._write_decision_entry(
                        {
                            "task_id": f"{task.job_id}:{task.task_index}",
                            "job_id": task.job_id,
                            "task_index": task.task_index,
                            "time": now,
                            "wpa_profile": wpa_profile.profile_name,
                            "agent_scores": {
                                "DRAA": draa_logged.scores,
                                "EOA": eoa_out.scores,
                                "CERA": cera_out.scores,
                                "LMA": lma_out.scores,
                            },
                            "agent_reasons": {
                                "WPA": wpa_profile.reason,
                                "DRAA": draa_logged.reason,
                                "EOA": eoa_out.reason,
                                "CERA": cera_out.reason,
                                "LMA": lma_out.reason,
                            },
                            "weights": weights,
                            "total_scores": total_scores,
                            "lma_veto_applied": lma_veto_applied,
                            "chosen_server": chosen_sid,
                            "runner_up": runner_up,
                        },
                        log_fh,
                    )
        finally:
            if log_fh is not None:
                log_fh.close()

        return decisions
