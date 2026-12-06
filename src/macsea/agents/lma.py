"""Latency Management Agent (LMA): predicted finish time vs SLA deadline."""

from __future__ import annotations

from macsea.agents.base import AgentOutput, ClusterState
from macsea.eval.sla import compute_deadline_s
from macsea.sim.models import ServerSpec, TaskSpec

_EPS = 1e-9


class LatencyManagementAgent:
    """Scores candidate servers by SLA slack; servers missing the deadline score 0."""

    name = "LMA"

    def score(
        self,
        task: TaskSpec,
        candidate_servers: list[ServerSpec],
        state: ClusterState,
    ) -> AgentOutput:
        if not candidate_servers:
            return AgentOutput(scores={}, reason="No candidate servers provided")

        deadline_s = compute_deadline_s(
            task.arrival_s, task.duration_s, task.priority, sla_cfg=state.sla_config
        )
        total_budget_s = max(deadline_s - task.arrival_s, _EPS)

        scores: dict[str, float] = {}
        slacks: dict[str, float] = {}
        safe_count = 0

        for srv in candidate_servers:
            sid = srv.server_id
            wait_s = state.predict_queue_wait_s(sid, task)
            if wait_s == float("inf"):
                scores[sid] = 0.0
                slacks[sid] = float("-inf")
                continue

            exec_s = task.duration_s / srv.speed_factor
            pred_finish = state.now + wait_s + exec_s
            slack = deadline_s - pred_finish
            slacks[sid] = slack

            if slack < -_EPS:
                scores[sid] = 0.0
            else:
                safe_count += 1
                slack_ratio = min(1.0, max(0.0, slack / total_budget_s))
                scores[sid] = 0.05 + 0.95 * slack_ratio

        if safe_count == 0:
            reason = f"All {len(candidate_servers)} servers miss deadline ({deadline_s:.1f}s)"
        else:
            best_sid = max(scores, key=lambda s: (scores[s], s))
            reason = (
                f"{safe_count}/{len(candidate_servers)} deadline-safe; "
                f"best slack {slacks[best_sid]:.1f}s on {best_sid}"
            )
        return AgentOutput(scores=scores, reason=reason)
