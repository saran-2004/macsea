"""Dynamic Resource Allocation Agent (DRAA): feasibility and post-placement headroom."""

from __future__ import annotations

from macsea.agents.base import AgentOutput, ClusterState
from macsea.sim.models import ServerSpec, TaskSpec


class DynamicResourceAllocationAgent:
    """Filters to currently feasible servers and scores by remaining resource headroom."""

    name = "DRAA"

    def score(
        self,
        task: TaskSpec,
        candidate_servers: list[ServerSpec],
        state: ClusterState,
    ) -> AgentOutput:
        scores: dict[str, float] = {}
        excluded: list[str] = []

        for srv in candidate_servers:
            sid = srv.server_id
            if not state.tracker.can_fit(sid, task.cpu_cores, task.memory_gb):
                excluded.append(sid)
                continue

            rem_cpu_frac = max(0.0, state.tracker.available_cores(sid) - task.cpu_cores) / srv.cpu_cores
            rem_mem_frac = max(0.0, state.tracker.available_memory_gb(sid) - task.memory_gb) / srv.memory_gb
            headroom = max(0.0, min(1.0, 0.5 * (rem_cpu_frac + rem_mem_frac)))
            scores[sid] = headroom

        if not scores:
            return AgentOutput(scores={}, reason="No feasible servers with available CPU+memory")

        best_sid = max(scores, key=lambda s: (scores[s], -ord(s[0])))
        reason = (
            f"{len(scores)}/{len(candidate_servers)} feasible; "
            f"max headroom on {best_sid} ({scores[best_sid]:.3f})"
        )
        return AgentOutput(scores=scores, reason=reason)
