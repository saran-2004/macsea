"""Carbon Emission Reduction Agent (CERA): marginal energy x Ember monthly intensity."""

from __future__ import annotations

from macsea.agents.base import (
    AgentOutput,
    ClusterState,
    marginal_energy_kwh,
    normalize_lower_is_better,
)
from macsea.sim.models import ServerSpec, TaskSpec


class CarbonReductionAgent:
    """Scores candidate servers by lowest marginal carbon emissions (gCO2)."""

    name = "CERA"

    def score(
        self,
        task: TaskSpec,
        candidate_servers: list[ServerSpec],
        state: ClusterState,
    ) -> AgentOutput:
        if not candidate_servers:
            return AgentOutput(scores={}, reason="No candidate servers provided")

        carbon_g: dict[str, float] = {}
        for srv in candidate_servers:
            if srv.region not in state.carbon_intensities:
                raise KeyError(
                    f"Missing Ember monthly carbon intensity for region {srv.region!r} "
                    f"(month={state.carbon_month!r})"
                )
            e_kwh = marginal_energy_kwh(task, srv, state)
            carbon_g[srv.server_id] = e_kwh * state.carbon_intensities[srv.region]

        scores = normalize_lower_is_better(carbon_g)
        best_sid = min(carbon_g, key=lambda s: (carbon_g[s], s))
        best_region = next(s.region for s in candidate_servers if s.server_id == best_sid)
        worst_sid = max(carbon_g, key=lambda s: (carbon_g[s], s))
        reason = (
            f"Lowest marginal carbon on {best_sid} ({best_region}, "
            f"{carbon_g[best_sid]:.3f} gCO2) vs {worst_sid} ({carbon_g[worst_sid]:.3f} gCO2)"
        )
        return AgentOutput(scores=scores, reason=reason)
