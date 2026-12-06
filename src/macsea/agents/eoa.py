"""Energy Optimization Agent (EOA): marginal energy using active+idle model & speed."""

from __future__ import annotations

from macsea.agents.base import (
    AgentOutput,
    ClusterState,
    marginal_energy_kwh,
    normalize_lower_is_better,
)
from macsea.sim.models import ServerSpec, TaskSpec


class EnergyOptimizationAgent:
    """Scores candidate servers by lowest marginal energy (kWh)."""

    name = "EOA"

    def score(
        self,
        task: TaskSpec,
        candidate_servers: list[ServerSpec],
        state: ClusterState,
    ) -> AgentOutput:
        if not candidate_servers:
            return AgentOutput(scores={}, reason="No candidate servers provided")

        energies_kwh = {
            srv.server_id: marginal_energy_kwh(task, srv, state)
            for srv in candidate_servers
        }
        scores = normalize_lower_is_better(energies_kwh)
        best_sid = min(energies_kwh, key=lambda s: (energies_kwh[s], s))
        worst_sid = max(energies_kwh, key=lambda s: (energies_kwh[s], s))
        reason = (
            f"Lowest marginal energy on {best_sid} ({energies_kwh[best_sid]*1000:.3f} Wh) "
            f"vs {worst_sid} ({energies_kwh[worst_sid]*1000:.3f} Wh)"
        )
        return AgentOutput(scores=scores, reason=reason)
