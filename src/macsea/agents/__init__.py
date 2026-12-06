"""MACSEA specialized scheduling agents."""

from macsea.agents.base import AgentOutput, ClusterState, ScoringAgent, marginal_energy_kwh
from macsea.agents.cera import CarbonReductionAgent
from macsea.agents.draa import DynamicResourceAllocationAgent
from macsea.agents.eoa import EnergyOptimizationAgent
from macsea.agents.lma import LatencyManagementAgent
from macsea.agents.wpa import WorkloadPlanningAgent, WPAProfile

__all__ = [
    "AgentOutput",
    "CarbonReductionAgent",
    "ClusterState",
    "DynamicResourceAllocationAgent",
    "EnergyOptimizationAgent",
    "LatencyManagementAgent",
    "ScoringAgent",
    "WPAProfile",
    "WorkloadPlanningAgent",
    "marginal_energy_kwh",
]
