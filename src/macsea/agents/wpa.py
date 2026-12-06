"""Workload Profiling Agent (WPA): classifies tasks and outputs coordinator weights."""

from __future__ import annotations

from dataclasses import dataclass

from macsea.sim.models import TaskSpec


@dataclass(frozen=True)
class WPAProfile:
    """Task classification and weight multipliers produced by WPA (never scores servers)."""

    cpu_class: str
    duration_class: str
    profile_name: str
    weight_multipliers: dict[str, float]
    reason: str


DEFAULT_PROFILES: dict[str, dict[str, float]] = {
    "short_small": {"DRAA": 0.8, "EOA": 0.9, "CERA": 1.0, "LMA": 1.6},
    "short_medium": {"DRAA": 1.0, "EOA": 0.9, "CERA": 1.0, "LMA": 1.5},
    "short_large": {"DRAA": 1.2, "EOA": 1.0, "CERA": 1.0, "LMA": 1.4},
    "long_small": {"DRAA": 0.8, "EOA": 1.2, "CERA": 1.5, "LMA": 0.9},
    "long_medium": {"DRAA": 1.0, "EOA": 1.2, "CERA": 1.4, "LMA": 0.9},
    "long_large": {"DRAA": 1.2, "EOA": 1.2, "CERA": 1.4, "LMA": 0.9},
}


class WorkloadPlanningAgent:
    """Classifies each task by CPU request and duration to select a weight profile."""

    name = "WPA"

    def __init__(
        self,
        small_max_cores: float = 2.0,
        medium_max_cores: float = 8.0,
        short_max_s: float = 400.0,
        profiles: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.small_max_cores = float(small_max_cores)
        self.medium_max_cores = float(medium_max_cores)
        self.short_max_s = float(short_max_s)
        self.profiles = profiles if profiles is not None else DEFAULT_PROFILES

    def classify(self, task: TaskSpec) -> WPAProfile:
        """Classify ``task`` as small/medium/large × short/long and return weight multipliers."""
        if task.cpu_cores <= self.small_max_cores:
            cpu_cls = "small"
        elif task.cpu_cores <= self.medium_max_cores:
            cpu_cls = "medium"
        else:
            cpu_cls = "large"

        dur_cls = "short" if task.duration_s <= self.short_max_s else "long"
        profile_name = f"{dur_cls}_{cpu_cls}"
        mults = dict(self.profiles.get(profile_name, {"DRAA": 1.0, "EOA": 1.0, "CERA": 1.0, "LMA": 1.0}))
        reason = (
            f"Classified {profile_name} (cpu={task.cpu_cores:.2f}c, dur={task.duration_s:.1f}s)"
        )
        return WPAProfile(
            cpu_class=cpu_cls,
            duration_class=dur_cls,
            profile_name=profile_name,
            weight_multipliers=mults,
            reason=reason,
        )
