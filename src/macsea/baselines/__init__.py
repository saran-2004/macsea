"""Carbon-unaware baseline schedulers and registry for MACSEA."""

from __future__ import annotations

from macsea.baselines.base import QueuePolicy
from macsea.baselines.extrema import MaxMinScheduler, MinMinScheduler
from macsea.baselines.first_fit import FirstFitScheduler
from macsea.baselines.heft import HEFTScheduler
from macsea.baselines.round_robin import RoundRobinScheduler
from macsea.sim.engine import Scheduler

_SCHEDULER_REGISTRY = {
    "firstfit": ("FirstFit", FirstFitScheduler),
    "first_fit": ("FirstFit", FirstFitScheduler),
    "roundrobin": ("RoundRobin", RoundRobinScheduler),
    "round_robin": ("RoundRobin", RoundRobinScheduler),
    "minmin": ("MinMin", MinMinScheduler),
    "min_min": ("MinMin", MinMinScheduler),
    "maxmin": ("MaxMin", MaxMinScheduler),
    "max_min": ("MaxMin", MaxMinScheduler),
    "heft": ("EFT (HEFT w/o DAG)", HEFTScheduler),
    "eft": ("EFT (HEFT w/o DAG)", HEFTScheduler),
    "eft_(heft_w/o_dag)": ("EFT (HEFT w/o DAG)", HEFTScheduler),
}

DEFAULT_BASELINES: tuple[str, ...] = ("FirstFit", "RoundRobin", "MinMin", "MaxMin", "HEFT")


def build_scheduler(name: str, queue_policy: QueuePolicy = "non_blocking_fifo") -> Scheduler:
    """Instantiate a registered baseline scheduler by name."""
    key = name.strip().lower().replace("-", "_")
    if key not in _SCHEDULER_REGISTRY:
        raise ValueError(
            f"Unknown scheduler {name!r}; expected one of {list(DEFAULT_BASELINES)}"
        )
    _, cls = _SCHEDULER_REGISTRY[key]
    return cls(queue_policy=queue_policy)


__all__ = [
    "DEFAULT_BASELINES",
    "FirstFitScheduler",
    "HEFTScheduler",
    "MaxMinScheduler",
    "MinMinScheduler",
    "QueuePolicy",
    "RoundRobinScheduler",
    "build_scheduler",
]
