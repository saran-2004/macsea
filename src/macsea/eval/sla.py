"""Priority-tiered SLA deadline and violation evaluation.

Deadlines follow ``deadline_s = arrival_s + k * duration_s``, where slack multiplier ``k``
by Google priority tier (``k=2`` for ``priority >= 9``, ``k=3`` for ``2 <= priority <= 8``,
``k=5`` for ``0 <= priority <= 1``) is documented as an ASSUMPTION in
``config/assumptions.yaml`` and configured in ``config/data.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass

from macsea.data.loaders import load_data_config
from macsea.sim.models import TaskRecord


@dataclass(frozen=True)
class SlaConfig:
    """Priority-tier deadline slack multipliers (ASSUMPTION)."""

    k_high: float = 2.0    # priority >= 9
    k_medium: float = 3.0  # 2 <= priority <= 8
    k_low: float = 5.0     # priority <= 1


@dataclass(frozen=True)
class SlaReport:
    """Task-level SLA evaluation summary."""

    evaluated_tasks: int
    violations: int
    sla_violation_pct: float
    sla_compliance_pct: float


def load_sla_config() -> SlaConfig:
    """Load SLA multipliers from ``config/data.yaml``."""
    cfg = load_data_config()
    sla_cfg = cfg.get("sla", {})
    return SlaConfig(
        k_high=float(sla_cfg.get("k_high", 2.0)),
        k_medium=float(sla_cfg.get("k_medium", 3.0)),
        k_low=float(sla_cfg.get("k_low", 5.0)),
    )


def get_sla_multiplier(priority: int, sla_cfg: SlaConfig | None = None) -> float:
    """Return deadline slack multiplier ``k`` for a Google trace integer priority."""
    cfg = sla_cfg if sla_cfg is not None else load_sla_config()
    if priority >= 9:
        return cfg.k_high
    if priority >= 2:
        return cfg.k_medium
    return cfg.k_low


def compute_deadline_s(
    arrival_s: float,
    duration_s: float,
    priority: int,
    sla_cfg: SlaConfig | None = None,
) -> float:
    """Compute ``arrival_s + k * duration_s``."""
    k = get_sla_multiplier(priority, sla_cfg=sla_cfg)
    return float(arrival_s) + k * float(duration_s)


def evaluate_sla(
    tasks: tuple[TaskRecord, ...] | list[TaskRecord],
    sla_cfg: SlaConfig | None = None,
) -> SlaReport:
    """Evaluate ``% tasks finishing after deadline`` over completed tasks."""
    cfg = sla_cfg if sla_cfg is not None else load_sla_config()
    completed = [t for t in tasks if t.status == "COMPLETED" and t.finish_s is not None]
    if not completed:
        return SlaReport(
            evaluated_tasks=0,
            violations=0,
            sla_violation_pct=0.0,
            sla_compliance_pct=100.0,
        )

    violations = 0
    for t in completed:
        deadline = compute_deadline_s(t.arrival_s, t.duration_s, t.priority, sla_cfg=cfg)
        if t.finish_s > deadline + 1e-9:  # type: ignore[operator]
            violations += 1

    violation_pct = (violations / len(completed)) * 100.0
    return SlaReport(
        evaluated_tasks=len(completed),
        violations=violations,
        sla_violation_pct=violation_pct,
        sla_compliance_pct=100.0 - violation_pct,
    )
