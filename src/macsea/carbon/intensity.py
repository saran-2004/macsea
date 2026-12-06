"""Monthly Ember carbon intensity lookup and emissions accounting (gCO2).

Strictly uses Ember monthly grid carbon intensity (``gCO2/kWh``); never synthesizes
hourly values.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from macsea.data.loaders import load_data_config
from macsea.energy.power_model import ClusterEnergyReport


@dataclass(frozen=True)
class ServerCarbonBreakdown:
    """Carbon emissions for a single server over a simulation run."""

    server_id: str
    region: str
    month: str
    intensity_gco2_kwh: float
    energy_kwh: float
    carbon_gco2: float


@dataclass(frozen=True)
class ClusterCarbonReport:
    """Cluster-wide carbon emissions report."""

    month: str
    intensities_by_region: dict[str, float]
    by_server: dict[str, ServerCarbonBreakdown]
    total_carbon_gco2: float


def get_default_carbon_month() -> str:
    """Read the default carbon month (e.g. ``2026-04``) from ``config/data.yaml``."""
    cfg = load_data_config()
    return str(cfg["carbon"]["month"])


def get_monthly_intensities(
    carbon_df: pd.DataFrame,
    month: str | None = None,
) -> dict[str, float]:
    """Return ``{region: gCO2_per_kWh}`` for the specified ``YYYY-MM`` month."""
    target_month = month if month is not None else get_default_carbon_month()
    sub = carbon_df[carbon_df["year_month"] == target_month]
    if sub.empty:
        raise KeyError(f"No monthly Ember carbon data found for month {target_month!r}")
    return {
        str(row.area): float(row.co2_intensity_gco2_kwh)
        for row in sub.itertuples(index=False)
    }


def compute_cluster_carbon(
    energy_report: ClusterEnergyReport,
    carbon_df: pd.DataFrame,
    month: str | None = None,
) -> ClusterCarbonReport:
    """Compute ``carbon_g = energy_kwh * intensity_gco2_kwh`` per server and cluster total."""
    target_month = month if month is not None else get_default_carbon_month()
    intensities = get_monthly_intensities(carbon_df, month=target_month)

    by_server: dict[str, ServerCarbonBreakdown] = {}
    for sid, eb in energy_report.by_server.items():
        if eb.region not in intensities:
            raise KeyError(
                f"Missing carbon intensity for server {sid!r} region {eb.region!r} "
                f"in month {target_month!r}"
            )
        intensity = intensities[eb.region]
        carbon_g = eb.total_energy_kwh * intensity
        by_server[sid] = ServerCarbonBreakdown(
            server_id=sid,
            region=eb.region,
            month=target_month,
            intensity_gco2_kwh=intensity,
            energy_kwh=eb.total_energy_kwh,
            carbon_gco2=carbon_g,
        )

    total_carbon = sum(b.carbon_gco2 for b in by_server.values())
    return ClusterCarbonReport(
        month=target_month,
        intensities_by_region=intensities,
        by_server=by_server,
        total_carbon_gco2=total_carbon,
    )
