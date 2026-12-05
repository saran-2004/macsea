# Legacy MACSEA Prototype (Archived — Results NOT Valid)

This directory archives the initial prototype code, dashboards, figures, and CSV outputs (`coordinator.py`, `dashboard.py`, `templates/`, `baselines/`, `experiments/`, `figures/`, `data/job_simulator.py`, and `results/`). Nothing in this archive was deleted; it was preserved here for provenance.

> **WARNING — RESULTS ARE NOT VALID FOR SCIENTIFIC USE**
>
> Do **not** cite, plot, or reuse outputs in `legacy/results/` or `legacy/figures/` as MACSEA experimental results. Specific issues identified during the Phase 1 audit (`docs/audit.md`) include:
>
> 1. **Hardcoded carbon intensities in baselines**: `legacy/baselines/heft.py` (`350 gCO2/kWh`), `min_min.py` (`380 gCO2/kWh`), and `round_robin.py` (`420 gCO2/kWh`) hardcode carbon intensity constants and fixed utilization percentages (`45.0%`, `42.0%`, `38.0%`).
> 2. **Fabricated baseline multipliers**: `legacy/figures/plot_results.py` generates baseline comparison numbers (`Round Robin`, `HEFT`, `Min-Min`, `DQN`) by multiplying MACSEA's means by arbitrary constants (`1.55x`, `1.75x`, etc.) and setting hardcoded SLA percentages (`72%`, `85%`, `78%`, `91%`).
> 3. **Synthetic hourly carbon**: `legacy/figures/agents/cera.py` and `legacy/dashboard.py` depended on a synthetic 24-hour curve with Gaussian noise (`data/historical_carbon.py` in commit `HEAD`) rather than Ember monthly intensity data.
> 4. **Synthetic workload / heuristic durations**: `legacy/data/job_simulator.py` generated synthetic jobs (`workload_100.json`), and `legacy/figures/agents/lma.py` used constant per-task latencies (`2.5 + 10.0 + 0.8 + 0.5 = 13.8 s`).

All validated Phase 1+ simulation code lives under `src/macsea/`, `config/`, `tests/`, and `data/`.
