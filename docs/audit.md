# MACSEA Repository & Data Audit (Phase 1)

Audit performed on `c:\Users\kamar\Documents\macsea` prior to Phase 1 implementation.

---

## 1. Environment & Git Status Observations

- **Python / Test Runner**: `py -0p` lists only Python 3.12.4 (`C:\Python312\python.exe`); Python 3.11 is not installed on `PATH`, and `pytest` is not currently installed in `C:\Python312\python.exe` (`ModuleNotFoundError: No module named 'pytest'`).
- **Git Working Tree vs `HEAD` (`0fa8cf7`)**:
  - Uncommitted deletions in working tree: `agents/{cera,draa,eoa,lma,monitor,wpa}.py` (moved to `figures/agents/`), `data/google_trace_loader.py`, `data/google_trace_workload.json`, `data/historical_carbon.py`, `data/historical_carbon_IN_SO.json`, `data/workload_100.json`.
  - Untracked files/directories in working tree: `data/google_trace/task_events_uncompressed.csv`, `data/india_carbon_intensity.csv`, `data/monthly_full_release_long_format.csv`, `data/processed_jobs.csv`, `data/servers.csv`, `figures/agents/`.
  - Because `agents/` and `data/historical_carbon.py` / `data/workload_100.json` were removed/moved, existing scripts (`coordinator.py`, `dashboard.py`, `experiments/run_macsea.py`, `baselines/*.py`) currently fail to import or locate input files if run as-is.

---

## 2. Repository File Inventory

### Root & Config
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `.gitignore` | 86 | Ignores `__pycache__/`, `*.pyc`, `.env`, `results/*.csv`. |
| `requirements.txt` | 0 | Empty file; no dependencies pinned. |
| `coordinator.py` | 4,006 | Legacy Ray pipeline runner importing `agents.{wpa,eoa,cera,lma,draa}` and executing a hardcoded sample `JOB-001`. Broken import path because `agents/` was moved to `figures/agents/`. |
| `dashboard.py` | 7,371 | Flask + Socket.IO web dashboard (`http://localhost:5000`) serving `templates/dashboard.html`, `/api/baselines`, `/api/carbon_forecast`, and running `run_macsea_live` via Ray. References deleted `data/historical_carbon.py` and `data/workload_100.json` and moved `agents/`. |

### `src/` (Empty Placeholders)
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `src/main.py` | 0 | Empty placeholder file. |
| `src/scheduler.py` | 0 | Empty placeholder file. |
| `src/worker.py` | 0 | Empty placeholder file. |
| `src/macsea/` | — | Target package tree (`data,sim,energy,carbon,baselines,agents,coordinator,eval`) does not exist yet. |

### `data/`
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `data/processed_jobs.csv` | 165,203 | Aggregated job table (4,895 jobs) derived from `task_events` (audited in §3.1). |
| `data/servers.csv` | 75 | 5-server cluster capacity table (`S1`–`S5`) with `cpu` and `memory` (audited in §3.2). |
| `data/monthly_full_release_long_format.csv` | 64,803,535 | Ember global monthly electricity & emissions long-format CSV (audited in §3.3). |
| `data/india_carbon_intensity.csv` | 1,679 | 88-row monthly CO2 intensity CSV for India extracted from Ember (audited in §3.4). |
| `data/google_trace/task_events.csv.gz` | 4,139,742 | Compressed Google Cluster Trace 2011 `task_events` slice (450,146 rows, headerless; audited in §3.5). |
| `data/google_trace/task_events_uncompressed.csv` | 50,250,889 | Uncompressed copy of `task_events.csv.gz` with an added numeric index header row `0,1,...,12` (450,147 lines total; audited in §3.5). |
| `data/job_simulator.py` | 6,403 | Legacy synthetic workload generator (`TASK_TEMPLATES`, `DEADLINE_RANGES`, random task durations) that writes `data/workload_100.json`. |
| `data/data/` | — | Empty directory. |

### `figures/` & `figures/agents/` (Legacy Ray Prototype Agents & Plots)
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `figures/agents/wpa.py` | 2,277 | Ray actor `WorkflowPlanningAgent`: sorts tasks by `priority` ascending and picks first task as `critical_task`. |
| `figures/agents/eoa.py` | 3,187 | Ray actor `EnergyOptimizationAgent`: picks resource minimizing `watts * duration / speed` over 4 hardcoded profiles (`GPU-A100`, `GPU-V100`, `CPU-Large`, `CPU-Small`). |
| `figures/agents/cera.py` | 5,461 | Ray actor `CarbonReductionAgent`: imports deleted `data.historical_carbon` (which in `HEAD` contained a hardcoded 24h profile + Gaussian noise claiming Ember IN-SO 2024) and selects min-carbon hour slot within deadline window. |
| `figures/agents/lma.py` | 4,398 | Ray actor `LatencyManagementAgent`: checks SLA slack using hardcoded constant task latencies (`l_queue=2.5`, `l_exec=10.0`, `l_network=0.8`, `l_overhead=0.5` s) independent of task duration or resource. |
| `figures/agents/draa.py` | 5,668 | Ray actor `DynamicResourceAllocationAgent`: emits `SCALE_UP` / `SCALE_DOWN` / `HOLD` against hardcoded static resource utilizations (`0.85`, `0.60`, `0.40`, `0.20`) and assumes 5 min/task cost. |
| `figures/agents/monitor.py` | 6,066 | Ray actor `MonitoringAgent`: reads live local machine `psutil` CPU/RAM/disk stats and estimates laptop energy with hardcoded `idle=8W`, `TDP=35W`. |
| `figures/plot_real_comparison.py` | 4,927 | Plots 2x2 comparison bar charts from `results/*.csv` into `figures/macsea_real_comparison.png`. |
| `figures/plot_results.py` | 5,695 | Legacy plotting script that fabricates baseline comparisons as hardcoded multipliers of MACSEA's means (`1.55x`, `1.75x`, etc.) and fixed SLAs (`72%`, `85%`, `78%`, `91%`). |
| `figures/macsea_comparison.png` | 222,559 | Output image generated by `plot_results.py`. |
| `figures/macsea_real_comparison.png` | 177,953 | Output image generated by `plot_real_comparison.py`. |

### `baselines/`
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `baselines/heft.py` | 5,968 | Legacy HEFT baseline over `data/workload_100.json` and 4 hardcoded resources; hardcodes carbon intensity at `350 gCO2/kWh` and `avg_utilization = 45.0`. |
| `baselines/min_min.py` | 5,024 | Legacy Min-Min baseline; hardcodes carbon intensity at `380 gCO2/kWh` and `avg_utilization = 42.0`. |
| `baselines/round_robin.py` | 5,262 | Legacy Round-Robin baseline; hardcodes carbon intensity at `420 gCO2/kWh` and `avg_utilization = 38.0`. |

### `experiments/`
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `experiments/run_macsea.py` | 6,200 | Legacy experiment runner over `data/workload_100.json` using Ray actors, writing `results/macsea_results.csv`. |
| `experiments/energy_test.py` | 922 | Standalone local hardware check (`psutil` + `pynvml`) printing CPU, RAM, and NVIDIA GPU power/utilization. |

### `results/`
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `results/macsea_results.csv` | 10,230 | 100-row legacy output (16 columns) from `experiments/run_macsea.py`. |
| `results/heft_results.csv` | 8,940 | 100-row legacy output (13 columns) from `baselines/heft.py`. |
| `results/min_min_results.csv` | 8,927 | 100-row legacy output (13 columns) from `baselines/min_min.py`. |
| `results/round_robin_results.csv` | 8,938 | 100-row legacy output (13 columns) from `baselines/round_robin.py`. |

### `templates/` & Other Empty Directories
| Path | Size (bytes) | What it does / Status |
|---|---|---|
| `templates/dashboard.html` | 27,970 | HTML/Chart.js/Socket.IO UI for `dashboard.py` (contains hardcoded `↓33%` / `↓58%` display badges in comparison table). |
| `logs/` | — | Empty directory. |
| `predictive/` | — | Empty directory. |

*(Deleted in working tree but still in git `HEAD`, not loaded by active code: `data/google_trace_loader.py` which synthesized task durations as `max(5, min(300, cpu_req * 200 + 10))`, and `data/historical_carbon.py` which synthesized hourly values from a hardcoded table + Gaussian noise.)*

---

## 3. Dataset Inspection

### 3.1 `data/processed_jobs.csv`
- **Row count**: 4,895 rows (0 duplicate `job_id`s, 0 missing/NaN values across all 5 columns).
- **Columns, types, ranges, and units**:

| Column | Dtype | Missing | Min | 25% | 50% | 75% | Max | Mean ± Std | Unit / Meaning |
|---|---|---|---|---|---|---|---|---|---|
| `job_id` | `int64` | 0 | `3418309` | `5.0958e9` | `6.1276e9` | `6.2388e9` | `6.2520e9` | — | Google Cluster Trace 2011 job ID |
| `avg_cpu` | `float64` | 0 | `0.0000` | `0.006248` | `0.031250` | `0.062500` | `0.500000` | `0.042800 ± 0.046708` | Normalized Google trace CPU request (0–1 scale, relative to largest trace machine) |
| `avg_memory` | `float64` | 0 | `0.0000` | `0.004662` | `0.015900` | `0.039790` | `0.955100` | `0.030379 ± 0.046659` | Normalized Google trace memory request (0–1 scale, relative to largest trace machine) |
| `num_tasks` | `int64` | 0 | `1` | `2` | `3` | `6` | `46037` | `91.96 ± 844.02` | Count (see anomaly below) |
| `priority` | `int64` | 0 | `0` | `1` | `9` | `9` | `11` | `5.86 ± 3.98` | Google trace scheduling priority tier |

- **Priority distribution**: `{0: 488, 1: 1011, 2: 426, 8: 355, 9: 2165, 10: 446, 11: 4}`.
- **Key anomalies / provenance findings (verified against `task_events_uncompressed.csv`)**:
  1. `avg_cpu` and `avg_memory` match the mean of `cpu_request` and `memory_request` across **all event rows** of each `job_id` in `task_events` (max absolute diff `9.89e-17`), not just `SUBMIT` events.
  2. `num_tasks` matches the **total `task_events` row count** per `job_id` (`4895/4895` exact match), **not** the number of distinct `task_index` values (which only matches `11/4895` jobs).
  3. **Zero values**: 142 jobs have `avg_cpu == 0.0` and 3 jobs have `avg_memory == 0.0`.
  4. **Missing timing**: `processed_jobs.csv` contains no arrival time, schedule time, finish time, or duration columns.

### 3.2 `data/servers.csv`
- **Row count**: 5 rows, 3 columns, 0 missing values.
- **Contents**:

| `server_id` (`object`) | `cpu` (`int64`) | `memory` (`int64`) |
|---|---|---|
| `S1` | 16 | 64 |
| `S2` | 16 | 64 |
| `S3` | 32 | 128 |
| `S4` | 32 | 128 |
| `S5` | 64 | 256 |

- **Notes & gaps**:
  - Units are not declared in the CSV header (implicitly vCPUs/physical cores and GiB/GB RAM; ratio is 4 GB RAM per CPU core across all 5 servers).
  - No server power parameters (`idle_watts`, `peak_watts`), no grid region assignment, and no hardware model/SPECpower reference exist in `servers.csv`.

### 3.3 `data/monthly_full_release_long_format.csv` (Ember Monthly Release)
- **Shape**: 511,204 rows × 18 columns.
- **Columns & missing counts**:
  - Complete (0 missing): `Area` (`object`), `Date` (`object`, `DD/MM/YYYY`), `Area type` (`object`), `Category` (`object`), `Subcategory` (`object`), `Variable` (`object`), `Unit` (`object`).
  - Missing in 57,089 rows (all corresponding to `Area type == "Region"` aggregates): `ISO 3 code` (`object`), `Continent` (`object`), `Ember region` (`object`), `EU` (`float64`), `OECD` (`float64`), `G20` (`float64`), `G7` (`float64`), `ASEAN` (`float64`).
  - Numeric value columns: `Value` (`float64`, 1,022 missing overall), `YoY absolute change` (`float64`, 187,318 missing), `YoY % change` (`float64`, 236,166 missing).
- **Coverage**: 98 unique `Area`s (87 `Country or economy`, 11 `Region`); 5 `Category` values; 7 `Subcategory` values; 21 `Variable` values; 5 `Unit` values (`TWh`, `%`, `mtCO2`, `gCO2/kWh`, `EUR/MWh`).
- **`Variable == "CO2 intensity"` subset**:
  - **Row count**: 11,758 rows; **0 missing `Value`s**; **0 date parse failures** (`DD/MM/YYYY`).
  - **Unit**: strictly `gCO2/kWh` (monthly average grid carbon intensity — no hourly values).
  - **Date range & overall value range**: `1999-01-01` to `2026-05-01`; `0.0` to `1071.43 gCO2/kWh` (mean `426.07`).
  - **Candidate regions for Phase 1**:
    - **India**: 88 monthly rows (`2019-01` to `2026-04`), 0 missing, range `580.37`–`749.16 gCO2/kWh` (mean `679.97`).
    - **France** (low-carbon nuclear/renewables contrast): 137 monthly rows (`2015-01` to `2026-05`), 0 missing, range `20.93`–`101.64 gCO2/kWh` (mean `49.91`).
    - **Germany** (mid-transition coal/gas + renewables contrast): 137 monthly rows (`2015-01` to `2026-05`), 0 missing, range `242.85`–`605.62 gCO2/kWh` (mean `420.85`).
    - *(Other available options with 137 rows `2015-01`–`2026-05`: United Kingdom `144.84`–`507.95`, Norway `24.15`–`48.49`, Sweden `17.33`–`33.72`.)*
    - Note: India's series runs `2019-01` through `2026-04` (88 months), whereas France/Germany run `2015-01` through `2026-05` (137 months). The overlapping window is `2019-01`–`2026-04` (88 months).

### 3.4 `data/india_carbon_intensity.csv`
- **Shape**: 88 rows × 2 columns (`Date` `object`, `Value` `float64`), 0 missing values.
- **Range**: `01/01/2019` to `01/04/2026`, `580.37` to `749.16 gCO2/kWh` (mean `679.97`).
- **Verification**: 100% identical to the `Area == "India"` & `Variable == "CO2 intensity"` slice of `data/monthly_full_release_long_format.csv`.

### 3.5 Raw Google Cluster Trace (`data/google_trace/task_events.csv.gz` & `task_events_uncompressed.csv`)
- **Availability**: Both files are present and readable.
  - `task_events.csv.gz`: 450,146 data rows, headerless.
  - `task_events_uncompressed.csv`: 450,147 lines (an extra header row `0,1,2,3,4,5,6,7,8,9,10,11,12` followed by the same 450,146 rows).
- **Schema (13 Google Cluster Trace v2 `task_events` columns)**:
  `timestamp` (microseconds `int64`), `missing_info` (`float64`, 449,855 NaN), `job_id` (`int64`), `task_index` (`int64`), `machine_id` (`float64`, 119,565 NaN), `event_type` (`int64`), `user` (`object`), `scheduling_class` (`int64`), `priority` (`int64`), `cpu_request` (`float64`, 291 NaN), `memory_request` (`float64`, 291 NaN), `disk_request` (`float64`, 291 NaN), `different_machine_constraint` (`float64`, 291 NaN).
- **Timestamp & Event Coverage**:
  - `timestamp` range: `0` to `5,611,086,346` microseconds (`5,611.09 s` ≈ `93.5 minutes`).
  - Unique `job_id`s: **4,895** (100% overlap with `data/processed_jobs.csv`). Unique `(job_id, task_index)` pairs: **190,926**.
  - `event_type` counts: `0` (SUBMIT): `201,491` (of which `144,339` are at `timestamp == 0`, pre-existing/initial jobs); `1` (SCHEDULE): `189,994`; `2` (EVICT): `4,338`; `3` (FAIL): `581`; `4` (FINISH): `43,237` (`t` from `600,046,926` to `5,610,334,076` µs); `5` (KILL): `10,505`.
  - **Duration & arrival availability**:
    - All **4,895** jobs have `SUBMIT (0)` events (arrival timestamps).
    - **4,879** jobs have `SCHEDULE (1)` events.
    - **766 jobs** (covering **43,151** `(job_id, task_index)` pairs) have both `SCHEDULE (1)` and `FINISH (4)` events within the 93.5-minute trace window; for those 43,151 completed tasks, `finish - schedule` ranges from `13.90 s` to `5,360.00 s` (median `406.95 s`, 0 negative values).
    - The remaining **4,129 jobs** do not have `FINISH (4)` events in this trace slice (they were evicted, failed, killed, or remained running beyond `t = 5,611.09 s`).

---

## 4. Key Questions / Decisions Before Implementation

1. **Completed vs. censored jobs in `task_events`**: Since 766 of 4,895 jobs have real `FINISH (4)` timestamps (`duration = finish - schedule`), should the loader filter to the 766 completed jobs (or task-level completed pairs) with exact `finish - schedule` durations, or also expose right-censored / killed jobs separately?
2. **Python version**: Local environment has Python 3.12.4 and no `pytest` installed yet. Confirm if proceeding with Python 3.12 (keeping code 3.11-compatible) and installing `pytest` (+ `pyyaml` if needed) is approved.
3. **Ember contrasting regions**: India (`580.37`–`749.16 gCO2/kWh`) + France (`20.93`–`101.64 gCO2/kWh`) + Germany (`242.85`–`605.62 gCO2/kWh`) give a high/low/medium spread across 88 overlapping months (`2019-01`–`2026-04`). Confirm if these 3 regions are preferred.
