# Real-Data Feasibility Report (`real-data` branch)

Read-only evaluation of two public real-world datasets against CausalTwin's core requirements: **time-series data**, **failure/event labels**, **interventions**, and **known ground truth**. (Note: independent i.i.d. datasets such as `lt_interventions_standard_v1` and `wt_validate_v1` were verified to have near-zero lag-1 autocorrelation and do not qualify as time series.)

## Side-by-Side Comparison

| Criterion | Causal Chambers (`wt_changepoints_v1`) | RCAEval (`RE1-OB / re1ob_adservice_cpu_1`) |
| :--- | :--- | :--- |
| **Time series?** | **Yes** — 10 continuous wind-tunnel runs (`dt = 0.1515 s`, `ac1 = 0.995` on `load_in`, `1.000` on `rpm_in`) | **Yes** — 4,201 continuous 1-second steps (`dt = 1.0 s`, 70 minutes) |
| **Has events?** | **No** — `flag = 0` everywhere; no binary failure or anomaly event column | **Yes** — `inject_time.txt` splits 2,100 normal steps before and 2,101 faulty steps after fault injection |
| **Has interventions?** | **Yes** — 10 step changes per run setting `load_in` to `{0.01, 0.10, 0.20, 0.50}` | **Fault injection only** — CPU stress injected into `adservice` (`adservice_cpu`: `1.83 -> 96.65`), no multi-level knob interventions |
| **Ground truth available?** | **Yes (graph)** — `42` directed edges over `32` wind-tunnel variables (`7` among the `11` varying variables) | **Partial (root cause only)** — labeled service `adservice` and fault `cpu`, no edge-by-edge causal graph or counterfactual truth |
| **Download size** | `0.74 MB` (`wt_changepoints_v1.zip`, 10 CSV files) | `368 KB` (`368,024 B` `metrics.parquet` + `10 B` `inject_time.txt` for 1 case; `31.2 KB` index) |
| **Discovery (`PCMCI+`) runtime** | `4.59 s` (`11` varying GT variables, `2,143` rows, `tau_max=2`) | `75.61 s` (Attempt 1: 20 metrics, `tau_max=2`) / `37.95 s` (Attempt 2: 16 metrics, `tau_max=1`) |
| **Honest label for app** | *"Real physical hardware experiments (wind tunnel)"* | *"Real running software systems with injected faults"* |
| **What does not fit our engine** | No failure/event column; only 1 actuator (`load_in`) varies while 19 others are constant; nonlinear fan deadzone near `0.01–0.10` causes `~90 rpm` linear error | `PCMCI+ (ParCorr)` found **0** paths from `adservice_cpu` to latency/error in both attempts because a single step jump lacks smooth variance; no full DAG or counterfactual ground truth |
| **License** | **MIT License** | **MIT** (GitHub/Hugging Face repo & software); **CC-BY-4.0** (original raw data on Zenodo `10.5281/zenodo.14590730`) |
| **Verdict** | **NO-GO** (for full CausalTwin failure + intervention pipeline) | **NO-GO** (for CausalTwin `PCMCI+` + counterfactual pipeline) |

---

## Part 1 Details: Causal Chambers

- **Available datasets (21 total):** `wt_changepoints_v1` (0.74 MB), `wt_walks_v1` (46.47 MB), `lt_camera_walks_v1`, `lt_walks_v1` (2.00 MB), `lt_test_v1` (0.82 MB), `wt_intake_impulse_v1` (51.27 MB), `lt_color_regression_v1`, `lt_interventions_standard_v1` (3.91 MB), `lt_malus_v1` (0.60 MB), `lt_validate_v1` (0.12 MB), `lt_camera_validate_v1`, `lt_camera_test_v1`, `wt_validate_v1` (0.89 MB), `wt_pc_validate_v1`, `wt_bernoulli_v1` (14.05 MB), `wt_test_v1` (2.61 MB), `wt_pressure_control_v1` (0.69 MB), `lt_camera_v1`, `lt_crl_benchmark_v1`, `lt_spice_v1` (40.57 MB), `lt_proximal_v1` (1.11 MB).
- **Why i.i.d. datasets were excluded:** Direct autocorrelation checks showed `lt_interventions_standard_v1` (`red` `ac1 = 0.005`) and `wt_validate_v1` (`hatch` `ac1 = 0.005`) are independent draws, not time series.
- **Selected dataset (`wt_changepoints_v1`, `0.74 MB`):**
  - **Experiments:** 10 (`load_in_seed_0` through `load_in_seed_9`), `1,819` to `2,294` rows per experiment, median sampling interval `0.1515 s`.
  - **Columns (37):** metadata (`timestamp`, `config`, `counter`, `flag`, `intervention`), actuators/settings (`hatch`, `pot_1`, `pot_2`, `osr_*`, `v_*`, `load_in`, `load_out`, `res_in`, `res_out`), and physical sensors (`current_in`, `current_out`, `rpm_in`, `rpm_out`, `pressure_upwind`, `pressure_downwind`, `pressure_ambient`, `pressure_intake`, `mic`, `signal_1`, `signal_2`).
  - **Observational vs interventional:** In each run, `10` rows have `intervention = 1` (changepoints stepping `load_in` among `0.01`, `0.10`, `0.20`, `0.50`), followed by observational time-series evolution (`intervention = 0`) at that fixed `load_in` level.
- **Ground-truth graph (`wt`, `standard`):** `32` variables, `42` directed edges (e.g., `load_in -> rpm_in`, `load_in -> current_in`, `load_in -> pressure_intake/upwind/downwind`, `load_out -> ...`, `hatch -> ...`). Only `11` of these `32` variables vary in `wt_changepoints_v1` (`7` active GT edges).
- **Feasibility results:**
  - **Linear equation (`rpm_in[t] ~ load_in[t] + rpm_in[t-1]`)** fit on `load_in_seed_0` and rolled forward on `load_in_seed_1`: errors were `-89.6 rpm` (`load_in=0.01`), `+90.9 rpm` (`0.10`), `+36.1 rpm` (`0.20`), `-86.1 rpm` (`0.50`) due to nonlinear low-load deadzone.
  - **`PCMCI+` (`4.59 s` on `11` varying GT variables):** found `12` undirected (`8` directed) edges, matching `2/7` undirected and `2/7` directed active GT edges (`load_in -> current_in`, `load_in -> rpm_in`).
- **GO / NO-GO Reason:** **NO-GO** — lacks any binary failure/event outcome (`flag = 0` everywhere), only 1 actuator (`load_in`) varies, and nonlinear low-load fan dynamics produce ~90 rpm linear prediction errors.

---

## Part 2 Details: RCAEval (`phamquiluan/RCAEval`)

- **Index & selected case:** `cases.parquet` (`31.2 KB`) lists `735` cases (`125` in `RE1-OB`, Online Boutique). Selected `re1ob_adservice_cpu_1` (`368,024 B` `metrics.parquet` + `10 B` `inject_time.txt`).
- **Structure:** `49` metrics (`50` columns including `time`), `1.0 s` sampling interval, `4,201` timesteps (`2,100` normal before `inject_time = 1685202688`, `2,101` faulty at/after injection). Labeled root cause: service `adservice`, fault `cpu` (`adservice_cpu` jumps from `1.83` to `96.65`).
- **Feasibility (`PCMCI+`, max 2 attempts):**
  - **Attempt 1 (`20` metrics, `tau_max=2`, `alpha=0.01`):** `75.61 s`, `12` directed edges, **0 paths** from `adservice_cpu` to latency/error metrics.
  - **Attempt 2 (`16` metrics, `tau_max=1`, `alpha=0.05`):** `37.95 s`, `12` directed edges, **0 paths** from `adservice_cpu` to latency/error metrics.
- **License:** **MIT** in the GitHub repository (`phamquiluan/RCAEval`) and Hugging Face dataset card (`license: mit`); **CC-BY-4.0** for the raw dataset record on Zenodo (`doi:10.5281/zenodo.14590730`), with software releases under **MIT**.
- **GO / NO-GO Reason:** **NO-GO** — `PCMCI+` (`ParCorr`) fails to connect the injected step-fault metric (`adservice_cpu`) to any latency/error metric within 2 attempts (`38–76 s` runtime on 16–20 metrics), and no full causal graph or counterfactual intervention ground truth exists.

