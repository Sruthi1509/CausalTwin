# CausalTwin: AI that finds WHY a system is failing

Most AI predicts **what** will fail, not **why**. CausalTwin discovers the cause-and-effect map from time-series sensor data, tests interventions inside a structural causal digital twin, and recommends the smallest fix with confidence checks.

## Problem

Standard machine learning models learn correlations rather than cause and effect. Even when they predict failure accurately, asking them "what if we change a setting?" often pushes operators in the wrong direction or tells them to adjust a downstream symptom (such as exhaust temperature or noise) instead of a real control knob.

## Target users and stakeholders

- **Plant operators** deciding which machine dial to adjust safely during a shift
- **Reliability engineers** weighing maintenance against operating adjustments
- **Cloud / SRE teams** separating root causes from noisy symptom alerts
- **Energy and logistics ops** managing interconnected equipment and capacity

## Proposed solution

CausalTwin learns a causal graph from time-ordered sensor telemetry, combines it with domain expert links, estimates causal equations for every sensor and failure outcome, and simulates interventions forward in causal order.

## Key features

- Automatically ignores symptom decoys (`exhaust_temp`, `noise_db`)
- Fast forward counterfactual simulation (milliseconds per scenario)
- Live factory generator (**Run the 30-second test** with `Tested factories` and `Random factory` modes) proving the engine is not hardcoded
- Safe **Apply this change** flow (<30% risk safety limit & higher-risk confirmation), **Impact calculator**, and **Live replay** streaming monitor
- Precomputed 20-factory benchmark, scalability tests, and experimental CSV upload

## Technical implementation

1. **Simulate:** generate time-ordered factory sensor data with realistic delays, waves, and known ground truth (`simulator.py`, `factory.py`).
2. **Discover with PCMCI+:** remove periodic waves and recover oriented causal links and time lags (`discover.py`).
3. **Find failure causes with logistic selection:** standardize all 13 sensors and fit `statsmodels.Logit` (`FAILURE_P = 0.01`) to select direct failure causes.
4. **Estimate effects with learned equations:** break lag-0 cycles, merge expert links, and fit lagged `LinearRegression` and `LogisticRegression` equations (`engine.py`).
5. **What-if and recommend:** propagate knob changes forward in causal order and search for the smallest adjustment meeting a target risk drop.
6. **Confidence by resampling:** refit across 20 contiguous time windows (`L = 3500`) to measure link stability and 90% effect ranges (`confidence.py`).

## Technologies used

Python, `numpy`, `pandas`, `scikit-learn`, `statsmodels`, `tigramite` (PCMCI+), `networkx`, `plotly`, `streamlit`.

## Working demonstration

Run `app.py` and step through the 8 product pages (slide/benchmark details are archived in `docs/PPT_AND_REFERENCE.md`):

- **Landing:** full-bleed dark navy hero with inline causal-chain visual, *"Fool the AI"* gauge comparison, 3 headline KPIs, **How it works** row, and **Open the demo ->** CTA.
- **Overview:** live failure risk card, compact **Tested factories** / **Random factory** 30-second test, 3 proof cards, and root-cause callout.
- **Why trust it:** scoreboard, highlighted comparison table, and horizontal bar chart comparing Normal ML, CausalTwin, and reality.
- **Cause map:** layered interactive map, knob-to-failure path highlighter, true-graph overlay, and consistency bars.
- **Try a change:** live sliders + quick presets, risk-over-time chart, and safe **Apply this change** flow (blocks risk `>= 30%`, warns on higher-risk actions, and syncs applied scenario risk across the sidebar and `Live replay`).
- **Best fix:** ranked smallest fixes with one-click **Apply in Try a change**, path consistency & ranges, copy-ready summary / downloadable report, and **Impact calculator** comparing CausalTwin vs. normal ML's top choice.
- **Live replay:** streaming replay (`1,500` to `6,000` rows, `500` or `1,000` step size) with risk gauge, timeline chart, automatic >30% alert, and expandable event log.
- **Under the hood:** custom factory builder, live training preview & plain-word equations, expandable 20-factory & scalability benchmark results, and experimental CSV upload.

## Results (default factory, `test = simulate(T=6000, seed=2)`, last 1,000 rows)

Default factory link breakdown: **14 of 14** true links (from data alone: **10**, from the failure-cause step: **2**, from expert knowledge: **2**).
CausalTwin baseline risk `52.8%` vs simulator truth baseline `53.6%`:

| Action | Normal ML says | CausalTwin says | What really happens (truth) | 90% window range (pp) | Confidence label |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `pump_speed x1.07` | `+0.3 pp` | `-15.5 pp` | `-15.1 pp` | `[-16.5, -15.4]` | High |
| `pump_speed x1.15` | `-4.0 pp` | `-30.6 pp` | `-30.2 pp` | `[-32.3, -30.1]` | High |
| `load x0.93` | `+0.2 pp` | `-13.9 pp` | `-13.8 pp` | `[-13.6, -10.7]` | High |
| `wear set 0.1` | `-7.0 pp` | `-51.8 pp` | `-52.6 pp` | `[-53.2, -49.0]` | High |
| `exhaust_temp x0.9` (decoy) | `+5.8 pp` | `+0.0 pp` | `+0.0 pp` | `[+0.0, +0.0]` | No effect expected (no causal path found) |
| `noise_db x0.9` (decoy) | `-12.2 pp` | `+0.0 pp` | `+0.0 pp` | `[+0.0, +0.0]` | No effect expected (no causal path found) |

## Benchmark summary (20 jittered factories, `seeds 100-119`, `jitter=0.2`)

Measured by `benchmark.py` using backward-elimination failure selection (`p < 0.01`) and saved in `benchmark.json` (random factories pass all checks in `16` of `20` benchmark runs and `16` of `20` on the hold-out set `seeds 300-319`, where `17/20` recover exact failure causes, `20/20` ignore both decoys, and median worst error is `1.12 pp`; verified on 10-factory safety pre-test `seeds 200-209`: `90%` pass rate, `9/10`):

- **Median true links found (data alone):** `10.0` of `10`
- **Median true links found (final engine graph):** `14.0` of `14` (from data alone: `10`, failure-cause step: `2`, expert knowledge: `2`; worst total: `11`)
- **Median worst error across 6 actions:** `1.15` percentage points (worst case: `13.03` pp)
- **Exact failure causes `{motor_temp, vibration}` recovered:** `18` of `20` factories
- **Both decoy sensors ignored:** `18` of `20` factories
- **Normal ML wrong advice (median):** `6.0` of `6` actions

## Models and performance (measured by `perf_report.py`, saved in `perf.json`)

- **Hardware:** `Intel(R) Core(TM) i3-7020U CPU @ 2.30GHz` (`4` cores, `11.59` GB RAM), GPU: `none used`, OS: `Linux-7.2.8-1-cachyos-x86_64-with-glibc2.44`, Python `3.14.7`.
- **No GPU and no fine-tuning:** All models are classical statistical models (`tigramite` PCMCI+, `statsmodels` backward-elimination Logit, `scikit-learn` linear regression and logistic regression). There are no pretrained weights and no fine-tuning; adapting to a new machine refits from scratch in `4.16 s` median (`6.05 s` end-to-end through first recommendation).
- **Footprint:** CausalTwin uses `24` parameters (`1,457 bytes` saved) vs `100` trees / `1,424` nodes (`131,995 bytes` saved) for the gradient-boosting baseline; peak Python allocation is `4.8 MB` (process max RSS `331.0 MB`).

| Component | Method | Library | Training data size | Training median | Inference median |
| --- | --- | --- | --- | ---: | ---: |
| Cause discovery | PCMCI+ with partial-correlation tests (wave detrending) | `tigramite 5.2.10.1` | `6,000 rows x 14 cols` | `3.8135 s` | `—` |
| Equation learner | Cycle breaking + linear regression per non-exogenous sensor | `scikit-learn 1.9.1`, `networkx 3.7` | `6,000 rows x 13 sensors` | `0.0200 s` | `0.0464 s` |
| Failure-risk model | Backward-elimination Logit (`p < 0.01`) + logistic regression | `statsmodels 0.15.0`, `scikit-learn 1.9.1` | `6,000 rows x 13 sensors` | `0.2678 s` | `0.0242 s` |
| Standard ML baseline | Gradient boosted decision trees | `scikit-learn 1.9.1` | `6,000 rows x 13 sensors` | `3.2858 s` | `0.0090 s` |
| Recommender | Grid search over knob changes on learned equations | `numpy 2.5.5` | `1,000`-row window | `0.0000 s` | `1.7772 s` |
| Confidence | `20` resampled contiguous windows (`L=3,500`) | `confidence.py` | `20 x 3,500 rows` | `115.6300 s` | `—` |

- **10-run latency summary (default factory):** Discovery `3.81 s` (`p95 3.89 s`), equation learner `0.02 s` (`p95 0.03 s`), failure-risk model `0.27 s` (`p95 0.36 s`), full twin fit `4.16 s` (`p95 4.22 s`), recommend `1.78 s` (`p95 1.89 s`), end-to-end (`simulate -> discovery -> fit -> recommend`) `6.05 s` (`p95 6.21 s`), one what-if `0.0464 s` (`p95 0.0497 s`), one risk update `0.0242 s` (`p95 0.0292 s`).

## Scalability (measured by `scalability.py`, 4 CPU cores, `T = 2,000` rows)

| Sensors (`N`) | Discovery time | Fit time | One what-if time | Recommend search time |
| ---: | ---: | ---: | ---: | ---: |
| `14` | `2.336 s` | `0.081 s` | `0.1216 s` | `3.714 s` |
| `28` | `8.079 s` | `0.178 s` | `0.1987 s` | `7.555 s` |
| `56` | `18.980 s` | `0.342 s` | `0.3198 s` | `13.956 s` |

Measured on 4 CPU cores (`T=2,000` rows): one what-if stays fast (`0.122 s` at `N=14` to `0.320 s` at `N=56`), while recommend grows with sensors (`3.71 s` at `N=14` → `7.56 s` at `N=28` → `13.96 s` at `N=56`) because it searches across levers, and discovery is the expensive step (`2.34 s` at `N=14` → `8.08 s` at `N=28` → `18.98 s` at `N=56`). Splitting 56 sensors into 4 independent groups of 14 cut discovery time from `17.555 s` to `8.427 s` (a measured `2.08x` speedup) while finding `64` of `64` true links in both cases.
Not solved: very large single systems; we would use one twin per machine/line.

## What we tried on public data (from `explore_report.md`)

- **Causal Chambers wind tunnel (`wt_changepoints_v1`, MIT License, [causalchamber.org](https://causalchamber.org), [github.com/juangamella/causal-chamber](https://github.com/juangamella/causal-chamber)):** Real hardware time series (`10` runs, `1,819-2,294` rows each, `0.1515 s` interval), but only one actuator (`load_in`) varied and there was no failure event (`flag = 0`). Dynamic linear equations on `rpm_in` had large errors (`-89.6` to `+90.9 rpm`), and `PCMCI+` (`4.59 s`) matched `2` of `7` active true links. (`lt_interventions_standard_v1` and `wt_validate_v1` were excluded as i.i.d. datasets rather than time series.)
- **RCAEval Online Boutique fault case (`re1ob_adservice_cpu_1` from `RE1-OB`; MIT License on [GitHub](https://github.com/phamquiluan/RCAEval) and [Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval); raw Zenodo data under `CC-BY-4.0` at [zenodo.org/records/14590730](https://zenodo.org/records/14590730)):** Time series of `49` metrics (`4,201` rows). `PCMCI+` found `0` paths from the faulty component (`adservice_cpu`) to latency or error rate; faults of this kind change the whole system, which calls for change-point methods instead of our steady-state assumption. Discovery took `37.95-75.61 s` (`38-76 s`) for `16-20` metrics (`12` directed links).
- **Conclusion:** No public dataset we found has both time series and known intervention effects for this setup, so the recommendation engine is validated on the simulated factory where the truth is known (`20` benchmark factories plus a `20`-factory hold-out set); testing on real intervention data is future work.

## NASA C-MAPSS turbofan benchmark (from `real_data.json`)

Evaluated on the **NASA C-MAPSS turbofan benchmark (public dataset generated by NASA's engine simulator)**, subset `FD002` (`260` engines, `53,759` rows, `6` operating regimes; split `70/30` by engine into `182` train engines / `37,523` rows and `78` held-out test engines / `16,236` rows; warning label: remaining useful life `<= 30` cycles, overall warning rate `14.99%`).
Citation: Saxena, Goebel, Simon, Eklund, *"Damage propagation modeling for aircraft engine run-to-failure simulation"*, PHM08.

| Run | Model | Held-out AUC | Precision | Recall | Train thr | Train time | Per-row latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Raw features (`21` sensors + `3` settings) | Logistic risk (`16` kept) | `0.9786` | `0.7947` | `0.8342` | `0.40` | `4.58 s` | `0.164 us` |
| 1. Raw features (`21` sensors + `3` settings) | Gradient-boosting baseline | `0.9819` | `0.8211` | `0.8598` | `0.41` | `19.18 s` | `2.107 us` |
| 2. Regime-normalized (`KMeans k=6`, `17` active sensors + `3` settings) | Logistic risk (`15` kept) | `0.9843` | `0.7892` | `0.8825` | `0.35` | `1.66 s` | `0.148 us` |
| 2. Regime-normalized (`KMeans k=6`, `17` active sensors + `3` settings) | Gradient-boosting baseline | `0.9859` | `0.8359` | `0.8573` | `0.49` | `19.59 s` | `1.763 us` |

- **Held-out comparison:** Gradient-boosting AUC is slightly higher (`0.9819` raw, `0.9859` regime-normalized), while CausalTwin's logistic risk model is close (`0.9786` raw, `0.9843` regime-normalized) and interpretable (`16` sensors kept in raw mode, `14` sensors kept in regime-normalized mode).
- **Failure-cause stability (`20` engine resamples, `p < 0.01`):** Core wear sensors (`s2, s3, s4, s7, s9, s11, s12, s15, s17, s20, s21`) were kept `20/20` times in both runs. Operating settings kept on the full train set: none in raw mode (`setting_1: 5/20`, `setting_2: 5/20`, `setting_3: 6/20` resamples), and `setting_1` in regime-normalized mode (`setting_1: 20/20`, `setting_2: 7/20`, `setting_3: 9/20` resamples, where `s1, s5, s18, s19` were constant within regimes and dropped).
- **Cause discovery note:** Cause discovery on this data is dense (`170` links raw, `297` regime-normalized, read from `real_data.json`) because all sensors drift together with hidden wear, so we do not interpret this graph. To make it finish we limited the search (no collider rule, small conditioning sets; runtimes `23.99 s` raw and `27.93 s` regime-normalized on the first `30` train engines with boundary masks).
- **What this does and does not show:** It checks that the pipeline runs on unseen engine trajectories, predicts warnings on held-out engines, and finds the wear-sensitive sensors; it does **not** verify repair recommendations, because no controllable knob affects wear in this dataset and there is no answer key for interventions; recommendations are validated on the simulated factory.

## Potential impact and practical value

By separating real root causes from downstream symptom alerts, operations and reliability teams avoid wasted interventions, focus maintenance where it actually reduces failure risk, and quantify expected failures and cost avoided before acting.

## Honest limits and future work

- Runs on a simulated factory system with a known ground truth (plus an experimental CSV uploader with no answer key).
- Two expert links were supplied (`wear -> vibration`, `wear -> oil_pressure`).
- Stability means getting the same answer on different data samples, not a mathematical proof of truth.
- Confidence ranges are slightly narrow because the sampled time windows overlap.
- **NASA C-MAPSS turbofan benchmark (public dataset generated by NASA's engine simulator)** (`FD002`; Saxena et al., PHM08) checks warning prediction (`RUL <= 30` cycles), failure-cause stability, and discovery on unseen engine trajectories, but does **not** verify repair recommendations because no controllable knob affects wear and no intervention ground truth exists.
- **Next steps:** validation on real industrial telemetry with known interventions, handling very large tightly coupled joint sensor networks, and adding per-knob cost weights.

## How to run

Precomputed JSON reports (`confidence.json`, `benchmark.json`, `scalability.json`, `perf.json`, `real_data.json`) are already included in the repository, so the dashboard starts directly:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional — regenerate offline benchmarks and reference reports from scratch:

```bash
python confidence.py
python benchmark.py
python scalability.py
python perf_report.py
python real_data/download_cmapss.py
python real_data/real_data_report.py
python generate_submission_answers.py
```

Or run the core precomputations and launch the dashboard with:

```bash
bash run_all.sh
```

## Project structure

```text
.
├── .gitignore                      # Ignores .venv/, data/, backups/, caches; keeps *.json reports
├── .streamlit/config.toml          # Light UI + dark navy sidebar theme
├── simulator.py                    # Factory-line simulator with known causal truth
├── factory.py                      # Jittered random factory generator + safety test
├── discover.py                     # Wave detrending and PCMCI+ causal discovery
├── engine.py                       # CausalTwin structural causal model
├── confidence.py                   # Window resampling stability & intervals -> confidence.json
├── benchmark.py                    # 20-factory + 20-holdout benchmark -> benchmark.json
├── scalability.py                  # N=14/28/56 + modular scaling script -> scalability.json
├── perf_report.py                  # Hardware, 10x stage latency & footprint -> perf.json
├── real_data/
│   ├── download_cmapss.py          # Downloads NASA C-MAPSS dataset into data/cmapss/
│   └── real_data_report.py         # FD002 raw vs regime-normalized check -> real_data.json
├── generate_submission_answers.py  # Generates docs/SUBMISSION_ANSWERS.md from JSON outputs
├── ui/                             # Light design system, plain-word labels, CSS tooltips
├── app.py                          # 8-page interactive Streamlit dashboard
├── docs/PPT_AND_REFERENCE.md       # Model card, NASA C-MAPSS FD002, public-data & pitch notes for slides
├── docs/SUBMISSION_ANSWERS.md      # Copy-ready model, timing, data & limit answers
├── explore_real_data.py            # Read-only public dataset evaluation script
├── explore_report.md               # Causal Chambers & RCAEval exploration report
├── requirements.txt                # Pinned Python dependencies (tested on Python 3.14.7)
├── DEMO_SCRIPT.md                  # 3-minute live demo script
└── README.md                       # Project documentation
```
