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
- Live random-factory generator ("Run the 30-second proof") proving the engine is not hardcoded
- Judge's Challenge, Impact Calculator, and live streaming replay (`Watch it work`)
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

Run `app.py` and step through the 8 tabs:

- **Start here:** headline problem, 3 live proof cards, and the **"Run the 30-second proof"** button on a fresh random factory.
- **The proof:** scoreboard, highlighted table, and horizontal bar chart comparing Normal ML, CausalTwin, and reality.
- **Causal graph:** layered interactive map, knob-to-failure path highlighter, true-graph overlay, and stability bars.
- **What-if + Challenge:** live sliders + 3 quick presets, risk-over-time chart, and **Judge's challenge** with running scoreboard.
- **Recommendation + Impact:** smallest-fix cards, path confidence, copy-ready/downloadable report, and **Impact calculator** comparing CausalTwin vs. normal ML's top choice.
- **Watch it work:** streaming replay (`1,500` to `6,000` rows) with risk gauge, timeline chart, automatic >30% red alert, and event log.
- **Lab (proof it is real):** custom factory builder, live data preview, learned plain-word equations, measured timings, 20-factory benchmark, scalability charts, and experimental CSV upload.
- **About:** plain-English summary, deployment model, and honest limits.

## Results (default factory, `test = simulate(T=6000, seed=2)`, last 1,000 rows)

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

Measured by `benchmark.py` and saved in `benchmark.json` (verified on 10-factory safety pre-test `seeds 200-209`: `80%` pass rate, `8/10`):

- **Median true links found:** `14.0` of `14` (worst: `11`)
- **Median worst error across 6 actions:** `1.23` percentage points (worst case: `18.33` pp when a collinear sensor hid one failure cause)
- **Exact failure causes `{motor_temp, vibration}` recovered:** `17` of `20` factories
- **Both decoy sensors ignored:** `18` of `20` factories
- **Normal ML wrong advice (median):** `6.0` of `6` actions

## Scalability (measured by `scalability.py`, 4 CPU cores, `T = 2,000` rows)

| Sensors (`N`) | Discovery time | Fit time | One what-if time | Recommend search time |
| ---: | ---: | ---: | ---: | ---: |
| `14` | `2.336 s` | `0.081 s` | `0.1216 s` | `3.714 s` |
| `28` | `8.079 s` | `0.178 s` | `0.1987 s` | `7.555 s` |
| `56` | `18.980 s` | `0.342 s` | `0.3198 s` | `13.956 s` |

- **Modular test (`4 x 14`-sensor independent groups vs `1 x 56`-sensor joint run):** splitting into 4 machine twins cut discovery time from `17.555 s` to `8.427 s` while recovering `64` of `64` true links in both setups.
- **Deployment pattern:** run discovery periodically offline per machine/subsystem (`twin per machine`), while `what-if` and `recommend` run interactively in real time.

## Potential impact and practical value

By separating real root causes from downstream symptom alerts, operations and reliability teams avoid wasted interventions, focus maintenance where it actually reduces failure risk, and quantify expected failures and cost avoided before acting.

## Honest limits and future work

- Runs on a simulated factory system with a known ground truth (plus an experimental CSV uploader with no answer key).
- Two expert links were supplied (`wear -> vibration`, `wear -> oil_pressure`).
- Stability means getting the same answer on different data samples, not a mathematical proof of truth.
- Confidence ranges are slightly narrow because the sampled time windows overlap.
- **Next steps:** validation on real industrial telemetry, handling very large tightly coupled joint sensor networks, and adding per-knob cost weights.

## How to run

```bash
pip install -r requirements.txt
python confidence.py
python benchmark.py
python scalability.py
streamlit run app.py
```

Or run the full pipeline and launch the dashboard with:

```bash
bash run_all.sh
```

## Project structure

```text
.
├── .streamlit/config.toml  # Dark theme configuration
├── simulator.py            # Factory-line simulator with known causal truth
├── factory.py              # Jittered random factory generator + safety test
├── discover.py             # Wave detrending and PCMCI+ causal discovery
├── engine.py               # CausalTwin structural causal model
├── confidence.py           # Window resampling stability & intervals
├── confidence.json         # Precomputed default-factory confidence data
├── benchmark.py            # 20-factory benchmark script -> benchmark.json
├── scalability.py          # N=14/28/56 + modular scaling script -> scalability.json
├── app.py                  # 8-tab Streamlit judge-ready dashboard
├── requirements.txt        # Pinned Python dependencies
├── run_all.sh              # Runs offline precomputations then starts Streamlit
├── DEMO_SCRIPT.md          # 3-minute live demo script
└── README.md               # Project documentation
```

## Screenshots

![The Proof Tab](docs/proof.png)

![Causal Graph Tab](docs/graph.png)

![Recommendation Tab](docs/recommendation.png)
