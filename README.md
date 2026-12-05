# CausalTwin: AI that finds WHY a system is failing

Most AI predicts **what** will fail, not **why**. CausalTwin discovers the cause-and-effect map from time-series sensor data, tests interventions inside a structural causal digital twin, and recommends the smallest fix with confidence intervals.

## Problem

Standard machine learning models learn correlations rather than cause and effect. Even when they predict failure accurately, asking them "what if we change a setting?" often pushes operators in the wrong direction or tells them to adjust a downstream symptom (such as exhaust temperature or noise) instead of a real control.

## Target users and stakeholders

- **Plant operators** deciding which machine dial to adjust safely during a shift
- **Reliability engineers** weighing maintenance against operating adjustments
- **Cloud / SRE teams** separating root causes from noisy symptom alerts
- **Energy and logistics ops** managing interconnected equipment and capacity

## Proposed solution

CausalTwin learns a causal graph from time-ordered sensor telemetry, combines it with domain expert links, estimates causal equations for every sensor and failure outcome, and simulates interventions forward in causal order.

## Key features

- Automatically ignores symptom decoys (`exhaust_temp`, `noise_db`)
- Fast forward counterfactual simulation (under 40 ms per scenario call)
- Ranked recommendations for the smallest knob change that hits a target risk reduction
- Graph stability, failure-parent stability, and 90% effect ranges via contiguous window resampling
- Interactive Streamlit dashboard for live comparison, graph exploration, what-if testing, and report export

## Technical implementation

1. **Simulate:** generate time-ordered factory sensor data with realistic delays, cycles, and known ground truth (`simulator.py`).
2. **Discover with PCMCI+:** remove periodic waves and recover oriented causal links and time lags (`discover.py`).
3. **Find failure causes with logistic selection:** standardize all 13 sensors and fit `statsmodels.Logit` (`FAILURE_P = 0.01`) to identify direct failure causes.
4. **Estimate effects with learned equations:** break any lag-0 cycles, merge expert links, and fit lagged `LinearRegression` and `LogisticRegression` equations (`engine.py`).
5. **What-if and recommend:** propagate interventions step-by-step in topological order and search for the smallest knob adjustment meeting a target risk drop.
6. **Confidence by resampling:** refit across 20 contiguous time windows (`L = 3500`) to compute edge stability, 90% effect ranges, and confidence labels (`confidence.py`).

## Technologies used

Python, `numpy`, `pandas`, `scikit-learn`, `statsmodels`, `tigramite` (PCMCI+), `networkx`, `plotly`, `streamlit`.

## Working demonstration

Run the dashboard (`app.py`) and explore the five tabs:

- **1. The proof:** compares normal ML (`GradientBoostingClassifier`), CausalTwin, and the simulator ground truth across six interventions.
- **2. Causal graph:** interactive left-to-right causal map with stability-scaled edges, path highlighting by knob, true-graph overlay, and failure-cause stability bars.
- **3. What-if simulator:** live sliders and quick preset buttons for controllable knobs and symptom decoys with a before-vs-after failure probability timeline.
- **4. Recommendation:** finds the smallest fix for a chosen risk reduction target and generates a downloadable report.
- **5. About:** non-technical summary, architecture steps, practical value, and honest limits.

## Results

Evaluated on `test = simulate(T=6000, seed=2)` over the last 1,000 rows (`Worn machine (danger)` stage; CausalTwin baseline risk `52.8%`, simulator truth baseline `53.6%`):

| Action | Normal ML says | CausalTwin says | What really happens (truth) | 90% window range (pp) | Confidence label |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `pump_speed x1.07` | `+0.3 pp` | `-15.5 pp` | `-15.1 pp` | `[-16.5, -15.4]` | High |
| `pump_speed x1.15` | `-4.0 pp` | `-30.6 pp` | `-30.2 pp` | `[-32.3, -30.1]` | High |
| `load x0.93` | `+0.2 pp` | `-13.9 pp` | `-13.8 pp` | `[-13.6, -10.7]` | High |
| `wear set 0.1` | `-7.0 pp` | `-51.8 pp` | `-52.6 pp` | `[-53.2, -49.0]` | High |
| `exhaust_temp x0.9` (decoy) | `+5.8 pp` | `+0.0 pp` | `+0.0 pp` | `[+0.0, +0.0]` | No effect expected (no causal path found) |
| `noise_db x0.9` (decoy) | `-12.2 pp` | `+0.0 pp` | `+0.0 pp` | `[+0.0, +0.0]` | No effect expected (no causal path found) |

- Normal ML gave wrong advice on **6 of 6** actions; CausalTwin worst error across all 6 actions is **0.8 percentage points** and both decoy sensors are ignored (**2 of 2**).
- Failure-parent stability across 20 windows (`p < 0.01`): `motor_temp` **1.00**, `vibration` **1.00**.

## Potential impact and practical value

By separating real root causes from downstream symptoms, operations and reliability teams can avoid wasted interventions on symptom alerts, prioritize maintenance or operating changes that genuinely reduce failure risk, and review plain-English causal explanations with repeatability checks before acting.

## Honest limits and future work

- Runs on a simulated factory system with a known ground truth.
- Two expert links were supplied (`wear -> vibration`, `wear -> oil_pressure`).
- Stability measures whether the pipeline gets the same answer on different data samples, not a mathematical proof of truth.
- Confidence ranges are slightly narrow because the sampled time windows overlap.
- **Next steps:** validation on real industrial telemetry and adding per-knob cost weights so recommendations account for operational cost as well as change magnitude.

## How to run

```bash
pip install -r requirements.txt
python confidence.py
streamlit run app.py
```

Or run both generation and dashboard launch with:

```bash
bash run_all.sh
```

## Project structure

```text
.
├── simulator.py       # Factory-line simulator with known causal truth
├── discover.py        # Wave detrending and PCMCI+ causal discovery
├── engine.py          # CausalTwin structural causal model (fit, risk, whatif, recommend)
├── confidence.py      # Contiguous window stability, 90% intervals, and explanations
├── confidence.json    # Precomputed stability and interval results for the dashboard
├── app.py             # Streamlit interactive dashboard
├── requirements.txt   # Pinned Python dependencies
├── run_all.sh         # Convenience script to compute confidence.json and start app.py
├── DEMO_SCRIPT.md     # 3-minute live demo script
└── README.md          # Project documentation
```

## Screenshots

![The Proof Tab](docs/proof.png)

![Causal Graph Tab](docs/graph.png)

![Recommendation Tab](docs/recommendation.png)

