"""Measure hardware, stage-by-stage latencies (10x median/p95), memory, and model sizes -> perf.json."""
import json
import os
import pickle
import platform
import resource
import time
import tracemalloc
import importlib.metadata as md

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from simulator import simulate, VARS
from discover import discover_graph
from engine import CausalTwin, EXO, FAILURE_P
from confidence import DEFAULT_ACTIONS, edge_stability, failure_parent_stability, effect_intervals


def _get_cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _get_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except OSError:
        pass
    return 0.0


def _stats(arr):
    a = np.asarray(arr, dtype=float)
    return {
        "median_s": round(float(np.median(a)), 4),
        "p95_s": round(float(np.percentile(a, 95)), 4),
        "min_s": round(float(np.min(a)), 4),
        "max_s": round(float(np.max(a)), 4),
    }


def _time_fit_substeps(train_df):
    """Run discovery, equation fitting, and failure-risk fitting separately for clean timing."""
    # 1. Discovery
    t0 = time.perf_counter()
    raw_edges = discover_graph(train_df)
    t_disc = time.perf_counter() - t0

    # 2. Failure-risk selection + LogisticRegression
    t1 = time.perf_counter()
    stds = train_df[VARS].std().replace(0.0, 1.0)
    X_std = (train_df[VARS] - train_df[VARS].mean()) / stds
    remaining = list(VARS)
    while remaining:
        lres = sm.Logit(train_df["fail"], sm.add_constant(X_std[remaining])).fit(disp=False)
        pvals = lres.pvalues[remaining]
        worst_col = pvals.idxmax()
        if pvals[worst_col] < FAILURE_P:
            break
        remaining.remove(worst_col)
    if remaining:
        LogisticRegression(max_iter=1000).fit(train_df[remaining].to_numpy(dtype=float), train_df["fail"].to_numpy())
    t_fail = time.perf_counter() - t1

    # 3. Equation learner (cycle breaking + LinearRegression per non-EXO variable)
    t2 = time.perf_counter()
    edge_map = {}
    for e in raw_edges:
        if e["oriented"] and e["target"] not in EXO and e["source"] not in ("FAILURE", "fail") and e["target"] not in ("FAILURE", "fail"):
            key = (e["source"], e["target"], int(e["lag"]))
            edge_map[key] = max(edge_map.get(key, 0.0), float(e["strength"]))
    for s, d, l in (("wear", "vibration", 0), ("wear", "oil_pressure", 0)):
        edge_map[(s, d, l)] = max(edge_map.get((s, d, l), 0.0), 10.0)

    G = nx.DiGraph()
    G.add_nodes_from(VARS)
    for (s, d, l), st_v in edge_map.items():
        if l == 0:
            G.add_edge(s, d, strength=st_v)
    while not nx.is_directed_acyclic_graph(G):
        cyc = nx.find_cycle(G)
        wk = min(cyc, key=lambda uv: G[uv[0]][uv[1]]["strength"])
        G.remove_edge(*wk)
        edge_map.pop((wk[0], wk[1], 0), None)

    topo = [v for v in nx.topological_sort(G) if v not in EXO]
    parents = {v: [] for v in topo}
    for (s, d, l) in sorted(edge_map.keys()):
        if d in parents:
            parents[d].append((s, l))
    n_rows = len(train_df)
    for v in topo:
        plist = parents[v]
        if not plist:
            continue
        ml = max(l for _, l in plist)
        X = np.column_stack([train_df[s].shift(l).iloc[ml:n_rows].to_numpy(dtype=float) for s, l in plist])
        y = train_df[v].iloc[ml:n_rows].to_numpy(dtype=float)
        LinearRegression().fit(X, y)
    t_eq = time.perf_counter() - t2

    return t_disc, t_eq, t_fail


def main():
    libs = ["numpy", "pandas", "scikit-learn", "statsmodels", "tigramite", "networkx", "plotly", "streamlit"]
    versions = {lib: md.version(lib) for lib in libs}
    hardware = {
        "cpu_model": _get_cpu_model(),
        "cpu_cores": int(os.cpu_count() or 1),
        "ram_gb": _get_ram_gb(),
        "gpu": "none used",
        "os": platform.platform(),
        "python": platform.python_version(),
        "libraries": versions,
    }

    # Measure 10 runs of every fast/medium stage on default factory
    t_sim_list, t_disc_list, t_eq_list, t_fail_list = [], [], [], []
    t_fit_list, t_ml_fit_list = [], []
    t_wi_list, t_risk_list, t_ml_wi_list, t_rec_list, t_e2e_list = [], [], [], [], []

    train = simulate(T=6000, seed=1)
    test = simulate(T=6000, seed=2)

    # Track peak traced Python memory across fit + recommend
    tracemalloc.start()
    twin_ref = CausalTwin().fit(train)
    _ = twin_ref.recommend(test, target_drop=0.30)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    naive_ref = GradientBoostingClassifier(random_state=0).fit(train[VARS], train["fail"])
    saved_twin_bytes = len(pickle.dumps(twin_ref))
    saved_ml_bytes = len(pickle.dumps(naive_ref))

    # Parameter counts
    twin_eq_params = sum(len(c) + 1 for c in twin_ref.coefs.values())
    twin_fail_params = int(len(twin_ref.fail_coef) + 1)
    twin_total_params = int(twin_eq_params + twin_fail_params)
    ml_n_trees = len(naive_ref.estimators_)
    ml_total_nodes = int(sum(est[0].tree_.node_count for est in naive_ref.estimators_))

    for _ in range(10):
        t0 = time.perf_counter()
        tr = simulate(T=6000, seed=1)
        t_sim = time.perf_counter() - t0
        t_sim_list.append(t_sim)

        td, teq, tfl = _time_fit_substeps(tr)
        t_disc_list.append(td)
        t_eq_list.append(teq)
        t_fail_list.append(tfl)

        tf0 = time.perf_counter()
        tw = CausalTwin().fit(tr)
        t_fit = time.perf_counter() - tf0
        t_fit_list.append(t_fit)

        tm0 = time.perf_counter()
        _ = GradientBoostingClassifier(random_state=0).fit(tr[VARS], tr["fail"])
        t_ml_fit_list.append(time.perf_counter() - tm0)

        trisk0 = time.perf_counter()
        _ = tw.risk(test)
        t_risk_list.append(time.perf_counter() - trisk0)

        twi0 = time.perf_counter()
        _ = tw.whatif(test, {"pump_speed": ("scale", 1.07)})
        t_wi = time.perf_counter() - twi0
        t_wi_list.append(t_wi)

        tmlw0 = time.perf_counter()
        sub = test.iloc[-1000:][VARS]
        X_do = sub.copy()
        X_do["pump_speed"] = X_do["pump_speed"] * 1.07
        _ = float(naive_ref.predict_proba(X_do)[:, 1].mean() - naive_ref.predict_proba(sub)[:, 1].mean())
        t_ml_wi_list.append(time.perf_counter() - tmlw0)

        trec0 = time.perf_counter()
        _ = tw.recommend(test, target_drop=0.30)
        t_rec = time.perf_counter() - trec0
        t_rec_list.append(t_rec)

        t_e2e_list.append(t_sim + t_fit + t_rec)

    # Measure confidence (20 resampled windows) once cleanly
    tc0 = time.perf_counter()
    _ = edge_stability(train, model=twin_ref, B=20, L=3500)
    _ = failure_parent_stability(train, B=20, L=3500)
    _ = effect_intervals(train, test, DEFAULT_ACTIONS, model=twin_ref, B=20, L=3500)
    t_conf = time.perf_counter() - tc0

    max_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    stages = {
        "simulate_train": _stats(t_sim_list),
        "discovery_pcmci": _stats(t_disc_list),
        "equation_learner": _stats(t_eq_list),
        "failure_risk_model": _stats(t_fail_list),
        "full_twin_fit": _stats(t_fit_list),
        "standard_ml_fit": _stats(t_ml_fit_list),
        "one_risk_update": _stats(t_risk_list),
        "one_whatif": _stats(t_wi_list),
        "standard_ml_whatif": _stats(t_ml_wi_list),
        "recommend": _stats(t_rec_list),
        "end_to_end": _stats(t_e2e_list),
        "confidence_20_windows": {"median_s": round(t_conf, 2), "p95_s": round(t_conf, 2), "runs": 1},
    }

    components_table = [
        {
            "component": "Cause discovery",
            "method": "PCMCI+ with partial-correlation tests (wave detrending)",
            "library": f"tigramite {versions['tigramite']}",
            "what_it_learns": "Oriented cause-and-effect links and lags across sensors",
            "training_data_size": "6,000 rows x 14 cols",
            "training_time_s": stages["discovery_pcmci"]["median_s"],
            "inference_time_s": 0.0,
        },
        {
            "component": "Equation learner",
            "method": "Cycle breaking + linear regression per non-exogenous sensor",
            "library": f"scikit-learn {versions['scikit-learn']}, networkx {versions['networkx']}",
            "what_it_learns": f"{len(twin_ref.topo_order)} sensor equations ({twin_eq_params} weights/intercepts)",
            "training_data_size": "6,000 rows x 13 sensors",
            "training_time_s": stages["equation_learner"]["median_s"],
            "inference_time_s": stages["one_whatif"]["median_s"],
        },
        {
            "component": "Failure-risk model",
            "method": "Backward-elimination Logit (p < 0.01) + logistic regression",
            "library": f"statsmodels {versions['statsmodels']}, scikit-learn {versions['scikit-learn']}",
            "what_it_learns": f"Direct failure causes ({', '.join(twin_ref.fail_parents)}) and {twin_fail_params} weights",
            "training_data_size": "6,000 rows x 13 sensors",
            "training_time_s": stages["failure_risk_model"]["median_s"],
            "inference_time_s": stages["one_risk_update"]["median_s"],
        },
        {
            "component": "Standard prediction model baseline",
            "method": "Gradient boosted decision trees",
            "library": f"scikit-learn {versions['scikit-learn']}",
            "what_it_learns": f"{ml_n_trees} trees ({ml_total_nodes} decision nodes) on raw correlations",
            "training_data_size": "6,000 rows x 13 sensors",
            "training_time_s": stages["standard_ml_fit"]["median_s"],
            "inference_time_s": stages["standard_ml_whatif"]["median_s"],
        },
        {
            "component": "Recommender",
            "method": "Grid search over knob changes on learned equations",
            "library": f"numpy {versions['numpy']}",
            "what_it_learns": "No training (evaluates 75 candidate interventions live)",
            "training_data_size": "Uses last 1,000 rows at query time",
            "training_time_s": 0.0,
            "inference_time_s": stages["recommend"]["median_s"],
        },
        {
            "component": "Confidence",
            "method": "20 resampled contiguous windows (L=3,500 rows)",
            "library": "confidence.py (PCMCI+ + Logit + CausalTwin)",
            "what_it_learns": "Link consistency scores and 5th-95th percentile effect ranges",
            "training_data_size": "20 windows x 3,500 rows",
            "training_time_s": round(t_conf, 2),
            "inference_time_s": 0.0,
        },
    ]

    payload = {
        "hardware": hardware,
        "stages": stages,
        "components_table": components_table,
        "resources": {
            "tracemalloc_peak_mb": round(peak_bytes / (1024 ** 2), 2),
            "process_max_rss_mb": max_rss_mb,
            "saved_twin_bytes": int(saved_twin_bytes),
            "saved_standard_ml_bytes": int(saved_ml_bytes),
            "twin_total_parameters": twin_total_params,
            "standard_ml_trees": ml_n_trees,
            "standard_ml_total_nodes": ml_total_nodes,
        },
        "reproducibility": {
            "train_seed": 1,
            "test_seed": 2,
            "window": 1000,
            "commands": [
                "python confidence.py",
                "python benchmark.py",
                "python scalability.py",
                "python perf_report.py",
                "streamlit run app.py",
            ],
        },
    }

    with open("perf.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("Saved perf.json")
    print("End-to-end median/p95:", stages["end_to_end"])
    print("One what-if median/p95:", stages["one_whatif"])
    print("One risk update median/p95:", stages["one_risk_update"])
    print("Resources:", payload["resources"])


if __name__ == "__main__":
    main()

