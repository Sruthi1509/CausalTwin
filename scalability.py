"""Scalability & modular-twin benchmark on synthetic linear time-series systems (N=14, 28, 56)."""
import json
import os
import time
import numpy as np
import pandas as pd
import networkx as nx
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, LogisticRegression
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr


def generate_linear_system(N=14, T=2000, seed=0, prefix="s"):
    """Generate an N-sensor sparse linear time-series system (lags 0-1, up to 2 causes) + fail."""
    rng = np.random.default_rng(seed)
    names = [f"{prefix}_{i}" for i in range(N)]
    n_exo = max(3, N // 4)
    exo = set(names[:n_exo])

    parents = {v: [] for v in names}
    true_edges = set()
    for idx in range(n_exo, N):
        v = names[idx]
        k = int(rng.integers(1, 3))  # 1 or 2 causes
        chosen = rng.choice(idx, size=min(k, idx), replace=False)
        for p_idx in chosen:
            lag = int(rng.integers(0, 2))
            coef = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.7))
            parents[v].append((names[p_idx], lag, coef))
            true_edges.add((names[p_idx], v))

    data = np.zeros((T, N), dtype=float)
    noise = rng.normal(0.0, 0.6, size=(T, N))
    name_to_idx = {v: i for i, v in enumerate(names)}

    for t in range(1, T):
        for i, v in enumerate(names):
            val = noise[t, i]
            if v not in exo:
                val += 0.3 * data[t - 1, i]
                for p_name, lag, coef in parents[v]:
                    val += coef * data[t - lag, name_to_idx[p_name]]
            data[t, i] = val

    # Pick 2 non-exogenous sensors to drive binary failure
    fail_drivers = [names[N - 2], names[N - 1]]
    logits = 0.8 * data[:, N - 2] + 0.8 * data[:, N - 1] - 1.2
    p_fail = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    fail = (rng.uniform(size=T) < p_fail).astype(int)

    df = pd.DataFrame(data, columns=names)
    df["fail"] = fail
    return df, names, exo, true_edges


def run_discovery_only(df, sensor_cols, tau_max=1):
    """Run PCMCI+ discovery on the given sensor columns + fail and return timed edges."""
    t0 = time.perf_counter()
    cols = list(sensor_cols) + ["fail"]
    X = df[cols].to_numpy(dtype=float)
    X = (X - X.mean(0)) / np.where(X.std(0) > 1e-8, X.std(0), 1.0)
    pcmci = PCMCI(dataframe=pp.DataFrame(X, var_names=cols), cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=0.01, reset_lagged_links=False)
    g, val = res["graph"], res["val_matrix"]
    dt = time.perf_counter() - t0

    edges = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            for tau in range(tau_max + 1):
                if g[i, j, tau] == "" or (i == j and tau == 0):
                    continue
                if cols[i] == "fail" or cols[j] == "fail":
                    continue
                edges.append({
                    "source": cols[i],
                    "target": cols[j],
                    "lag": tau,
                    "oriented": g[i, j, tau] == "-->",
                    "strength": float(abs(val[i, j, tau])),
                })
    return edges, dt


def benchmark_n(N, T=2000, seed=10):
    """Measure discovery, fit, one what-if, and recommend time for an N-sensor system."""
    df, names, exo, true_edges = generate_linear_system(N=N, T=T, seed=seed)
    edges, disc_time = run_discovery_only(df, names, tau_max=1)

    # Fit stage (Logit + cycle break + LinearRegression + LogisticRegression)
    t_fit0 = time.perf_counter()
    edge_map = {}
    for e in edges:
        if e["oriented"] and e["target"] not in exo:
            key = (e["source"], e["target"], e["lag"])
            edge_map[key] = max(edge_map.get(key, 0.0), e["strength"])

    X_std = (df[names] - df[names].mean()) / np.where(df[names].std() > 1e-8, df[names].std(), 1.0)
    logit_res = sm.Logit(df["fail"], sm.add_constant(X_std)).fit(disp=False)
    fail_parents = [v for v in names if logit_res.pvalues[v] < 0.01]

    G = nx.DiGraph()
    G.add_nodes_from(names)
    for (s, d, lag), st_val in edge_map.items():
        if lag == 0:
            G.add_edge(s, d, strength=st_val)
    while not nx.is_directed_acyclic_graph(G):
        cyc = nx.find_cycle(G)
        weakest = min(cyc, key=lambda uv: G[uv[0]][uv[1]]["strength"])
        G.remove_edge(*weakest)
        edge_map.pop((weakest[0], weakest[1], 0), None)

    topo = [v for v in nx.topological_sort(G) if v not in exo]
    parents = {v: [] for v in topo}
    for s, d, lag in sorted(edge_map.keys()):
        if d in parents:
            parents[d].append((s, lag))

    coefs, intercepts = {}, {}
    for v in topo:
        plist = parents[v]
        if not plist:
            coefs[v] = np.array([], dtype=float)
            intercepts[v] = float(df[v].mean())
            continue
        mlag = max(l for _, l in plist)
        X_v = np.column_stack([df[s].shift(l).iloc[mlag:].to_numpy(dtype=float) for s, l in plist])
        y_v = df[v].iloc[mlag:].to_numpy(dtype=float)
        reg = LinearRegression().fit(X_v, y_v)
        coefs[v] = np.asarray(reg.coef_, dtype=float)
        intercepts[v] = float(reg.intercept_)

    if fail_parents:
        clf = LogisticRegression(max_iter=1000).fit(df[fail_parents].to_numpy(dtype=float), df["fail"].to_numpy())
        fail_coef = np.asarray(clf.coef_, dtype=float).ravel()
        fail_int = float(clf.intercept_[0])
    else:
        fail_coef = np.array([], dtype=float)
        fail_int = 0.0
    fit_time = time.perf_counter() - t_fit0

    def run_risk(do=None, window=1000):
        sub = df.iloc[-window:]
        W = len(sub)
        sim = {v: sub[v].to_numpy(dtype=float, copy=True) for v in names}
        for v, (mode, val) in (do or {}).items():
            if v in exo and v in sim:
                sim[v][:] = val if mode == "set" else sim[v] * val
        compiled = [
            (sim[v], [(sim[s], l) for s, l in parents[v]], coefs[v], intercepts[v])
            for v in topo
        ]
        for t in range(W):
            for out_arr, p_specs, c_arr, ic in compiled:
                if p_specs:
                    pv = np.array([arr[t - l if t >= l else 0] for arr, l in p_specs])
                    out_arr[t] = float(np.dot(c_arr, pv)) + ic
                else:
                    out_arr[t] = ic
        if fail_parents:
            Xf = np.column_stack([sim[p] for p in fail_parents])
            logits = Xf @ fail_coef + fail_int
            pf = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
            return float(pf.mean())
        return float(1.0 / (1.0 + np.exp(-fail_int)))

    # Time one what-if call
    knob = names[0]
    t_wi0 = time.perf_counter()
    _ = run_risk(do=None)
    _ = run_risk(do={knob: ("scale", 1.1)})
    whatif_time = time.perf_counter() - t_wi0

    # Time recommend grid search across 3 levers (31 scale points each)
    t_rec0 = time.perf_counter()
    _ = run_risk(do=None)
    for lv in names[:3]:
        for f in np.arange(0.70, 1.301, 0.02):
            _ = run_risk(do={lv: ("scale", float(f))})
    recommend_time = time.perf_counter() - t_rec0

    return {
        "N": int(N),
        "T": int(T),
        "discovery_time_s": round(disc_time, 3),
        "fit_time_s": round(fit_time, 3),
        "whatif_time_s": round(whatif_time, 4),
        "recommend_time_s": round(recommend_time, 3),
    }


def modular_test(T=2000):
    """Compare 4 independent 14-sensor discovery runs vs 1 joint 56-sensor run."""
    groups = []
    all_dfs = []
    all_names = []
    all_true = set()
    for g_idx in range(4):
        df_g, names_g, _, true_g = generate_linear_system(N=14, T=T, seed=300 + g_idx, prefix=f"g{g_idx}")
        groups.append((df_g, names_g, true_g))
        all_dfs.append(df_g[names_g])
        all_names.extend(names_g)
        all_true.update(true_g)

    # Combine 4 independent groups into one 56-sensor dataframe
    joint_df = pd.concat(all_dfs, axis=1)
    joint_df["fail"] = groups[0][0]["fail"].to_numpy()

    # Run 4 separate modular discoveries
    mod_time = 0.0
    mod_found = set()
    for df_g, names_g, true_g in groups:
        edges_g, dt_g = run_discovery_only(df_g, names_g, tau_max=1)
        mod_time += dt_g
        adj_g = {frozenset((e["source"], e["target"])) for e in edges_g}
        for a, b in true_g:
            if frozenset((a, b)) in adj_g:
                mod_found.add((a, b))

    # Run 1 joint N=56 discovery
    edges_j, joint_time = run_discovery_only(joint_df, all_names, tau_max=1)
    adj_j = {frozenset((e["source"], e["target"])) for e in edges_j}
    joint_found = {(a, b) for (a, b) in all_true if frozenset((a, b)) in adj_j}

    return {
        "total_true_links": len(all_true),
        "modular_4x14_time_s": round(mod_time, 3),
        "modular_4x14_true_links_found": len(mod_found),
        "joint_56_time_s": round(joint_time, 3),
        "joint_56_true_links_found": len(joint_found),
    }


def main():
    scaling = [benchmark_n(N, T=2000, seed=10 + i) for i, N in enumerate((14, 28, 56))]
    modular = modular_test(T=2000)
    payload = {
        "cpu_cores": int(os.cpu_count() or 1),
        "scaling": scaling,
        "modular_test": modular,
    }
    with open("scalability.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

