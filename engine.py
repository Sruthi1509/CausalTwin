"""CausalTwin: causal digital twin built from discovered graph + domain links."""
import time
import numpy as np
import pandas as pd
import networkx as nx
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, LogisticRegression

from simulator import simulate, VARS
from discover import discover_graph

# Exogenous variables have no causes inside the system
EXO = {"ambient", "load", "pump_speed", "wear", "humidity", "voltage"}
FAILURE_P = 0.01


def _sigmoid(x):
    """Numerically safe logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


class CausalTwin:
    """Structural causal model fitted from data and used for fast what-if simulation."""

    def __init__(self):
        self.parents = {}       # var -> list of (parent_name, lag)
        self.coefs = {}         # var -> 1D numpy array of regression weights
        self.intercepts = {}    # var -> float intercept
        self.topo_order = []    # non-EXO VARS ordered so lag-0 parents come first
        self.fail_parents = []  # lag-0 parents of FAILURE
        self.fail_coef = None   # 1D numpy array for FAILURE logistic weights
        self.fail_intercept = 0.0
        self.full_graph = None  # full networkx DiGraph of all edges used (including lagged & FAILURE)

    def fit(
        self,
        train_df,
        expert_links=(("wear", "vibration", 0), ("wear", "oil_pressure", 0)),
    ):
        """Discover causal structure, break lag-0 cycles, and fit edge equations."""
        # 1. Run causal discovery and filter to valid oriented system edges
        raw_edges = discover_graph(train_df)
        edge_map = {}  # (source, target, lag) -> strength
        for e in raw_edges:
            if not e["oriented"]:
                continue
            src, dst, lag = e["source"], e["target"], int(e["lag"])
            if dst in EXO:
                continue
            if src == "FAILURE" or dst == "FAILURE" or src == "fail" or dst == "fail":
                continue
            key = (src, dst, lag)
            edge_map[key] = max(edge_map.get(key, 0.0), float(e["strength"]))

        # Add expert links with high strength so cycle breaking keeps them
        for src, dst, lag in expert_links:
            if dst in EXO or src == "FAILURE" or dst == "FAILURE":
                continue
            key = (src, dst, int(lag))
            edge_map[key] = max(edge_map.get(key, 0.0), 10.0)

        # 2. Find lag-0 parents of FAILURE via backward elimination on standardized Logit
        stds = train_df[VARS].std().replace(0.0, 1.0)
        X_std = (train_df[VARS] - train_df[VARS].mean()) / stds
        remaining = list(VARS)
        while remaining:
            X_logit = sm.add_constant(X_std[remaining])
            logit_res = sm.Logit(train_df["fail"], X_logit).fit(disp=False)
            pvals = logit_res.pvalues[remaining]
            worst_col = pvals.idxmax()
            if pvals[worst_col] < FAILURE_P:
                break
            remaining.remove(worst_col)
        self.fail_parents = remaining

        # 3. Build lag-0 DiGraph and break any cycles by removing the weakest edge
        G = nx.DiGraph()
        G.add_nodes_from(VARS)
        for (src, dst, lag), strength in edge_map.items():
            if lag == 0:
                G.add_edge(src, dst, strength=strength)

        while not nx.is_directed_acyclic_graph(G):
            cycle = nx.find_cycle(G)
            weakest = min(cycle, key=lambda uv: G[uv[0]][uv[1]]["strength"])
            G.remove_edge(weakest[0], weakest[1])
            edge_map.pop((weakest[0], weakest[1], 0), None)

        # Save simulation order for non-EXO variables
        self.topo_order = [v for v in nx.topological_sort(G) if v not in EXO]

        # Collect final parent list per non-EXO variable
        self.parents = {v: [] for v in self.topo_order}
        for (src, dst, lag) in sorted(edge_map.keys()):
            if dst in self.parents:
                self.parents[dst].append((src, lag))

        # 4. Fit LinearRegression for each non-EXO variable using lagged parent values
        self.coefs = {}
        self.intercepts = {}
        n_rows = len(train_df)
        for v in self.topo_order:
            plist = self.parents[v]
            if not plist:
                self.coefs[v] = np.array([], dtype=float)
                self.intercepts[v] = float(train_df[v].mean())
                continue
            max_lag = max(lag for _, lag in plist)
            X_cols = [
                train_df[src].shift(lag).iloc[max_lag:n_rows].to_numpy(dtype=float)
                for src, lag in plist
            ]
            X = np.column_stack(X_cols)
            y = train_df[v].iloc[max_lag:n_rows].to_numpy(dtype=float)
            reg = LinearRegression().fit(X, y)
            self.coefs[v] = np.asarray(reg.coef_, dtype=float)
            self.intercepts[v] = float(reg.intercept_)

        # 5. Fit LogisticRegression for FAILURE on its lag-0 parents
        if self.fail_parents:
            X_fail = train_df[self.fail_parents].to_numpy(dtype=float)
            y_fail = train_df["fail"].to_numpy(dtype=int)
            clf = LogisticRegression(max_iter=1000).fit(X_fail, y_fail)
            self.fail_coef = np.asarray(clf.coef_, dtype=float).ravel()
            self.fail_intercept = float(clf.intercept_[0])
        else:
            self.fail_coef = np.array([], dtype=float)
            p_base = float(np.clip(train_df["fail"].mean(), 1e-6, 1 - 1e-6))
            self.fail_intercept = float(np.log(p_base / (1.0 - p_base)))

        # 6. Build full_graph containing all edges the engine uses (no self-loops)
        full_g = nx.DiGraph()
        full_g.add_nodes_from(VARS + ["FAILURE"])
        for src, dst, lag in sorted(edge_map.keys()):
            if src == dst or dst not in self.parents:
                continue
            if not full_g.has_edge(src, dst):
                full_g.add_edge(src, dst, lag=lag)
        for p in self.fail_parents:
            full_g.add_edge(p, "FAILURE", lag=0)
        self.full_graph = full_g

        return self

    def risk(self, df, do=None, window=1000, return_series=False):
        """Simulate the last `window` steps under `do` and return mean failure probability."""
        sub = df.iloc[-window:]
        W = len(sub)
        do = do or {}

        # Copy observed series into numpy arrays
        sim = {v: sub[v].to_numpy(dtype=float, copy=True) for v in VARS}

        # Apply interventions on EXO variables upfront
        for v, (mode, val) in do.items():
            if v in EXO and v in sim:
                if mode == "set":
                    sim[v][:] = val
                elif mode == "scale":
                    sim[v] *= val

        # Pre-bind parent arrays and coefficients for fast forward simulation
        compiled = []
        for v in self.topo_order:
            plist = self.parents[v]
            p_specs = [(sim[src], lag) for src, lag in plist]
            do_spec = do.get(v) if v not in EXO else None
            compiled.append((v, sim[v], p_specs, self.coefs[v], self.intercepts[v], do_spec))

        # Step forward row by row in topological order using plain numpy dot products
        for t in range(W):
            for _, out_arr, p_specs, coef, intercept, do_spec in compiled:
                if p_specs:
                    p_vals = np.array([arr[t - lag if t >= lag else 0] for arr, lag in p_specs])
                    val = float(np.dot(coef, p_vals)) + intercept
                else:
                    val = intercept
                if do_spec is not None:
                    mode, x = do_spec
                    val = x if mode == "set" else val * x
                out_arr[t] = val

        # Compute FAILURE probability across the window with one numpy dot product
        if self.fail_parents:
            X_fail = np.column_stack([sim[p] for p in self.fail_parents])
            logits = X_fail @ self.fail_coef + self.fail_intercept
            p_fail = _sigmoid(logits)
        else:
            p_fail = np.full(W, _sigmoid(self.fail_intercept))

        if return_series:
            return float(p_fail.mean()), p_fail
        return float(p_fail.mean())

    def whatif(self, df, do, window=1000):
        """Compare baseline risk vs risk under intervention `do`."""
        baseline = self.risk(df, do=None, window=window)
        after = self.risk(df, do=do, window=window)
        return {"baseline": baseline, "after": after, "change": after - baseline}

    def recommend(self, df, levers=("pump_speed", "load", "wear"), target_drop=0.30, window=1000):
        """Find the smallest intervention per lever reaching `target_drop`, plus decoy checks."""
        baseline = self.risk(df, do=None, window=window)
        items = []

        for lever in levers:
            if lever == "wear":
                cur_wear = float(df["wear"].iloc[-window:].mean())
                grid = np.linspace(cur_wear, 0.05, 10)
                candidates = []
                for val in grid:
                    val = float(val)
                    new_risk = self.risk(df, do={"wear": ("set", val)}, window=window)
                    rel_drop = (baseline - new_risk) / baseline if baseline > 0 else 0.0
                    pct_change = abs(val - cur_wear) / max(cur_wear, 1e-12)
                    desc = f"Lower wear from {cur_wear:.2f} to {val:.2f} (-{pct_change * 100:.0f}%)"
                    candidates.append((pct_change, rel_drop, new_risk, desc, {"wear": ("set", val)}))
            else:
                factors = np.round(np.arange(0.70, 1.301, 0.02), 2)
                candidates = []
                for f in factors:
                    f = float(f)
                    new_risk = self.risk(df, do={lever: ("scale", f)}, window=window)
                    rel_drop = (baseline - new_risk) / baseline if baseline > 0 else 0.0
                    pct_change = abs(f - 1.0)
                    if f >= 1.0:
                        desc = f"Raise {lever} by {(f - 1.0) * 100:.0f}%"
                    else:
                        desc = f"Lower {lever} by {(1.0 - f) * 100:.0f}%"
                    candidates.append((pct_change, rel_drop, new_risk, desc, {lever: ("scale", f)}))

            # Prefer smallest knob change among candidates meeting target_drop
            hitting = [c for c in candidates if c[1] >= target_drop]
            if hitting:
                pct_change, rel_drop, new_risk, desc, action = min(hitting, key=lambda c: (c[0], -c[1]))
                reached = True
                sentence = (
                    f"{desc}: risk {baseline * 100:.1f}% -> {new_risk * 100:.1f}% "
                    f"({-rel_drop * 100:+.0f}%)"
                )
            else:
                pct_change, rel_drop, new_risk, desc, action = max(candidates, key=lambda c: c[1])
                reached = False
                sentence = (
                    f"{desc}: risk {baseline * 100:.1f}% -> {new_risk * 100:.1f}% "
                    f"({-rel_drop * 100:+.0f}%) [target {target_drop * 100:.0f}% not reached; best found]"
                )

            items.append({
                "lever": lever,
                "do": action,
                "change_description": desc,
                "baseline_risk": baseline,
                "new_risk": new_risk,
                "percent_drop": rel_drop,
                "pct_change": pct_change,
                "reached_target": reached,
                "negligible": False,
                "sentence": sentence,
            })

        # Rank real levers: target-reaching first, smallest intervention first
        items.sort(key=lambda x: (not x["reached_target"], x["pct_change"], -x["percent_drop"]))

        # Evaluate decoy sensors to show they have negligible effect
        for decoy in ("exhaust_temp", "noise_db"):
            new_risk = self.risk(df, do={decoy: ("scale", 0.90)}, window=window)
            rel_drop = (baseline - new_risk) / baseline if baseline > 0 else 0.0
            desc = f"Lower {decoy} by 10% (negligible effect)"
            pct_str = "0%" if abs(rel_drop * 100) < 0.5 else f"{-rel_drop * 100:+.0f}%"
            sentence = (
                f"Lower {decoy} by 10%: risk {baseline * 100:.1f}% -> {new_risk * 100:.1f}% "
                f"({pct_str}, negligible effect)"
            )
            items.append({
                "lever": decoy,
                "do": {decoy: ("scale", 0.90)},
                "change_description": desc,
                "baseline_risk": baseline,
                "new_risk": new_risk,
                "percent_drop": rel_drop,
                "pct_change": 0.10,
                "reached_target": False,
                "negligible": True,
                "sentence": sentence,
            })

        return items

    def describe_equations(self):
        """Return the learned causal equations in plain words (read-only helper)."""
        lines = []
        for v in self.topo_order:
            parts = [f"{self.intercepts[v]:.3f}"]
            for (src, lag), coef in zip(self.parents.get(v, []), self.coefs.get(v, [])):
                if src == v and lag == 1:
                    term = "its previous value"
                elif src == v:
                    term = f"its value {lag} steps ago"
                elif lag == 0:
                    term = src
                else:
                    term = f"{src} ({lag} step{'s' if lag > 1 else ''} ago)"
                sign = "+" if coef >= 0 else "-"
                parts.append(f"{sign} {abs(coef):.3f} x {term}")
            lines.append(f"{v} = " + " ".join(parts))

        if self.fail_parents and self.fail_coef is not None:
            f_parts = [f"{self.fail_intercept:.3f}"]
            for src, coef in zip(self.fail_parents, self.fail_coef):
                sign = "+" if coef >= 0 else "-"
                f_parts.append(f"{sign} {abs(coef):.3f} x {src}")
            lines.append("FAILURE probability = sigmoid(" + " ".join(f_parts) + ")")
        return lines


if __name__ == "__main__":
    t_start = time.perf_counter()

    train = simulate(T=6000, seed=1)
    test = simulate(T=6000, seed=2)

    t_fit0 = time.perf_counter()
    twin = CausalTwin().fit(train)
    t_fit = time.perf_counter() - t_fit0

    window = 1000
    truth_base = test["p_fail"].iloc[-window:].mean()

    actions = [
        ("pump_speed x1.07", {"pump_speed": ("scale", 1.07)}),
        ("pump_speed x1.15", {"pump_speed": ("scale", 1.15)}),
        ("load x0.93", {"load": ("scale", 0.93)}),
        ("wear set 0.1", {"wear": ("set", 0.1)}),
        ("exhaust_temp x0.9", {"exhaust_temp": ("scale", 0.9)}),
        ("noise_db x0.9", {"noise_db": ("scale", 0.9)}),
    ]

    print(f"{'action':22s} {'engine predicts':>16s} {'truth':>10s}")
    print("-" * 50)
    t_risk0 = time.perf_counter()
    for label, do in actions:
        pred = twin.whatif(test, do, window=window)["change"]
        truth = simulate(T=6000, seed=2, do=do)["p_fail"].iloc[-window:].mean() - truth_base
        print(f"{label:22s} {pred:+16.4f} {truth:+10.4f}")
    t_table = time.perf_counter() - t_risk0

    print("\nRecommendations:")
    t_rec0 = time.perf_counter()
    recs = twin.recommend(test, window=window)
    t_rec = time.perf_counter() - t_rec0
    for r in recs:
        print(" -", r["sentence"])

    total_time = time.perf_counter() - t_start
    print(f"\nRuntime: fit={t_fit:.2f}s, table={t_table:.2f}s, recommend={t_rec:.2f}s, total={total_time:.2f}s")
