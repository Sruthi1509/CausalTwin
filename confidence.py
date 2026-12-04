"""Confidence and stability analysis for CausalTwin using contiguous time windows."""
import json
import time
import numpy as np
import networkx as nx
import statsmodels.api as sm

from simulator import simulate, VARS
from discover import discover_graph
from engine import CausalTwin, FAILURE_P

# Same six test interventions as in engine.py
DEFAULT_ACTIONS = {
    "pump_speed x1.07": {"pump_speed": ("scale", 1.07)},
    "pump_speed x1.15": {"pump_speed": ("scale", 1.15)},
    "load x0.93": {"load": ("scale", 0.93)},
    "wear set 0.1": {"wear": ("set", 0.1)},
    "exhaust_temp x0.9": {"exhaust_temp": ("scale", 0.9)},
    "noise_db x0.9": {"noise_db": ("scale", 0.9)},
}


def _sample_windows(train_df, B=20, L=3500, seed=42):
    """Pick B random contiguous chunks of length L so time order stays intact."""
    # Note: overlapping windows share data, so the estimated ranges are a little too narrow.
    rng = np.random.default_rng(seed)
    max_start = len(train_df) - L
    starts = rng.integers(0, max_start + 1, size=B)
    return [train_df.iloc[s : s + L].reset_index(drop=True) for s in starts]


def edge_stability(train_df, model=None, B=20, L=3500, seed=42):
    """Measure how often each discovered link and its arrow direction appear across windows."""
    if model is None:
        model = CausalTwin().fit(train_df)

    windows = _sample_windows(train_df, B=B, L=L, seed=seed)
    adj_counts = {}  # frozenset({a, b}) -> count of windows with a link either way
    dir_counts = {}  # (src, dst) -> count of windows with oriented src -> dst

    for win in windows:
        edges = discover_graph(win)
        seen_adj = set()
        seen_dir = set()
        for e in edges:
            src, dst = e["source"], e["target"]
            if src == dst:
                continue  # skip self-links
            pair = frozenset((src, dst))
            seen_adj.add(pair)
            if e["oriented"]:
                seen_dir.add((src, dst))

        for pair in seen_adj:
            adj_counts[pair] = adj_counts.get(pair, 0) + 1
        for edge in seen_dir:
            dir_counts[edge] = dir_counts.get(edge, 0) + 1

    # Summarize one dominant (source, target) entry per undirected pair
    expert_pairs = {("wear", "vibration"), ("wear", "oil_pressure")}
    results = []
    seen_pairs = set()
    for pair, adj_cnt in adj_counts.items():
        u, v = sorted(pair)
        # Keep FAILURE as target if present, otherwise pick the more frequent arrow direction
        if "FAILURE" in pair:
            src, dst = (v, u) if u == "FAILURE" else (u, v)
        elif dir_counts.get((u, v), 0) >= dir_counts.get((v, u), 0):
            src, dst = u, v
        else:
            src, dst = v, u

        # Edges involving FAILURE from discover_graph are not used directly (Logit selects FAILURE parents)
        involves_failure = (src == "FAILURE" or dst == "FAILURE")
        used = False if involves_failure else (
            model.full_graph.has_edge(src, dst) or model.full_graph.has_edge(dst, src)
        )
        is_expert = (src, dst) in expert_pairs or (dst, src) in expert_pairs
        seen_pairs.add(frozenset((src, dst)))

        results.append({
            "source": src,
            "target": dst,
            "adjacency_stability": 1.0 if is_expert else adj_cnt / B,
            "direction_stability": 1.0 if is_expert else dir_counts.get((src, dst), 0) / B,
            "used_by_engine": used,
            "edge_source": "expert" if is_expert else "data",
        })

    # Add expert links if not already discovered in data windows
    for src, dst in sorted(expert_pairs):
        if frozenset((src, dst)) not in seen_pairs:
            results.append({
                "source": src,
                "target": dst,
                "adjacency_stability": 1.0,
                "direction_stability": 1.0,
                "used_by_engine": model.full_graph.has_edge(src, dst),
                "edge_source": "expert",
            })

    # Sort most stable links first
    results.sort(key=lambda x: (-x["adjacency_stability"], -x["direction_stability"], x["source"], x["target"]))
    return results


def failure_parent_stability(train_df, B=20, L=3500, seed=42):
    """Measure how often each sensor has p < FAILURE_P in a standardized Logit model for failure."""
    windows = _sample_windows(train_df, B=B, L=L, seed=seed)
    counts = {v: 0 for v in VARS}

    for win in windows:
        # Put all 13 sensors on the same scale before fitting Logit
        X_std = (win[VARS] - win[VARS].mean()) / win[VARS].std()
        X_logit = sm.add_constant(X_std)
        res = sm.Logit(win["fail"], X_logit).fit(disp=False)
        for v in VARS:
            if res.pvalues[v] < FAILURE_P:
                counts[v] += 1

    return {v: counts[v] / B for v in VARS}


def effect_intervals(train_df, test_df, actions, model=None, B=20, L=3500, seed=42, window=1000):
    """Refit CausalTwin on each window to get 90% intervals and confidence labels per action."""
    if model is None:
        model = CausalTwin().fit(train_df)

    windows = _sample_windows(train_df, B=B, L=L, seed=seed)
    preds = {name: [] for name in actions}

    # Fit one CausalTwin per window and predict every action's risk change
    for win in windows:
        twin = CausalTwin().fit(win)
        for name, do in actions.items():
            preds[name].append(float(twin.whatif(test_df, do, window=window)["change"]))

    # Baseline risk and ground truth changes on seed=2 using the same last-window logic
    baseline_risk = float(model.risk(test_df, window=window))
    truth_base = float(test_df["p_fail"].iloc[-window:].mean())
    results = {}
    for name, do in actions.items():
        vals = np.asarray(preds[name], dtype=float)
        mean = float(np.mean(vals))
        p05 = float(np.percentile(vals, 5))
        p95 = float(np.percentile(vals, 95))
        truth = float(
            simulate(T=len(test_df), seed=2, do=do)["p_fail"].iloc[-window:].mean() - truth_base
        )

        # Share of windows where the intervention produced a non-trivial effect
        present_mask = np.abs(vals) > 1e-4
        effect_present_fraction = float(np.mean(present_mask))
        present_vals = vals[present_mask]
        same_sign = len(present_vals) > 0 and (
            bool(np.all(present_vals > 0)) or bool(np.all(present_vals < 0))
        )

        # Check whether the full-data model has a causal path from lever to FAILURE
        lever = next(iter(do.keys()))
        has_path = (
            lever in model.full_graph
            and "FAILURE" in model.full_graph
            and nx.has_path(model.full_graph, lever, "FAILURE")
        )

        # Apply label rules in order
        if not has_path:
            label = "No effect expected (no causal path found)"
        elif effect_present_fraction >= 0.9 and not (p05 <= 0.0 <= p95) and (p95 - p05) <= 0.5 * abs(mean):
            label = "High"
        elif effect_present_fraction >= 0.7 and same_sign:
            label = "Medium"
        else:
            label = "Low / no clear effect"

        results[name] = {
            "do": do,
            "mean": mean,
            "p05": p05,
            "p95": p95,
            "truth": truth,
            "baseline_risk": baseline_risk,
            "effect_present_fraction": effect_present_fraction,
            "label": label,
        }

    return results


def _describe_action(do_name):
    """Turn an action label like 'pump_speed x1.07' into plain English."""
    parts = do_name.split()
    if len(parts) == 2 and parts[1].startswith("x"):
        factor = float(parts[1][1:])
        pct = abs(factor - 1.0) * 100.0
        verb = "Raising" if factor >= 1.0 else "Lowering"
        return f"{verb} it {pct:.0f}%"
    if len(parts) == 3 and parts[1] == "set":
        return f"Setting it to {parts[2]}"
    return f"Applying {do_name}"


def explain(model, lever, do_name, result, test_df=None):
    """Explain the causal paths from a lever to FAILURE and summarize the predicted effect."""
    if lever not in model.full_graph or "FAILURE" not in model.full_graph:
        paths = []
    else:
        paths = list(nx.all_simple_paths(model.full_graph, source=lever, target="FAILURE"))

    if not paths:
        return (
            f"{lever} ({do_name}): No causal path to failure was found, "
            "so changing it is predicted to have no effect."
        )

    # Use baseline risk from whatif() when test_df is given, otherwise from result
    if test_df is not None:
        wi = model.whatif(test_df, result["do"])
        baseline = wi["baseline"]
    else:
        baseline = result["baseline_risk"]

    mean = result["mean"]
    after = baseline + mean
    p05 = result["p05"]
    p95 = result["p95"]
    label = result["label"]

    path_text = "; ".join(" -> ".join(p) for p in paths)
    action_text = _describe_action(do_name)
    direction = "lower" if mean < 0 else "raise"

    # Format range in percentage points (ordered positive magnitudes if same-sign lowering)
    if p05 <= 0 and p95 <= 0:
        range_str = f"{abs(p95) * 100.0:.1f} to {abs(p05) * 100.0:.1f} points"
    elif p05 >= 0 and p95 >= 0:
        range_str = f"{p05 * 100.0:.1f} to {p95 * 100.0:.1f} points"
    else:
        range_str = f"{p05 * 100.0:+.1f} to {p95 * 100.0:+.1f} points"

    return (
        f"{lever} affects failure through: {path_text}. "
        f"{action_text} is predicted to {direction} failure probability by "
        f"{abs(mean) * 100.0:.1f} percentage points ({baseline * 100.0:.1f}% -> {after * 100.0:.1f}%). "
        f"Range across data samples: {range_str}. Confidence: {label}."
    )


if __name__ == "__main__":
    t0 = time.perf_counter()

    train = simulate(T=6000, seed=1)
    test = simulate(T=6000, seed=2)

    # Fit one reference CausalTwin on the full training data
    twin = CausalTwin().fit(train)
    baseline_risk = float(twin.whatif(test, {})["baseline"])

    # 1. Edge discovery stability across 20 contiguous windows
    edges_stab = edge_stability(train, model=twin, B=20, L=3500)

    # 2. Failure parent stability across 20 contiguous windows
    fail_stab = failure_parent_stability(train, B=20, L=3500)

    # 3. Effect intervals and truth comparison across 20 contiguous windows
    intervals = effect_intervals(train, test, DEFAULT_ACTIONS, model=twin, B=20, L=3500)

    # 4. Plain-English explanations and causal path lists for each action
    actions_out = {}
    for action_name, do_dict in DEFAULT_ACTIONS.items():
        lever = next(iter(do_dict.keys()))
        res = intervals[action_name]
        paths = (
            list(nx.all_simple_paths(twin.full_graph, source=lever, target="FAILURE"))
            if (lever in twin.full_graph and "FAILURE" in twin.full_graph)
            else []
        )
        sentence = explain(twin, lever, action_name, res, test_df=test)
        actions_out[action_name] = {
            "do": res["do"],
            "mean": res["mean"],
            "p05": res["p05"],
            "p95": res["p95"],
            "truth": res["truth"],
            "effect_present_fraction": res["effect_present_fraction"],
            "label": res["label"],
            "sentence": sentence,
            "path": paths,
        }

    # Print readable summary
    print("Stable discovered & expert links (adjacency_stability >= 0.50):")
    print(f"  {'source':15s} -> {'target':15s} {'adj':>6s} {'dir':>6s} {'used':>6s}  {'origin'}")
    for row in edges_stab:
        if row["adjacency_stability"] >= 0.50:
            print(
                f"  {row['source']:15s} -> {row['target']:15s} "
                f"{row['adjacency_stability']:6.2f} {row['direction_stability']:6.2f} "
                f"{str(row['used_by_engine']):>6s}  {row['edge_source']}"
            )

    print(f"\nFailure parent stability (fraction with p < {FAILURE_P}):")
    for v, frac in sorted(fail_stab.items(), key=lambda kv: -kv[1]):
        if frac > 0:
            print(f"  {v:15s}: {frac:.2f}")

    print(f"\nIntervention effect intervals (baseline risk = {baseline_risk * 100:.1f}%):")
    print(f"  {'action':20s} {'mean':>9s} {'90% range':>20s} {'truth':>9s} {'present':>8s}  {'label'}")
    print("  " + "-" * 90)
    for name, res in actions_out.items():
        rng_str = f"[{res['p05']:+.4f}, {res['p95']:+.4f}]"
        print(
            f"  {name:20s} {res['mean']:+9.4f} {rng_str:>20s} "
            f"{res['truth']:+9.4f} {res['effect_present_fraction']:8.2f}  {res['label']}"
        )

    print("\nCausal explanations:")
    for name, res in actions_out.items():
        print(" -", res["sentence"])

    # Save all results to confidence.json with exact top-level keys
    payload = {
        "edges": edges_stab,
        "failure_parents": fail_stab,
        "actions": actions_out,
        "baseline_risk": baseline_risk,
    }
    with open("confidence.json", "w") as f:
        json.dump(payload, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved confidence.json in {elapsed:.1f}s")

