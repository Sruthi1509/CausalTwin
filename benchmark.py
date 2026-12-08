"""Benchmark CausalTwin across 20 jittered factories (seeds 100-119) and save benchmark.json."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from simulator import VARS, TRUE_EDGES
from engine import CausalTwin
from factory import make_factory, DEFAULT_JITTER

BENCH_ACTIONS = {
    "pump_speed x1.07": {"pump_speed": ("scale", 1.07)},
    "pump_speed x1.15": {"pump_speed": ("scale", 1.15)},
    "load x0.93": {"load": ("scale", 0.93)},
    "wear set 0.1": {"wear": ("set", 0.1)},
    "exhaust_temp x0.9": {"exhaust_temp": ("scale", 0.9)},
    "noise_db x0.9": {"noise_db": ("scale", 0.9)},
}


def _eval_one_factory(seed):
    """Fit CausalTwin + normal ML on one jittered factory and measure accuracy."""
    sim_fn = make_factory(seed, jitter=DEFAULT_JITTER)
    train = sim_fn(T=6000, seed=seed * 10 + 1)
    test = sim_fn(T=6000, seed=seed * 10 + 2)

    twin = CausalTwin().fit(train)
    naive = GradientBoostingClassifier(random_state=0).fit(train[VARS], train["fail"])

    truth_adj = {frozenset((a, b)) for a, b, _ in TRUE_EDGES if a != b}
    engine_adj = {frozenset((u, v)) for u, v in twin.full_graph.edges()}
    expert_adj = {frozenset(("wear", "vibration")), frozenset(("wear", "oil_pressure"))}
    fail_adj = {frozenset((p, "FAILURE")) for p in twin.fail_parents}
    data_adj = engine_adj - expert_adj - fail_adj

    data_hits = len(data_adj & truth_adj)
    fail_hits = len(fail_adj & truth_adj)
    expert_hits = len((expert_adj & engine_adj) & truth_adj)
    hits = len(engine_adj & truth_adj)
    precision = float(hits / max(len(engine_adj), 1))
    failure_causes_correct = set(twin.fail_parents) == {"motor_temp", "vibration"}

    sub = test.iloc[-1000:]
    truth_base = float(sub["p_fail"].mean())
    ml_base = float(naive.predict_proba(sub[VARS])[:, 1].mean())

    errs = []
    decoy_preds = []
    ml_wrong_count = 0

    for name, do in BENCH_ACTIONS.items():
        twin_pp = twin.whatif(test, do)["change"] * 100.0
        truth_pp = (
            float(sim_fn(T=6000, seed=seed * 10 + 2, do=do)["p_fail"].iloc[-1000:].mean())
            - truth_base
        ) * 100.0

        X_do = sub[VARS].copy()
        for var, (mode, val) in do.items():
            X_do[var] = val if mode == "set" else X_do[var] * val
        ml_pp = (float(naive.predict_proba(X_do)[:, 1].mean()) - ml_base) * 100.0

        errs.append(abs(twin_pp - truth_pp))
        if name in ("exhaust_temp x0.9", "noise_db x0.9"):
            decoy_preds.append(abs(twin_pp))

        ml_wrong = (
            (ml_pp * truth_pp < 0)
            or (abs(truth_pp) < 0.5 and abs(ml_pp) > 1.0)
            or (abs(ml_pp - truth_pp) > 5.0)
        )
        if ml_wrong:
            ml_wrong_count += 1

    return {
        "seed": int(seed),
        "data_links_found": int(data_hits),
        "failure_links_found": int(fail_hits),
        "expert_links_found": int(expert_hits),
        "links_found": int(hits),
        "true_links_total": int(len(truth_adj)),
        "precision": round(precision, 4),
        "failure_causes_correct": bool(failure_causes_correct),
        "failure_causes": sorted(twin.fail_parents),
        "worst_error_pp": round(float(max(errs)), 2),
        "decoys_ignored": bool(all(d <= 0.5 for d in decoy_preds)),
        "normal_ml_wrong_count": int(ml_wrong_count),
    }


def _summarize(rows, elapsed_s):
    """Aggregate per-factory evaluation rows into a benchmark summary dict."""
    errs = [r["worst_error_pp"] for r in rows]
    links = [r["links_found"] for r in rows]
    data_links = [r["data_links_found"] for r in rows]
    ml_wrong = [r["normal_ml_wrong_count"] for r in rows]
    all_ok = [
        r["failure_causes_correct"] and r["decoys_ignored"] and r["worst_error_pp"] <= 3.0
        for r in rows
    ]
    return {
        "num_factories": len(rows),
        "jitter": DEFAULT_JITTER,
        "median_data_links_found": float(np.median(data_links)),
        "median_links_found": float(np.median(links)),
        "worst_links_found": int(min(links)),
        "median_worst_error_pp": round(float(np.median(errs)), 2),
        "worst_case_error_pp": round(float(max(errs)), 2),
        "failure_causes_correct_count": int(sum(r["failure_causes_correct"] for r in rows)),
        "decoys_ignored_count": int(sum(r["decoys_ignored"] for r in rows)),
        "all_checks_passed_count": int(sum(all_ok)),
        "median_normal_ml_wrong": float(np.median(ml_wrong)),
        "runtime_seconds": round(elapsed_s, 2),
    }


def main():
    t0 = time.perf_counter()
    seeds = list(range(100, 120))
    holdout_seeds = list(range(300, 320))
    workers = min(os.cpu_count() or 2, 4)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_eval_one_factory, seeds))
    t_main = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        holdout_rows = list(pool.map(_eval_one_factory, holdout_seeds))
    t_hold = time.perf_counter() - t1

    summary = _summarize(rows, t_main)
    holdout_summary = _summarize(holdout_rows, t_hold)

    payload = {
        "summary": summary,
        "factories": rows,
        "holdout_summary": holdout_summary,
        "holdout_factories": holdout_rows,
    }
    with open("benchmark.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("Benchmark summary:", json.dumps(summary, indent=2))
    print("Hold-out summary:", json.dumps(holdout_summary, indent=2))


if __name__ == "__main__":
    main()

