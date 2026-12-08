"""Run CausalTwin-style risk, failure-cause selection, and PCMCI+ discovery on NASA C-MAPSS FD002."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Maximum Likelihood optimization failed.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cmapss" / "train_FD002.txt"
OUT_PATH = ROOT / "real_data.json"

ALL_COLS = ["unit", "cycle", "setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
FAILURE_P = 0.01
TAU_MAX = 2
N_RESAMPLES = 20
DISCOVERY_ENGINES = 30
SEED = 42


def plain_name(col: str) -> str:
    """Return plain-English label for C-MAPSS columns without inventing unprinted sensor meanings."""
    if col.startswith("setting_"):
        return f"Operating setting {col.split('_')[1]}"
    if col.startswith("s") and col[1:].isdigit():
        return f"Sensor {col[1:]}"
    return col


def load_fd002(path: Path = DATA_PATH) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load FD002 training trajectories, compute RUL <= 30 warning label, drop constant columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    df["warning"] = (df["rul"] <= 30).astype(int)

    candidates = [c for c in ALL_COLS if c not in ("unit", "cycle")]
    dropped = [c for c in candidates if df[c].nunique(dropna=False) <= 1 or float(df[c].std()) < 1e-12]
    kept = [c for c in candidates if c not in dropped]
    return df, kept, dropped


def split_by_engine(df: pd.DataFrame, train_frac: float = 0.7, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """Split trajectories 70/30 by engine unit ID, never splitting inside an engine."""
    units = np.array(sorted(df["unit"].unique()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(units)
    n_train = int(round(train_frac * len(units)))
    train_units = sorted(int(u) for u in perm[:n_train])
    test_units = sorted(int(u) for u in perm[n_train:])
    train_df = df[df["unit"].isin(train_units)].reset_index(drop=True)
    test_df = df[df["unit"].isin(test_units)].reset_index(drop=True)
    return train_df, test_df, train_units, test_units


def backward_elim_logit(X_df: pd.DataFrame, y: np.ndarray, cols: list[str], p_thresh: float = FAILURE_P) -> list[str]:
    """Mirror engine.py backward elimination on standardized sm.Logit until all kept have p < p_thresh."""
    remaining = list(cols)
    while remaining:
        X_logit = sm.add_constant(X_df[remaining], has_constant="add")
        try:
            res = sm.Logit(y, X_logit).fit(disp=False)
        except Exception:
            res = sm.Logit(y, X_logit).fit_regularized(disp=False, alpha=1e-4)
        pvals = res.pvalues[remaining]
        worst_col = str(pvals.idxmax())
        if float(pvals[worst_col]) < p_thresh:
            break
        remaining.remove(worst_col)
    return remaining


def choose_train_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Pick probability threshold on train engines only by maximizing F1."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        pred = (probs >= thr).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def measure_per_row_us(model, X_test, n_repeats: int = 20) -> float:
    """Measure average inference latency per test row in microseconds."""
    n_rows = len(X_test)
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        _ = model.predict_proba(X_test)
    elapsed = time.perf_counter() - t0
    return round((elapsed / (n_repeats * n_rows)) * 1e6, 3)


def run_discovery_30_engines(
    train_df: pd.DataFrame,
    X_train_std: pd.DataFrame,
    first_30_units: list[int],
    feat_cols: list[str],
    setting_cols: list[str],
) -> dict:
    """Run PCMCI+ (tau_max=2) on first 30 train engines with explicit engine-boundary masks."""
    sub_idx = train_df["unit"].isin(first_30_units)
    sub_meta = train_df.loc[sub_idx, ["unit", "cycle"]].reset_index(drop=True)
    X_sub = X_train_std.loc[sub_idx, feat_cols].to_numpy(dtype=float)

    # Re-standardize strictly over these 30 engines (avoid divide-by-zero)
    stds = X_sub.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    X_sub = (X_sub - X_sub.mean(axis=0)) / stds

    mask = np.zeros_like(X_sub, dtype=bool)
    engine_starts = np.where(sub_meta["cycle"].to_numpy() == 1)[0]
    for s in engine_starts:
        end_mask = min(s + TAU_MAX, len(mask))
        mask[s:end_mask, :] = True

    t0 = time.perf_counter()
    dataframe = pp.DataFrame(X_sub, mask=mask, var_names=feat_cols)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(mask_type="y"), verbosity=0)
    res = pcmci.run_pcmciplus(
        tau_min=0,
        tau_max=TAU_MAX,
        pc_alpha=0.01,
        contemp_collider_rule="none",
        max_conds_dim=1,
        max_conds_py=2,
        max_conds_px=2,
        reset_lagged_links=False,
    )
    runtime_s = round(time.perf_counter() - t0, 2)

    g, val = res["graph"], res["val_matrix"]
    links = []
    seen_undirected = set()
    n_vars = len(feat_cols)
    for i in range(n_vars):
        for j in range(n_vars):
            for tau in range(TAU_MAX + 1):
                edge_sym = g[i, j, tau]
                if edge_sym in ("", "<--") or (i == j and tau == 0):
                    continue
                if edge_sym == "-->":
                    oriented = True
                elif tau == 0:
                    pair = tuple(sorted((i, j)))
                    if pair in seen_undirected:
                        continue
                    seen_undirected.add(pair)
                    oriented = False
                else:
                    continue

                src, dst = feat_cols[i], feat_cols[j]
                strength = float(abs(val[i, j, tau]))
                lag_phrase = "same cycle" if tau == 0 else ("1 cycle later" if tau == 1 else f"{tau} cycles later")
                arrow = "->" if oriented else "--"
                links.append({
                    "source": src,
                    "target": dst,
                    "lag": int(tau),
                    "oriented": oriented,
                    "strength": round(strength, 4),
                    "from_setting": (src in setting_cols) or ((not oriented) and (dst in setting_cols)),
                    "oriented_from_setting": oriented and (src in setting_cols),
                    "plain_words": f"{plain_name(src)} {arrow} {plain_name(dst)} ({lag_phrase}, strength {strength:.3f})",
                })

    links_sorted = sorted(links, key=lambda x: -x["strength"])
    cross_sorted = [lk for lk in links_sorted if lk["source"] != lk["target"]]
    return {
        "engines_used": int(len(first_30_units)),
        "rows_used": int(len(X_sub)),
        "masked_boundary_rows": int(mask[:, 0].sum()),
        "runtime_s": runtime_s,
        "total_links": int(len(links_sorted)),
        "oriented_links": int(sum(1 for lk in links_sorted if lk["oriented"])),
        "undirected_links": int(sum(1 for lk in links_sorted if not lk["oriented"])),
        "links_from_settings": int(sum(1 for lk in links_sorted if lk["oriented_from_setting"])),
        "links_involving_settings": int(sum(1 for lk in links_sorted if lk["from_setting"])),
        "cross_variable_links": int(len(cross_sorted)),
        "top_10_links": links_sorted[:10],
        "top_10_cross_links": cross_sorted[:10],
    }


def evaluate_mode(
    mode_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_units: list[int],
    test_units: list[int],
    feat_cols: list[str],
    setting_cols: list[str],
    sensor_cols: list[str],
) -> dict:
    """Run failure-cause selection, logistic risk model, GBDT baseline, 20 engine resamples, and PCMCI+."""
    print(f"[{mode_name}] Preparing features...", flush=True)
    regime_info = None
    if mode_name == "raw":
        tr_means = train_df[feat_cols].mean()
        tr_stds = train_df[feat_cols].std().replace(0.0, 1.0)
        X_tr_logit = (train_df[feat_cols] - tr_means) / tr_stds
        X_te_logit = (test_df[feat_cols] - tr_means) / tr_stds
        X_tr_gb = train_df[feat_cols].copy()
        X_te_gb = test_df[feat_cols].copy()
    else:
        set_means = train_df[setting_cols].mean()
        set_stds = train_df[setting_cols].std().replace(0.0, 1.0)
        Z_set_tr = (train_df[setting_cols] - set_means) / set_stds
        Z_set_te = (test_df[setting_cols] - set_means) / set_stds

        km = KMeans(n_clusters=6, random_state=SEED, n_init=10)
        reg_tr = km.fit_predict(Z_set_tr)
        reg_te = km.predict(Z_set_te)

        global_stds = train_df[sensor_cols].std().replace(0.0, 1.0)
        X_tr_sens = pd.DataFrame(index=train_df.index, columns=sensor_cols, dtype=float)
        X_te_sens = pd.DataFrame(index=test_df.index, columns=sensor_cols, dtype=float)
        for k in range(6):
            m_tr = reg_tr == k
            m_te = reg_te == k
            sub_tr = train_df.loc[m_tr, sensor_cols]
            mu_k = sub_tr.mean()
            sd_k = sub_tr.std().where(lambda s: s > 1e-8, global_stds).replace(0.0, 1.0)
            X_tr_sens.loc[m_tr, sensor_cols] = (sub_tr - mu_k) / sd_k
            if m_te.any():
                X_te_sens.loc[m_te, sensor_cols] = (test_df.loc[m_te, sensor_cols] - mu_k) / sd_k

        X_tr_logit = pd.concat([Z_set_tr, X_tr_sens], axis=1)[feat_cols]
        X_te_logit = pd.concat([Z_set_te, X_te_sens], axis=1)[feat_cols]
        dropped_in_mode = [c for c in feat_cols if float(X_tr_logit[c].std()) < 1e-8]
        active_cols = [c for c in feat_cols if c not in dropped_in_mode]
        X_tr_logit = X_tr_logit[active_cols]
        X_te_logit = X_te_logit[active_cols]
        X_tr_gb = X_tr_logit.copy()
        X_te_gb = X_te_logit.copy()
        active_sensors = [c for c in sensor_cols if c in active_cols]
        regime_info = {
            "k_clusters": 6,
            "train_regime_counts": [int((reg_tr == k).sum()) for k in range(6)],
            "test_regime_counts": [int((reg_te == k).sum()) for k in range(6)],
            "dropped_constant_within_regime": dropped_in_mode,
        }

    if mode_name == "raw":
        active_cols = list(feat_cols)
        active_sensors = list(sensor_cols)
        dropped_in_mode = []

    y_tr = train_df["warning"].to_numpy(dtype=int)
    y_te = test_df["warning"].to_numpy(dtype=int)

    # 1. Logistic risk model (backward elimination + LogisticRegression)
    print(f"[{mode_name}] Running failure-cause selection + logistic risk fit...", flush=True)
    t0 = time.perf_counter()
    kept_causes = backward_elim_logit(X_tr_logit, y_tr, active_cols, p_thresh=FAILURE_P)
    select_time_s = time.perf_counter() - t0
    if not kept_causes:
        kept_causes = list(active_cols)

    t1 = time.perf_counter()
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_tr_logit[kept_causes], y_tr)
    lr_fit_time_s = time.perf_counter() - t1
    lr_total_time_s = select_time_s + lr_fit_time_s

    p_tr_lr = lr.predict_proba(X_tr_logit[kept_causes])[:, 1]
    p_te_lr = lr.predict_proba(X_te_logit[kept_causes])[:, 1]
    thr_lr = choose_train_threshold(y_tr, p_tr_lr)
    pred_te_lr = (p_te_lr >= thr_lr).astype(int)
    lr_lat_us = measure_per_row_us(lr, X_te_logit[kept_causes])

    # 2. Gradient-boosting baseline
    print(f"[{mode_name}] Training gradient-boosting baseline...", flush=True)
    t2 = time.perf_counter()
    gb = GradientBoostingClassifier(random_state=0)
    gb.fit(X_tr_gb[active_cols], y_tr)
    gb_train_time_s = time.perf_counter() - t2

    p_tr_gb = gb.predict_proba(X_tr_gb[active_cols])[:, 1]
    p_te_gb = gb.predict_proba(X_te_gb[active_cols])[:, 1]
    thr_gb = choose_train_threshold(y_tr, p_tr_gb)
    pred_te_gb = (p_te_gb >= thr_gb).astype(int)
    gb_lat_us = measure_per_row_us(gb, X_te_gb[active_cols])

    # 3. 20 bootstrap resamples of TRAIN ENGINES for failure-cause selection
    print(f"[{mode_name}] Running {N_RESAMPLES} engine-level bootstrap resamples...", flush=True)
    t3 = time.perf_counter()
    train_groups = {}
    for u, grp in train_df.groupby("unit").groups.items():
        idx = np.asarray(list(grp), dtype=int)
        train_groups[int(u)] = (X_tr_logit.loc[idx, active_cols], y_tr[idx])

    counts = {c: 0 for c in active_cols}
    resample_sizes = []
    for r in range(N_RESAMPLES):
        rng = np.random.default_rng(200 + r)
        sampled_u = rng.choice(train_units, size=len(train_units), replace=True)
        X_res = pd.concat([train_groups[int(u)][0] for u in sampled_u], axis=0, ignore_index=True)
        y_res = np.concatenate([train_groups[int(u)][1] for u in sampled_u], axis=0)
        kept_r = backward_elim_logit(X_res, y_res, active_cols, p_thresh=FAILURE_P)
        resample_sizes.append(len(kept_r))
        for c in kept_r:
            counts[c] += 1
    resample_time_s = round(time.perf_counter() - t3, 2)

    settings_kept_full = [c for c in kept_causes if c in setting_cols]
    settings_kept_resamples = {c: counts[c] for c in setting_cols if counts.get(c, 0) > 0}
    stability_rows = sorted(
        [
            {
                "feature": c,
                "label": plain_name(c),
                "is_setting": c in setting_cols,
                "kept_in_full_train": c in kept_causes,
                "kept_count_of_20": int(counts[c]),
            }
            for c in active_cols
        ],
        key=lambda x: (-x["kept_count_of_20"], not x["kept_in_full_train"], x["feature"]),
    )

    # 4. PCMCI+ (tau_max=2) on first 30 train engines with boundary masks
    print(f"[{mode_name}] Running PCMCI+ (tau_max={TAU_MAX}) on first {DISCOVERY_ENGINES} train engines...", flush=True)
    first_30 = train_units[:DISCOVERY_ENGINES]
    discovery = run_discovery_30_engines(train_df, X_tr_logit, first_30, active_cols, setting_cols)

    return {
        "mode": mode_name,
        "rows": {"total": int(len(train_df) + len(test_df)), "train": int(len(train_df)), "test": int(len(test_df))},
        "engines": {"total": int(len(train_units) + len(test_units)), "train": int(len(train_units)), "test": int(len(test_units))},
        "num_features": int(len(active_cols)),
        "num_sensors": int(len(active_sensors)),
        "num_settings": int(len(setting_cols)),
        "dropped_constant_columns": dropped_in_mode,
        "warning_rate": {
            "overall": round(float((y_tr.sum() + y_te.sum()) / (len(y_tr) + len(y_te))), 4),
            "train": round(float(y_tr.mean()), 4),
            "test": round(float(y_te.mean()), 4),
        },
        "regime_info": regime_info,
        "logistic_risk_model": {
            "auc": round(float(roc_auc_score(y_te, p_te_lr)), 4),
            "train_threshold": thr_lr,
            "precision": round(float(precision_score(y_te, pred_te_lr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, pred_te_lr, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te, pred_te_lr, zero_division=0)), 4),
            "selection_time_s": round(select_time_s, 2),
            "fit_time_s": round(lr_fit_time_s, 3),
            "training_time_s": round(lr_total_time_s, 2),
            "per_row_latency_us": lr_lat_us,
        },
        "gbdt_baseline": {
            "auc": round(float(roc_auc_score(y_te, p_te_gb)), 4),
            "train_threshold": thr_gb,
            "precision": round(float(precision_score(y_te, pred_te_gb, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, pred_te_gb, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te, pred_te_gb, zero_division=0)), 4),
            "training_time_s": round(gb_train_time_s, 2),
            "per_row_latency_us": gb_lat_us,
        },
        "failure_cause_step": {
            "p_threshold": FAILURE_P,
            "kept_full_train": kept_causes,
            "kept_count_full_train": int(len(kept_causes)),
            "any_setting_kept_full_train": len(settings_kept_full) > 0,
            "settings_kept_full_train": settings_kept_full,
            "n_engine_resamples": N_RESAMPLES,
            "any_setting_kept_resamples": len(settings_kept_resamples) > 0,
            "settings_kept_resamples": settings_kept_resamples,
            "median_kept_per_resample": float(np.median(resample_sizes)),
            "resample_runtime_s": resample_time_s,
            "feature_stability": stability_rows,
        },
        "discovery": discovery,
    }


def main() -> None:
    if not DATA_PATH.exists():
        print(f"Missing {DATA_PATH}. Run: python real_data/download_cmapss.py", file=sys.stderr)
        sys.exit(1)

    t_start = time.perf_counter()
    df, feat_cols, dropped_cols = load_fd002(DATA_PATH)
    train_df, test_df, train_units, test_units = split_by_engine(df, train_frac=0.7, seed=SEED)
    setting_cols = [c for c in SETTING_COLS if c in feat_cols]
    sensor_cols = [c for c in feat_cols if c not in setting_cols]

    raw_res = evaluate_mode("raw", train_df, test_df, train_units, test_units, feat_cols, setting_cols, sensor_cols)
    reg_res = evaluate_mode("regime_normalized", train_df, test_df, train_units, test_units, feat_cols, setting_cols, sensor_cols)

    out = {
        "dataset_label": "NASA C-MAPSS turbofan benchmark (public dataset generated by NASA's engine simulator)",
        "subset": "FD002",
        "citation": 'Saxena, Goebel, Simon, Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", PHM08',
        "warning_definition": "Remaining useful life (RUL) <= 30 cycles",
        "split": {
            "method": "70/30 split by engine unit ID (seed=42), never inside an engine",
            "total_engines": int(df["unit"].nunique()),
            "train_engines": int(len(train_units)),
            "test_engines": int(len(test_units)),
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "dropped_constant_columns": dropped_cols,
            "kept_settings": setting_cols,
            "kept_sensors": sensor_cols,
        },
        "runs": {
            "raw": raw_res,
            "regime_normalized": reg_res,
        },
        "total_script_runtime_s": round(time.perf_counter() - t_start, 2),
    }

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT_PATH} in {out['total_script_runtime_s']} s", flush=True)


if __name__ == "__main__":
    main()
