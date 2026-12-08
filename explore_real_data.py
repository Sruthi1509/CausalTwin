"""Read-only exploration of Causal Chambers and RCAEval for CausalTwin feasibility."""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.linear_model import LinearRegression
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

os.environ.setdefault("CAUSALCHAMBER_QUIET", "1")
from causalchamber import datasets
from causalchamber.ground_truth import main as gt_main
from huggingface_hub import hf_hub_download

DATA_DIR = Path("data")
CC_DIR = DATA_DIR / "cc"
RCA_DIR = DATA_DIR / "rcaeval"


def explore_causal_chambers():
    """Part 1: list datasets, inspect smallest time-series interventional dataset, run feasibility."""
    print("=== PART 1: CAUSAL CHAMBERS ===")
    available = datasets.list_available()
    print(f"Total datasets listed: {len(available)}")

    # Download smallest time-series dataset with step interventions
    ds_name = "wt_changepoints_v1"
    ds = datasets.Dataset(name=ds_name, root=str(CC_DIR), download=True)
    exps = sorted(ds.available_experiments())
    print(f"\nSelected dataset: {ds_name} ({len(exps)} experiments)")

    for e in exps:
        df_e = ds.get_experiment(e).as_pandas_dataframe()
        dt = df_e["timestamp"].diff().dropna()
        n_int = int((df_e["intervention"] == 1).sum())
        lvls = sorted(df_e.loc[df_e["intervention"] == 1, "load_in"].unique().tolist())
        print(f"  {e:15s}: rows={len(df_e)}, dt_med={dt.median():.4f}s, interventions={n_int}, load_in_levels={lvls}")

    df0 = ds.get_experiment("load_in_seed_0").as_pandas_dataframe()
    df1 = ds.get_experiment("load_in_seed_1").as_pandas_dataframe()
    print("Columns:", list(df0.columns))

    gt_vars = gt_main.variables("wt", "standard")
    gt_edges = set(gt_main.edges("wt", "standard"))
    print(f"Ground-truth graph ('wt', 'standard'): {len(gt_vars)} variables, {len(gt_edges)} edges")

    # 4a) Fit dynamic linear equation for rpm_in on load_in_seed_0 and predict on load_in_seed_1
    X0 = np.column_stack([df0["load_in"].iloc[1:], df0["rpm_in"].iloc[:-1]])
    y0 = df0["rpm_in"].iloc[1:].to_numpy()
    reg = LinearRegression().fit(X0, y0)
    sim_rpm = np.zeros(len(df1))
    sim_rpm[0] = df1["rpm_in"].iloc[0]
    for t in range(1, len(df1)):
        sim_rpm[t] = reg.coef_[0] * df1["load_in"].iloc[t] + reg.coef_[1] * sim_rpm[t - 1] + reg.intercept_
    df1 = df1.copy()
    df1["sim_rpm"] = sim_rpm

    print("\n4a) Linear dynamic prediction (rpm_in[t] ~ load_in[t] + rpm_in[t-1]) on load_in_seed_1:")
    for lvl in sorted(df1["load_in"].unique()):
        sub = df1[df1["load_in"] == lvl]
        pred_m = float(sub["sim_rpm"].mean())
        meas_m = float(sub["rpm_in"].mean())
        print(f"  load_in={lvl:4.2f}: predicted={pred_m:7.1f} rpm, measured={meas_m:7.1f} rpm, diff={pred_m - meas_m:+.1f} rpm")

    # 4b) PCMCI+ on varying ground-truth variables in load_in_seed_0
    active_cols = [c for c in gt_vars if c in df0.columns and df0[c].std() > 1e-6]
    X = df0[active_cols].to_numpy(dtype=float)
    X = (X - X.mean(0)) / X.std(0)
    t0 = time.perf_counter()
    pcmci = PCMCI(dataframe=pp.DataFrame(X, var_names=active_cols), cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=0.01, reset_lagged_links=False)
    dt = time.perf_counter() - t0

    g = res["graph"]
    found_undir, found_dir = set(), set()
    for i, src in enumerate(active_cols):
        for j, dst in enumerate(active_cols):
            for tau in range(3):
                if g[i, j, tau] != "" and src != dst:
                    found_undir.add(frozenset((src, dst)))
                    if g[i, j, tau] == "-->":
                        found_dir.add((src, dst))

    gt_sub_dir = {(a, b) for a, b in gt_edges if a in active_cols and b in active_cols}
    gt_sub_undir = {frozenset((a, b)) for a, b in gt_sub_dir}
    print(f"\n4b) PCMCI+ on {len(active_cols)} varying GT variables ({len(df0)} rows): runtime={dt:.2f}s")
    print(f"  Undirected found={len(found_undir)}, GT matches={len(found_undir & gt_sub_undir)}/{len(gt_sub_undir)}")
    print(f"  Directed found={len(found_dir)}, GT matches={len(found_dir & gt_sub_dir)}/{len(gt_sub_dir)}")
    print(f"  Directed matches: {sorted(found_dir & gt_sub_dir)}")


def explore_rcaeval():
    """Part 2: inspect HF cases.parquet, download one RE1-OB case, run PCMCI+ (max 2 attempts)."""
    print("\n=== PART 2: RCAEVAL (ONLINE BOUTIQUE RE1) ===")
    cases_path = hf_hub_download("phamquiluan/RCAEval", "cases.parquet", repo_type="dataset", local_dir=str(RCA_DIR))
    cases_df = pd.read_parquet(cases_path)
    re1_ob = cases_df[cases_df["dataset"] == "RE1-OB"]
    print(f"Total cases in index: {len(cases_df)}, RE1-OB cases: {len(re1_ob)}")

    case_name = "re1ob_adservice_cpu_1"
    for fname in ("inject_time.txt", "metrics.parquet"):
        hf_hub_download("phamquiluan/RCAEval", f"{case_name}/{fname}", repo_type="dataset", local_dir=str(RCA_DIR))

    case_dir = RCA_DIR / case_name
    inj_time = int((case_dir / "inject_time.txt").read_text().strip())
    df = pd.read_parquet(case_dir / "metrics.parquet")
    row = re1_ob[re1_ob["case"] == case_name].iloc[0]

    diffs = df["time"].diff().dropna()
    n_before = int((df["time"] < inj_time).sum())
    n_after = int((df["time"] >= inj_time).sum())
    sz_inj = (case_dir / "inject_time.txt").stat().st_size
    sz_met = (case_dir / "metrics.parquet").stat().st_size

    print(f"Case: {case_name} | root_cause_service={row['root_cause_service']} | fault={row['fault']} ({row['fault_description']})")
    print(f"Metrics={df.shape[1]-1}, Timesteps={len(df)} (before={n_before}, after={n_after}), dt_med={diffs.median():.1f}s")
    print(f"File sizes: inject_time.txt={sz_inj} B, metrics.parquet={sz_met} B")

    metric_cols = [c for c in df.columns if c != "time" and df[c].std() > 1e-9]
    ad_cols = [c for c in metric_cols if c.startswith("adservice")]
    lat_err_cols = [c for c in metric_cols if ("latency" in c or "error" in c) and c not in ad_cols]
    other_cols = [c for c in metric_cols if c not in ad_cols and c not in lat_err_cols]

    for attempt, (n_met, tau_max, alpha) in enumerate([(20, 2, 0.01), (16, 1, 0.05)], start=1):
        selected = (ad_cols + lat_err_cols[:10] + other_cols)[:n_met]
        X = df[selected].to_numpy(dtype=float)
        X = (X - X.mean(0)) / X.std(0)
        t0 = time.perf_counter()
        pcmci = PCMCI(dataframe=pp.DataFrame(X, var_names=selected), cond_ind_test=ParCorr(), verbosity=0)
        res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha, reset_lagged_links=False)
        dt = time.perf_counter() - t0

        g = res["graph"]
        G = nx.DiGraph()
        G.add_nodes_from(selected)
        dir_edges = 0
        for i, src in enumerate(selected):
            for j, dst in enumerate(selected):
                for tau in range(tau_max + 1):
                    if g[i, j, tau] == "-->" and src != dst:
                        G.add_edge(src, dst)
                        dir_edges += 1

        targets = [c for c in selected if "latency" in c or "error" in c]
        paths = [nx.shortest_path(G, "adservice_cpu", t) for t in targets if nx.has_path(G, "adservice_cpu", t)]
        print(f"Attempt {attempt} ({len(selected)} metrics, tau_max={tau_max}, alpha={alpha}): runtime={dt:.2f}s, directed_edges={dir_edges}, paths_from_adservice_cpu={paths}")


if __name__ == "__main__":
    explore_causal_chambers()
    explore_rcaeval()

