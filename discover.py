"""Block 3: discover the cause-effect map from data only, then score it vs the truth."""
import json
import numpy as np
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
from simulator import simulate, VARS, TRUE_EDGES


def remove_waves(df_vars):
    """Step 1: daily up-and-down waves make unrelated sensors look linked. Remove them."""
    T = len(df_vars)
    t = np.arange(T)
    S = np.column_stack(
        [f(2 * np.pi * k * t / P) for P in (144, 288) for k in (1, 2) for f in (np.sin, np.cos)]
        + [np.ones(T), t / T]
    )
    X = df_vars.values.astype(float)
    for j in range(X.shape[1]):
        X[:, j] -= S @ np.linalg.lstsq(S, X[:, j], rcond=None)[0]
    return X


def discover_graph(df, tau_max=2):
    cols = VARS + ["fail"]
    X = np.column_stack([remove_waves(df[VARS]), df["fail"].values.astype(float)])
    X = (X - X.mean(0)) / X.std(0)  # put every sensor on the same scale

    # Step 2: PCMCI+ finds links, including ones that happen at the same moment
    pcmci = PCMCI(dataframe=pp.DataFrame(X, var_names=cols), cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=0.01, reset_lagged_links=False)
    g, val = res["graph"], res["val_matrix"]

    edges = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            for tau in range(tau_max + 1):
                if g[i, j, tau] == "" or (i == j and tau == 0):
                    continue
                src, dst = cols[i], ("FAILURE" if cols[j] == "fail" else cols[j])
                if src == "fail":  # failure is a result, never a cause
                    continue
                edges.append(dict(source=src, target=dst, lag=tau,
                                  oriented=(g[i, j, tau] == "-->"),
                                  strength=float(abs(val[i, j, tau]))))
    return edges


def score_graph(edges):
    edges = [e for e in edges if e["source"] != e["target"]]  # self-lag links not scored
    truth = {(a, b) for a, b, _ in TRUE_EDGES if a != b}
    truth_adj = {frozenset(e) for e in truth}
    found_adj = {frozenset((e["source"], e["target"])) for e in edges}
    found_dir = {(e["source"], e["target"]) for e in edges if e["oriented"]}
    hits = found_adj & truth_adj
    out = dict(
        true_links=len(truth_adj), hits=len(hits),
        missed=sorted(tuple(sorted(x)) for x in truth_adj - found_adj),
        extra=sorted(tuple(sorted(x)) for x in found_adj - truth_adj),
        precision=len(hits) / max(len(found_adj), 1), recall=len(hits) / len(truth_adj),
        direction_correct=len(found_dir & truth), direction_wrong=len(found_dir - truth),
    )
    return out


if __name__ == "__main__":
    df = simulate(T=6000, seed=1)
    edges = discover_graph(df)
    s = score_graph(edges)
    print(f"Found {s['hits']} of {s['true_links']} true links "
          f"(precision {s['precision']:.2f}, recall {s['recall']:.2f})")
    print("Missed:", s["missed"])
    print("Extra (wrong) links:", s["extra"])
    print(f"Arrow direction: {s['direction_correct']} correct, {s['direction_wrong']} wrong")
    json.dump(edges, open("discovered_graph.json", "w"), indent=2)
    print("Saved discovered_graph.json")
