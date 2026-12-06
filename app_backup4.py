"""CausalTwin judge-ready interactive dashboard (Streamlit + Plotly + NetworkX)."""
import json
import os
import time
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier

from simulator import simulate, VARS, TRUE_EDGES
from engine import CausalTwin
from factory import make_factory, DEFAULT_JITTER
from confidence import effect_intervals

st.set_page_config(page_title="CausalTwin", layout="wide")

# Fixed semantic colors everywhere:
# blue = knob you control, red = danger/failure, grey = symptom sensor, green = correct/good
COLORS = {
    "knob": "#3B82F6",      # blue
    "danger": "#EF4444",    # red
    "symptom": "#94A3B8",   # grey
    "unused": "#475569",    # muted dark grey
    "good": "#22C55E",      # green
    "warn": "#F59E0B",      # orange (ML baseline / uncertain direction)
    "edge": "#94A3B8",      # slate grey
}

CONTROLLABLE_KNOBS = {"pump_speed", "load", "wear"}
UNUSED_SENSORS = {"humidity", "voltage"}
SYMPTOM_SENSORS = {"power", "exhaust_temp", "noise_db"}

PROOF_ACTIONS = [
    ("pump_speed x1.07", "Pump +7%", {"pump_speed": ("scale", 1.07)}),
    ("pump_speed x1.15", "Pump +15%", {"pump_speed": ("scale", 1.15)}),
    ("load x0.93", "Load -7%", {"load": ("scale", 0.93)}),
    ("wear set 0.1", "Wear -> 0.1", {"wear": ("set", 0.1)}),
    ("exhaust_temp x0.9", "Exhaust -10% (symptom)", {"exhaust_temp": ("scale", 0.9)}),
    ("noise_db x0.9", "Noise -10% (symptom)", {"noise_db": ("scale", 0.9)}),
]


def load_json_safe(path):
    """Load a JSON file safely; return (dict, error_message_or_None)."""
    if not os.path.exists(path):
        return {}, f"Missing {path}."
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return (data if isinstance(data, dict) else {}), None
    except Exception as exc:
        return {}, f"Could not read {path}: {exc}"


def naive_whatif(naive_clf, df, do, window=1000):
    """Normal ML what-if: edits input columns directly without simulating causes."""
    sub = df.iloc[-window:]
    X_base = sub[VARS]
    X_do = X_base.copy()
    for var, (mode, val) in (do or {}).items():
        if var in X_do.columns:
            X_do[var] = val if mode == "set" else X_do[var] * val
    return float(naive_clf.predict_proba(X_do)[:, 1].mean() - naive_clf.predict_proba(X_base)[:, 1].mean())


def compute_truth_for_action(sim_fn, sim_seed, scenario_len, do):
    """Compute true risk change from the simulator over the last 1,000 rows."""
    base_df = sim_fn(T=6000, seed=sim_seed)
    base = float(base_df.iloc[:scenario_len]["p_fail"].iloc[-1000:].mean())
    after_df = sim_fn(T=6000, seed=sim_seed, do=do)
    after = float(after_df.iloc[:scenario_len]["p_fail"].iloc[-1000:].mean())
    return after - base


def compute_link_breakdown(twin):
    """Break down true links in twin.full_graph by source: data alone, failure step, expert."""
    truth_adj = {frozenset((a, b)) for a, b, _ in TRUE_EDGES if a != b}
    engine_adj = {frozenset((u, v)) for u, v in twin.full_graph.edges()} if twin.full_graph else set()
    expert_adj = {frozenset(("wear", "vibration")), frozenset(("wear", "oil_pressure"))}
    fail_adj = {frozenset((p, "FAILURE")) for p in twin.fail_parents}
    data_adj = engine_adj - expert_adj - fail_adj
    return {
        "data_alone": len(data_adj & truth_adj),
        "failure_step": len(fail_adj & truth_adj),
        "expert": len((expert_adj & engine_adj) & truth_adj),
        "total": len(engine_adj & truth_adj),
        "truth_total": len(truth_adj),
    }


def evaluate_factory_proof(factory, scenario_len=6000):
    """Evaluate all 6 proof actions on the given factory and scenario length."""
    df = factory["test"].iloc[:scenario_len]
    twin = factory["twin"]
    naive = factory["naive_clf"]
    sim_fn = factory["sim_fn"]
    test_seed = factory["test_seed"]

    truth_cache = factory["truth_cache"].setdefault(scenario_len, {})
    rows = []
    wrong_flags = []
    twin_ok_flags = []
    decoy_ignored = 0
    decoy_keys = {"exhaust_temp x0.9", "noise_db x0.9"}

    for key, label, do in PROOF_ACTIONS:
        ml_pp = naive_whatif(naive, df, do) * 100.0
        twin_pp = twin.whatif(df, do)["change"] * 100.0
        if key not in truth_cache:
            truth_cache[key] = compute_truth_for_action(sim_fn, test_seed, scenario_len, do) * 100.0
        truth_pp = truth_cache[key]

        ml_wrong = (
            (ml_pp * truth_pp < 0)
            or (abs(truth_pp) < 0.5 and abs(ml_pp) > 1.0)
            or (abs(ml_pp - truth_pp) > 5.0)
        )
        twin_ok = abs(twin_pp - truth_pp) <= 2.0
        wrong_flags.append(ml_wrong)
        twin_ok_flags.append(twin_ok)
        if key in decoy_keys and abs(twin_pp) <= 0.5:
            decoy_ignored += 1

        rows.append({
            "key": key,
            "Action": label,
            "Normal ML says": ml_pp,
            "CausalTwin says": twin_pp,
            "What really happens": truth_pp,
        })

    lb = compute_link_breakdown(twin)
    worst_err_pp = float(max(abs(r["CausalTwin says"] - r["What really happens"]) for r in rows))
    three_keys = {"pump_speed x1.07", "load x0.93", "wear set 0.1"}
    three_err_pp = float(max(abs(r["CausalTwin says"] - r["What really happens"]) for r in rows if r["key"] in three_keys))

    return {
        "rows": rows,
        "wrong_flags": wrong_flags,
        "twin_ok_flags": twin_ok_flags,
        "wrong_count": sum(wrong_flags),
        "worst_err_pp": worst_err_pp,
        "three_action_err_pp": three_err_pp,
        "decoy_ignored": decoy_ignored,
        "links_found": lb["total"],
        "link_breakdown": lb,
        "total_true_links": lb["truth_total"],
    }


@st.cache_resource
def build_default_factory():
    """Build and cache the default seed 1 / seed 2 factory so first load is fast."""
    t0 = time.perf_counter()
    train = simulate(T=6000, seed=1)
    test = simulate(T=6000, seed=2)
    t_sim = time.perf_counter() - t0

    t1 = time.perf_counter()
    twin = CausalTwin().fit(train)
    t_fit = time.perf_counter() - t1

    t2 = time.perf_counter()
    naive_clf = GradientBoostingClassifier(random_state=0).fit(train[VARS], train["fail"])
    t_ml = time.perf_counter() - t2

    t3 = time.perf_counter()
    _ = twin.whatif(test, {"pump_speed": ("scale", 1.07)})
    t_wi = time.perf_counter() - t3

    t4 = time.perf_counter()
    _ = twin.recommend(test, target_drop=0.30)
    t_rec = time.perf_counter() - t4

    conf_data, _ = load_json_safe("confidence.json")
    return {
        "name": "Default factory (seed 1 / 2)",
        "is_default": True,
        "seed": 1,
        "test_seed": 2,
        "jitter": 0.0,
        "sim_fn": simulate,
        "train": train,
        "test": test,
        "twin": twin,
        "naive_clf": naive_clf,
        "truth_cache": {},
        "ranges": conf_data,
        "timings": {
            "simulate_s": round(t_sim, 2),
            "discover_and_fit_s": round(t_fit, 2),
            "normal_ml_fit_s": round(t_ml, 2),
            "one_whatif_s": round(t_wi, 4),
            "one_recommend_s": round(t_rec, 2),
        },
    }


def build_random_factory(factory_seed, jitter=DEFAULT_JITTER):
    """Create a brand-new factory with jittered strengths and return factory + step log."""
    log = []
    sim_fn = make_factory(factory_seed, jitter=jitter)
    train_seed = factory_seed * 10 + 1
    test_seed = factory_seed * 10 + 2

    t0 = time.perf_counter()
    train = sim_fn(T=6000, seed=train_seed)
    test = sim_fn(T=6000, seed=test_seed)
    t_sim = time.perf_counter() - t0
    log.append(f"1. Generated 6,000 train + 6,000 test steps (seed={factory_seed}, jitter={jitter}) in {t_sim:.2f}s")

    t1 = time.perf_counter()
    twin = CausalTwin().fit(train)
    t_fit = time.perf_counter() - t1
    log.append(f"2. Discovered causal map and learned equations in {t_fit:.2f}s")

    t2 = time.perf_counter()
    naive_clf = GradientBoostingClassifier(random_state=0).fit(train[VARS], train["fail"])
    t_ml = time.perf_counter() - t2
    log.append(f"3. Fitted normal ML baseline for comparison in {t_ml:.2f}s")

    t3 = time.perf_counter()
    _ = twin.whatif(test, {"pump_speed": ("scale", 1.07)})
    t_wi = time.perf_counter() - t3

    t4 = time.perf_counter()
    _ = twin.recommend(test, target_drop=0.30)
    t_rec = time.perf_counter() - t4
    log.append(f"4. Verified counterfactual speed: one what-if in {t_wi*1000:.1f} ms, recommend in {t_rec:.2f}s")

    factory = {
        "name": f"Random factory (seed {factory_seed})",
        "is_default": False,
        "seed": int(factory_seed),
        "test_seed": int(test_seed),
        "jitter": float(jitter),
        "sim_fn": sim_fn,
        "train": train,
        "test": test,
        "twin": twin,
        "naive_clf": naive_clf,
        "truth_cache": {},
        "ranges": None,
        "timings": {
            "simulate_s": round(t_sim, 2),
            "discover_and_fit_s": round(t_fit, 2),
            "normal_ml_fit_s": round(t_ml, 2),
            "one_whatif_s": round(t_wi, 4),
            "one_recommend_s": round(t_rec, 2),
        },
    }
    return factory, log


@st.cache_resource
def fit_twin_for_rows(n_rows):
    """Fit CausalTwin on the first n_rows of default training data for dynamic graph view."""
    train = simulate(T=6000, seed=1)
    return CausalTwin().fit(train.iloc[:n_rows].reset_index(drop=True))


def what_am_i_looking_at(what_txt, read_txt, so_what_txt):
    """Render a consistent 3-line plain-English guide expander at the top of a tab."""
    with st.expander("What am I looking at?"):
        st.markdown(
            f"- **What it shows:** {what_txt}\n"
            f"- **How to read it:** {read_txt}\n"
            f"- **So what:** {so_what_txt}"
        )


def risk_color(risk_val):
    if risk_val < 0.10:
        return COLORS["good"]
    if risk_val < 0.30:
        return COLORS["warn"]
    return COLORS["danger"]


def build_risk_gauge(risk_val, title="Current Failure Risk", height=210):
    """Build a Plotly indicator gauge colored green (<10%), orange (<30%), red (>=30%)."""
    col = risk_color(risk_val)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(risk_val * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34, "color": col}},
            title={"text": title, "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": col},
                "bgcolor": "#1E293B",
                "steps": [
                    {"range": [0, 10], "color": "rgba(34, 197, 94, 0.18)"},
                    {"range": [10, 30], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [30, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=15, r=15, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def get_paths(graph, lever):
    if graph is None or lever not in graph or "FAILURE" not in graph:
        return []
    return list(nx.all_simple_paths(graph, source=lever, target="FAILURE"))


def build_causal_graph_figure(twin, conf_data, show_true_overlay=False, highlight_knob=None):
    """Build a dark-theme layered Plotly causal graph with plain-English hovers."""
    layers = [
        ["ambient", "load", "pump_speed", "wear", "humidity", "voltage"],
        ["coolant_flow", "motor_temp", "vibration", "oil_pressure"],
        ["power", "exhaust_temp", "noise_db"],
        ["FAILURE"],
    ]
    pos = {}
    base_x = [0.0, 2.5, 5.0, 7.2]
    for x_idx, col_nodes in enumerate(layers):
        n = len(col_nodes)
        for i, node in enumerate(col_nodes):
            y = ((n - 1) / 2.0 - i) * 1.65
            x_stagger = (0.32 if i % 2 == 1 else -0.18) if x_idx in (0, 1, 2) and n > 1 else 0.0
            pos[node] = (base_x[x_idx] + x_stagger, y)

    highlighted_paths = []
    highlighted_edges = set()
    highlighted_nodes = set()
    focus_active = bool(highlight_knob and highlight_knob != "(none)")
    if focus_active:
        highlighted_paths = get_paths(twin.full_graph, highlight_knob)
        for p in highlighted_paths:
            highlighted_nodes.update(p)
            for a, b in zip(p[:-1], p[1:]):
                highlighted_edges.add((a, b))

    conf_dict = conf_data or {}
    edge_lookup = {}
    for e in conf_dict.get("edges", []):
        u, v = e.get("source"), e.get("target")
        if u and v:
            edge_lookup[(u, v)] = e
            edge_lookup[(v, u)] = e
    fail_stab = conf_dict.get("failure_parents", {})

    fig = go.Figure()
    hover_x, hover_y, hover_text = [], [], []
    annotations = []

    G = twin.full_graph
    if G is not None:
        for u, v, data in G.edges(data=True):
            if u not in pos or v not in pos:
                continue
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            delay = data.get("lag", 0)

            if v == "FAILURE":
                adj_stab = float(fail_stab.get(u, 1.0)) if fail_stab else 1.0
                dir_stab = adj_stab
                edge_src = "data"
            else:
                info = edge_lookup.get((u, v), {})
                adj_stab = float(info.get("adjacency_stability", 1.0))
                dir_stab = float(info.get("direction_stability", 1.0))
                edge_src = info.get("edge_source", "data")

            width = 1.5 + 3.0 * adj_stab
            if edge_src == "expert":
                color = COLORS["knob"]
                dash = "dash"
                style_note = "Expert rule"
            elif conf_dict and dir_stab < 0.7:
                color = COLORS["warn"]
                dash = "dot"
                style_note = "Direction uncertain"
            else:
                color = COLORS["edge"]
                dash = "solid"
                style_note = "Found in data"

            edge_opacity = 1.0
            if focus_active:
                if (u, v) in highlighted_edges:
                    color = COLORS["knob"]
                    width = 5.5
                    dash = "solid"
                else:
                    color = "#475569"
                    width = 1.5
                    edge_opacity = 0.2

            fig.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    opacity=edge_opacity,
                    line=dict(width=width, color=color, dash=dash),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

            dx, dy = x1 - x0, y1 - y0
            dist = max(np.hypot(dx, dy), 1e-6)
            shrink = 0.28 / dist
            if not focus_active or (u, v) in highlighted_edges:
                annotations.append(
                    dict(
                        x=x1 - dx * shrink,
                        y=y1 - dy * shrink,
                        ax=x0 + dx * 0.12,
                        ay=y0 + dy * 0.12,
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=3,
                        arrowsize=1.2,
                        arrowwidth=2.0,
                        arrowcolor=color,
                    )
                )

            hover_x.append((x0 + x1) / 2.0)
            hover_y.append((y0 + y1) / 2.0)
            stab_str = f" | Stability: {adj_stab * 100:.0f}%" if conf_dict else ""
            hover_text.append(
                f"<b>{u} → {v}</b><br>Type: {style_note}<br>Delay: {delay} step(s){stab_str}"
            )

    missing_true = []
    if show_true_overlay and G is not None:
        engine_pairs = {frozenset((u, v)) for u, v in G.edges()}
        for src, dst, delay in TRUE_EDGES:
            if src == dst:
                continue
            if frozenset((src, dst)) not in engine_pairs and src in pos and dst in pos:
                missing_true.append((src, dst, delay))
                x0, y0 = pos[src]
                x1, y1 = pos[dst]
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line=dict(width=3, color=COLORS["danger"], dash="dash"),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                hover_x.append((x0 + x1) / 2.0)
                hover_y.append((y0 + y1) / 2.0)
                hover_text.append(f"<b>Missed true link: {src} → {dst}</b> (delay {delay})")

    if hover_x:
        fig.add_trace(
            go.Scatter(
                x=hover_x,
                y=hover_y,
                mode="markers",
                marker=dict(size=14, color="rgba(0,0,0,0)"),
                text=hover_text,
                hoverinfo="text",
                showlegend=False,
            )
        )

    def _node_role_desc(node):
        if node == "FAILURE":
            return "Machine failure risk"
        if node in CONTROLLABLE_KNOBS:
            return "Knob you can control"
        if node in UNUSED_SENSORS:
            return "Unused sensor"
        if node in SYMPTOM_SENSORS:
            return "Sensor (symptom)"
        if node == "ambient":
            return "External environment"
        return "System sensor (cause)"

    def _text_pos(node):
        if node in layers[0]:
            return "middle left"
        if node == "FAILURE":
            return "middle right"
        return "top center"

    node_groups = [
        ("Knob you can control", [n for n in pos if n in CONTROLLABLE_KNOBS], COLORS["knob"], 32),
        ("Symptom / system sensor", [n for n in pos if n not in CONTROLLABLE_KNOBS and n not in UNUSED_SENSORS and n != "FAILURE"], COLORS["symptom"], 22),
        ("Unused sensor", [n for n in pos if n in UNUSED_SENSORS], COLORS["unused"], 18),
        ("Failure", ["FAILURE"], COLORS["danger"], 38),
    ]
    for group_name, nodes, n_color, n_size in node_groups:
        opacities = [1.0 if (not focus_active or n in highlighted_nodes) else 0.25 for n in nodes]
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                name=group_name,
                text=nodes,
                textposition=[_text_pos(n) for n in nodes],
                textfont=dict(size=12, color="#F8FAFC"),
                marker=dict(size=n_size, color=n_color, opacity=opacities, line=dict(width=2, color="#0F172A")),
                hovertext=[f"<b>{n}</b><br>{_node_role_desc(n)}" for n in nodes],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.4, 8.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-5.0, 5.0]),
        height=540,
        margin=dict(l=20, r=20, t=20, b=20),
        plot_bgcolor="#1E293B",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(color="#F8FAFC")),
    )
    return fig, missing_true, highlighted_paths


def render_self_check(factory, eval_res, retry_key):
    """Run 3 plain-English safety checks on a new factory with green/amber marks."""
    try:
        twin = factory["twin"]
        causes = list(twin.fail_parents)
        c1_ok = len(causes) >= 2
        c2_ok = not bool({"exhaust_temp", "noise_db"} & set(causes))
        err3 = eval_res["three_action_err_pp"]
        c3_ok = err3 <= 3.0

        reasons = []
        if not c1_ok:
            reasons.append(f"only {len(causes)} failure cause(s) found (expected at least 2)")
        if not c2_ok:
            bad_d = sorted({"exhaust_temp", "noise_db"} & set(causes))
            reasons.append(f"symptom sensor(s) {', '.join(bad_d)} chosen as cause")
        if not c3_ok:
            reasons.append(f"effect error {err3:.2f} points exceeds 3 points")

        st.markdown("**New factory self-check**")
        s1, s2, s3 = st.columns(3)
        with s1:
            if c1_ok:
                st.success(f"Failure causes found: {len(causes)} ({', '.join(causes)})")
            else:
                st.warning(f"Failure causes found: {len(causes)} (expected >= 2)")
        with s2:
            if c2_ok:
                st.success("Decoy sensors NOT chosen as causes")
            else:
                st.warning("Decoy sensor chosen as failure cause")
        with s3:
            if c3_ok:
                st.success(f"Error within 3 pts ({err3:.2f} pp)")
            else:
                st.warning(f"Error above 3 pts ({err3:.2f} pp)")

        if reasons:
            st.warning(f"This is a hard factory: {'; '.join(reasons)}.")
            if st.button("Try another factory", key=retry_key):
                new_seed = int(np.random.default_rng().integers(300, 999))
                if new_seed == factory["seed"]:
                    new_seed += 1
                with st.spinner(f"Trying another factory (seed {new_seed})..."):
                    nf, rlog = build_random_factory(new_seed, jitter=DEFAULT_JITTER)
                    nev = evaluate_factory_proof(nf, scenario_len=6000)
                    st.session_state["active_factory"] = nf
                    st.session_state["proof_30s"] = {"seed": new_seed, "log": rlog, "eval": nev}
                    st.session_state["lab_log"] = rlog
                st.rerun()
    except Exception as exc:
        st.warning(f"Could not complete self-check cleanly: {exc}")


def main():
    st.title("CausalTwin: AI that finds WHY a system is failing")
    st.markdown(
        """
        <div style="padding:12px 16px;border-radius:10px;background:#1E293B;border-left:4px solid #3B82F6;margin-bottom:8px;">
            <div style="font-size:16px;font-weight:600;color:#F8FAFC;">Most AI predicts WHAT will fail, not WHY.</div>
            <div style="font-size:14px;color:#CBD5E1;margin-top:2px;">CausalTwin finds the real causes, tests fixes in a digital twin, and recommends the smallest intervention.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("First load takes about 20 seconds while CausalTwin learns the factory map.")

    if "active_factory" not in st.session_state:
        with st.spinner("First load takes about 20 seconds — loading factory simulator and fitting CausalTwin..."):
            st.session_state["active_factory"] = build_default_factory()

    factory = st.session_state["active_factory"]
    twin = factory["twin"]
    naive_clf = factory["naive_clf"]
    conf_data = factory.get("ranges") or {}

    # Sidebar: active factory badge, scenario selector, risk gauge, demo guide, glossary
    st.sidebar.header("Machine Condition")
    st.sidebar.caption(f"Active factory: **{factory['name']}**")
    if not factory["is_default"]:
        if st.sidebar.button("Reset to default factory"):
            st.session_state["active_factory"] = build_default_factory()
            st.session_state.pop("proof_30s", None)
            st.rerun()

    scenarios = {
        "Early life": 1500,
        "Mid life": 3500,
        "Worn machine (danger)": 6000,
    }
    scenario_name = st.sidebar.radio("Choose operating stage:", list(scenarios.keys()), index=2)
    scenario_len = scenarios[scenario_name]
    scenario_df = factory["test"].iloc[:scenario_len]

    current_risk = twin.risk(scenario_df)
    st.sidebar.plotly_chart(build_risk_gauge(current_risk), width="stretch")
    st.sidebar.caption(f"Last 1,000 steps of '{scenario_name}'")

    with st.sidebar.expander("Demo guide (3 min)"):
        st.markdown(
            "1. **Start here:** Run the 30-second random-factory proof.\n"
            "2. **The proof:** Compare normal ML vs. CausalTwin vs. reality.\n"
            "3. **Causal graph:** Trace how knobs cause failure.\n"
            "4. **What-if + Challenge:** Test knobs vs. symptom decoys.\n"
            "5. **Recommendation + Impact:** See smallest fix & avoided cost."
        )

    with st.sidebar.expander("Glossary (plain English)"):
        st.markdown(
            "- **Percentage points:** Direct difference between two percentages (e.g., 50% to 35% is -15 percentage points).\n"
            "- **Causal path:** The chain of cause-and-effect steps from a control knob to failure.\n"
            "- **Knob:** A setting operators or maintenance can actually change (`pump_speed`, `load`, `wear`).\n"
            "- **Symptom:** A sensor that reacts to a problem (`exhaust_temp`, `noise_db`) without causing it.\n"
            "- **Stability:** How consistently the same link or effect appears across different data samples."
        )

    tab_names = [
        "Start here",
        "The proof",
        "Causal graph",
        "What-if + Challenge",
        "Recommendation + Impact",
        "Watch it work",
        "Lab (proof it is real)",
        "About",
    ]
    tabs = st.tabs(tab_names)

    # Compute proof summary for active factory & current scenario
    proof_eval = evaluate_factory_proof(factory, scenario_len=scenario_len)

    # ------------------------------------------------------------------
    # TAB 0: START HERE
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Why teams cannot rely on normal ML for fixes")
        st.write(
            "When risk rises, normal ML tells you which dials correlate with trouble — often blaming symptoms. "
            "CausalTwin discovers what actually causes failure and tests interventions before you touch the machine."
        )

        lb = proof_eval["link_breakdown"]
        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.markdown("**1. It finds real causes**")
                st.metric("True links found", f"{lb['total']} of {lb['truth_total']}")
                st.caption(
                    f"From data alone: {lb['data_alone']} | from failure-cause step: {lb['failure_step']} | "
                    f"from expert knowledge: {lb['expert']}."
                )
        with c2:
            with st.container(border=True):
                st.markdown("**2. Its fixes work**")
                st.metric("Worst error vs reality", f"{proof_eval['worst_err_pp']:.1f} percentage points")
                st.caption(f"Across 6 test actions on '{scenario_name}'.")
        with c3:
            with st.container(border=True):
                st.markdown("**3. It is not hardcoded**")
                st.metric("Active factory", "Default" if factory["is_default"] else f"Seed {factory['seed']}")
                st.caption("Press the button below to generate a brand-new factory live.")

        st.markdown("---")
        if st.button("Run the 30-second proof", type="primary"):
            new_seed = int(np.random.default_rng().integers(300, 999))
            if new_seed == factory["seed"]:
                new_seed += 1
            with st.spinner(f"Building a brand-new factory (seed {new_seed}), discovering causes, and checking against reality..."):
                new_factory, run_log = build_random_factory(new_seed, jitter=DEFAULT_JITTER)
                new_eval = evaluate_factory_proof(new_factory, scenario_len=6000)
                st.session_state["active_factory"] = new_factory
                st.session_state["proof_30s"] = {
                    "seed": new_seed,
                    "log": run_log,
                    "eval": new_eval,
                }
            st.rerun()

        if "proof_30s" in st.session_state:
            p30 = st.session_state["proof_30s"]
            ev30 = p30["eval"]
            lb30 = ev30["link_breakdown"]
            st.success(f"Live proof completed on brand-new factory (seed {p30['seed']}) — all tabs now use this factory.")
            for line in p30["log"]:
                st.text(line)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Links found", f"{lb30['total']} of {lb30['truth_total']}")
            r1.caption(f"Data: {lb30['data_alone']}, failure-cause: {lb30['failure_step']}, expert: {lb30['expert']}")
            r2.metric("Worst error", f"{ev30['worst_err_pp']:.1f} points")
            r3.metric("Decoys ignored", f"{ev30['decoy_ignored']} of 2")
            r4.metric("Normal ML wrong advice", f"{ev30['wrong_count']} of 6")
            if not factory["is_default"]:
                render_self_check(factory, proof_eval, retry_key="retry_start_here")

    # ------------------------------------------------------------------
    # TAB 1: THE PROOF
    # ------------------------------------------------------------------
    with tabs[1]:
        what_am_i_looking_at(
            "Side-by-side comparison of Normal ML vs. CausalTwin vs. true simulator outcomes for 6 interventions.",
            "Green CausalTwin cells are within 2 points of reality; red Normal ML cells got the sign wrong, failed on a symptom decoy, or missed by >5 points.",
            "Normal ML predicts failure well from correlations, but gives dangerous advice when asked how to fix it; CausalTwin matches reality.",
        )

        proof_df = pd.DataFrame([
            {
                "Action": r["Action"],
                "Normal ML says": r["Normal ML says"],
                "CausalTwin says": r["CausalTwin says"],
                "What really happens": r["What really happens"],
            }
            for r in proof_eval["rows"]
        ])

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Normal ML gave wrong advice on", f"{proof_eval['wrong_count']} of 6 actions")
        sc2.metric("CausalTwin worst error", f"{proof_eval['worst_err_pp']:.1f} points")
        sc3.metric("Decoy sensors correctly ignored", f"{proof_eval['decoy_ignored']} of 2")

        wrong_flags = proof_eval["wrong_flags"]
        twin_ok_flags = proof_eval["twin_ok_flags"]

        def _highlight(col):
            if col.name == "Normal ML says":
                return [
                    "background-color: rgba(239, 68, 68, 0.25); color: #FCA5A5; font-weight: 600;"
                    if w else ""
                    for w in wrong_flags
                ]
            if col.name == "CausalTwin says":
                return [
                    "background-color: rgba(34, 197, 94, 0.25); color: #86EFAC; font-weight: 600;"
                    if ok else ""
                    for ok in twin_ok_flags
                ]
            return ["" for _ in col]

        styled = (
            proof_df.style
            .apply(_highlight, axis=0)
            .format({
                "Normal ML says": "{:+.1f} pp",
                "CausalTwin says": "{:+.1f} pp",
                "What really happens": "{:+.1f} pp",
            })
        )
        st.dataframe(styled, width="stretch", hide_index=True)
        st.caption(
            "Red = Normal ML is wrong (opposite sign to truth, >1 point on a zero-effect symptom, or >5 points off truth). "
            "Green = CausalTwin is within 2 points of truth."
        )

        def _bar_labels(series):
            return ["0.0" if abs(v) < 0.05 else f"{v:+.1f}" for v in series]

        fig_proof = go.Figure()
        fig_proof.add_trace(go.Bar(
            name="Normal ML says",
            y=proof_df["Action"],
            x=proof_df["Normal ML says"],
            orientation="h",
            marker_color=COLORS["warn"],
            text=_bar_labels(proof_df["Normal ML says"]),
            textposition="outside",
        ))
        fig_proof.add_trace(go.Bar(
            name="CausalTwin says",
            y=proof_df["Action"],
            x=proof_df["CausalTwin says"],
            orientation="h",
            marker_color=COLORS["knob"],
            text=_bar_labels(proof_df["CausalTwin says"]),
            textposition="outside",
        ))
        fig_proof.add_trace(go.Bar(
            name="What really happens",
            y=proof_df["Action"],
            x=proof_df["What really happens"],
            orientation="h",
            marker_color=COLORS["good"],
            text=_bar_labels(proof_df["What really happens"]),
            textposition="outside",
        ))
        x_min = float(proof_df[["Normal ML says", "CausalTwin says", "What really happens"]].min().min())
        x_max = float(proof_df[["Normal ML says", "CausalTwin says", "What really happens"]].max().max())
        pad = max(8.0, (x_max - x_min) * 0.18)
        fig_proof.update_layout(
            barmode="group",
            xaxis_title="Change in failure risk (percentage points)",
            xaxis=dict(range=[min(-5.0, x_min - pad), max(5.0, x_max + pad)]),
            yaxis=dict(autorange="reversed"),
            height=450,
            margin=dict(l=20, r=40, t=30, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#1E293B",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_proof, width="stretch")
        st.info(
            f"Takeaway: CausalTwin tracks reality within {proof_eval['worst_err_pp']:.1f} points across all 6 actions, "
            f"while normal ML gives bad advice on {proof_eval['wrong_count']} of 6."
        )

    # ------------------------------------------------------------------
    # TAB 2: CAUSAL GRAPH
    # ------------------------------------------------------------------
    with tabs[2]:
        what_am_i_looking_at(
            "The cause-and-effect map linking control knobs, machine sensors, and failure.",
            "Read left to right: blue = knobs you control, grey = symptom/system sensors, red = failure. Hover any arrow for delay & stability.",
            "Only controls with a path to failure actually lower risk; dead-end symptom sensors cannot fix the machine.",
        )

        col_ctrl, col_knob, col_info = st.columns([1, 1, 1.6])
        with col_ctrl:
            show_true = st.toggle("Compare with the true hidden graph", value=False)
        with col_knob:
            highlight_knob = st.selectbox("Show how this knob reaches failure", ["(none)", "pump_speed", "load", "wear"], index=0)

        fig_graph, missing_true, highlighted_paths = build_causal_graph_figure(
            twin, conf_data, show_true_overlay=show_true, highlight_knob=highlight_knob
        )

        lb_g = proof_eval["link_breakdown"]
        if show_true:
            with col_info:
                st.success(
                    f"Total: {lb_g['total']} of {lb_g['truth_total']} true links "
                    f"(from data alone: {lb_g['data_alone']}, from failure-cause step: {lb_g['failure_step']}, "
                    f"from expert knowledge: {lb_g['expert']})."
                )

        st.plotly_chart(fig_graph, width="stretch")
        if highlight_knob != "(none)":
            if highlighted_paths:
                st.info(f"**{highlight_knob}** reaches failure through: " + "; ".join(" → ".join(p) for p in highlighted_paths))
            else:
                st.warning(f"No causal path found from {highlight_knob} to FAILURE.")

        st.markdown(
            "**Edge styles:** Solid = found in data &nbsp;|&nbsp; Dashed blue = expert rule &nbsp;|&nbsp; "
            "Dotted orange = direction uncertain &nbsp;|&nbsp; Thickness = stability"
            + (" &nbsp;|&nbsp; Dashed red = missed true link" if show_true and missing_true else "")
        )
        st.caption("Takeaway: Failure is driven directly by motor_temp and vibration; exhaust_temp and noise_db are dead-end symptoms.")

        if conf_data:
            st.subheader("Failure-cause stability")
            fail_parents = conf_data.get("failure_parents", {})
            c1, c2 = st.columns(2)
            for col, var in ((c1, "motor_temp"), (c2, "vibration")):
                frac = float(fail_parents.get(var, 0.0))
                with col:
                    st.write(f"**{var}** chosen as direct failure cause: **{frac * 100:.0f}%** of samples")
                    st.progress(min(max(frac, 0.0), 1.0))
        else:
            st.caption("Stability ranges: computed for the default factory only (see Lab tab to compute for this factory).")

        if factory["is_default"]:
            with st.expander("Update the graph with more data (see how the map settles as data grows)"):
                n_rows = st.slider("Training rows (N)", 2000, 6000, 6000, step=2000)
                if st.button("Update the graph with more data"):
                    with st.spinner(f"Discovering causal map from first {n_rows} rows..."):
                        dyn_twin = fit_twin_for_rows(n_rows)
                    full_edges = set(twin.full_graph.edges()) if twin.full_graph else set()
                    dyn_edges = set(dyn_twin.full_graph.edges()) if dyn_twin.full_graph else set()
                    lost = sorted(full_edges - dyn_edges)
                    gained = sorted(dyn_edges - full_edges)
                    st.write(f"Graph at {n_rows} rows has **{len(dyn_edges)}** links (full 6,000-row model has **{len(full_edges)}**).")
                    if not lost and not gained:
                        st.success("Exact same causal map as the full 6,000-row model.")
                    else:
                        if gained:
                            st.write("Extra links:", ", ".join(f"{u} -> {v}" for u, v in gained))
                        if lost:
                            st.write("Missing links vs full data:", ", ".join(f"{u} -> {v}" for u, v in lost))

    # ------------------------------------------------------------------
    # TAB 3: WHAT-IF + CHALLENGE (Challenge added in next step)
    # ------------------------------------------------------------------
    with tabs[3]:
        what_am_i_looking_at(
            "Live counterfactual simulator for testing knob changes vs. symptom sensors.",
            "Move any slider or click a preset button; the line chart compares failure risk before (grey) vs. after (blue).",
            "Changing real knobs drops the blue curve; changing symptom sensors leaves risk flat.",
        )

        cur_wear = float(scenario_df["wear"].iloc[-1000:].mean())
        max_wear = round(cur_wear, 2)
        if st.session_state.get("sim_scenario") != scenario_name or st.session_state.get("sim_factory") != factory["name"]:
            st.session_state["sim_scenario"] = scenario_name
            st.session_state["sim_factory"] = factory["name"]
            st.session_state["sim_pump"] = 0
            st.session_state["sim_load"] = 0
            st.session_state["sim_wear"] = max_wear
            st.session_state["sim_exhaust"] = 0
            st.session_state["sim_noise"] = 0

        def _apply_preset(pump=0, load=0, wear=None, exhaust=0, noise=0):
            st.session_state["sim_pump"] = pump
            st.session_state["sim_load"] = load
            st.session_state["sim_wear"] = max_wear if wear is None else min(max(0.05, wear), max_wear)
            st.session_state["sim_exhaust"] = exhaust
            st.session_state["sim_noise"] = noise

        p1, p2, p3 = st.columns(3)
        p1.button("Raise pump +7%", on_click=_apply_preset, kwargs={"pump": 7}, width="stretch")
        p2.button("Do maintenance (wear 0.1)", on_click=_apply_preset, kwargs={"wear": 0.10}, width="stretch")
        p3.button("Try 'fixing' the noise sensor (decoy)", on_click=_apply_preset, kwargs={"noise": -10}, width="stretch")

        ck, cd = st.columns(2)
        with ck:
            st.markdown("**Controllable knobs**")
            pump_pct = st.slider("pump_speed change (%)", -30, 30, step=1, key="sim_pump")
            load_pct = st.slider("load change (%)", -30, 30, step=1, key="sim_load")
            if cur_wear > 0.055:
                wear_target = st.slider("wear after maintenance", 0.05, max_wear, step=0.05, key="sim_wear")
            else:
                wear_target = cur_wear
        with cd:
            st.markdown("**Sensors (symptoms, not causes)**")
            exhaust_pct = st.slider("exhaust_temp change (%) — symptom", -30, 30, step=1, key="sim_exhaust")
            noise_pct = st.slider("noise_db change (%) — symptom", -30, 30, step=1, key="sim_noise")

        do_sim = {}
        moved_knobs, moved_decoys = [], []
        if pump_pct != 0:
            do_sim["pump_speed"] = ("scale", 1.0 + pump_pct / 100.0)
            moved_knobs.append("pump_speed")
        if load_pct != 0:
            do_sim["load"] = ("scale", 1.0 + load_pct / 100.0)
            moved_knobs.append("load")
        if cur_wear > 0.055 and abs(wear_target - max_wear) > 1e-4:
            do_sim["wear"] = ("set", float(wear_target))
            moved_knobs.append("wear")
        if exhaust_pct != 0:
            do_sim["exhaust_temp"] = ("scale", 1.0 + exhaust_pct / 100.0)
            moved_decoys.append("exhaust_temp")
        if noise_pct != 0:
            do_sim["noise_db"] = ("scale", 1.0 + noise_pct / 100.0)
            moved_decoys.append("noise_db")

        base_mean, base_series = twin.risk(scenario_df, do=None, return_series=True)
        after_mean, after_series = twin.risk(scenario_df, do=do_sim, return_series=True)
        delta_pp = (after_mean - base_mean) * 100.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk before", f"{base_mean * 100:.1f}%")
        m2.metric("Risk after", f"{after_mean * 100:.1f}%", delta=f"{delta_pp:+.1f} pp", delta_color="inverse")
        m3.metric("Active changes", str(len(do_sim)))

        if moved_decoys and not moved_knobs:
            st.warning("No effect: this is a symptom, not a cause.")
        elif moved_knobs:
            msgs = [
                f"**{k}** reaches failure via: " + "; ".join(" → ".join(p) for p in get_paths(twin.full_graph, k))
                for k in moved_knobs if get_paths(twin.full_graph, k)
            ]
            if msgs:
                st.info("  \n".join(msgs))

        fig_line = go.Figure()
        t_steps = np.arange(len(base_series))
        fig_line.add_trace(go.Scatter(x=t_steps, y=base_series * 100.0, mode="lines", name="Before", line=dict(color=COLORS["symptom"], width=2)))
        fig_line.add_trace(go.Scatter(x=t_steps, y=after_series * 100.0, mode="lines", name="After", line=dict(color=COLORS["knob"], width=2)))
        fig_line.update_layout(
            xaxis_title="Time step (last 1,000 steps)",
            yaxis_title="Failure risk (%)",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#1E293B",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_line, width="stretch")
        st.caption("Takeaway: Only changes along a real causal path shift the risk curve.")

        st.markdown("---")
        st.subheader("Judge's challenge")
        st.write(
            "Pick any knob or symptom sensor and a change size, see what CausalTwin and Normal ML predict, "
            "then press **Run reality** to test it in the live simulator."
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            ch_var = st.selectbox(
                "Pick a setting or sensor",
                ["pump_speed", "load", "wear", "exhaust_temp", "noise_db"],
                key="ch_var",
            )
        with ch2:
            if ch_var == "wear":
                ch_val = st.slider(
                    "Target wear value",
                    0.05,
                    max(0.10, max_wear),
                    min(0.10, max(0.10, max_wear)),
                    step=0.05,
                    key="ch_wear_val",
                )
                ch_do = {"wear": ("set", float(ch_val))}
                ch_desc = f"wear set to {ch_val:.2f}"
            else:
                ch_pct = st.slider("Percent change (%)", -30, 30, 10, step=1, key="ch_pct")
                ch_do = {ch_var: ("scale", 1.0 + ch_pct / 100.0)}
                ch_desc = f"{ch_var} {ch_pct:+d}%"

        pred_twin_pp = twin.whatif(scenario_df, ch_do)["change"] * 100.0
        pred_ml_pp = naive_whatif(naive_clf, scenario_df, ch_do) * 100.0

        pc1, pc2 = st.columns(2)
        pc1.metric("CausalTwin predicts", f"{pred_twin_pp:+.1f} pp")
        pc2.metric("Normal ML predicts", f"{pred_ml_pp:+.1f} pp")

        if "challenge_history" not in st.session_state:
            st.session_state["challenge_history"] = []

        if st.button("Run reality", type="primary"):
            with st.spinner("Running this action in the real simulator..."):
                true_pp = compute_truth_for_action(
                    factory["sim_fn"], factory["test_seed"], scenario_len, ch_do
                ) * 100.0
            twin_err = abs(pred_twin_pp - true_pp)
            ml_err = abs(pred_ml_pp - true_pp)
            st.session_state["challenge_last"] = {
                "action": ch_desc,
                "twin_pp": pred_twin_pp,
                "ml_pp": pred_ml_pp,
                "true_pp": true_pp,
                "twin_err": twin_err,
                "ml_err": ml_err,
            }
            st.session_state["challenge_history"].append(st.session_state["challenge_last"])

        if "challenge_last" in st.session_state:
            clast = st.session_state["challenge_last"]
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Reality (simulator)", f"{clast['true_pp']:+.1f} pp")
            rc2.metric("CausalTwin error", f"{clast['twin_err']:.1f} pp")
            rc3.metric("Normal ML error", f"{clast['ml_err']:.1f} pp")

        hist = st.session_state["challenge_history"]
        if hist:
            avg_twin = float(np.mean([h["twin_err"] for h in hist]))
            avg_ml = float(np.mean([h["ml_err"] for h in hist]))
            st.success(
                f"Challenge scoreboard ({len(hist)} run(s)): "
                f"CausalTwin avg error = {avg_twin:.2f} pp | Normal ML avg error = {avg_ml:.2f} pp"
            )
            st.caption("Takeaway: Across live judge challenges, CausalTwin stays close to reality while Normal ML drifts.")

    # ------------------------------------------------------------------
    # TAB 4: RECOMMENDATION + IMPACT (Impact calculator added in next step)
    # ------------------------------------------------------------------
    with tabs[4]:
        what_am_i_looking_at(
            "Ranked fixes showing the smallest knob change that meets your risk-reduction goal.",
            "Cards are sorted smallest knob change first; path confidence reflects how reliably each link appears.",
            "Operators get concrete, actionable options while symptom sensors are ruled out.",
        )

        target_pct = st.slider("How much risk reduction do you need?", 10, 70, 30, step=5, format="%d%%")
        rec_key = (factory["name"], scenario_name, target_pct)
        if st.button("Find the smallest fix", type="primary") or st.session_state.get("rec_key") != rec_key:
            with st.spinner("Searching for the smallest fixes..."):
                st.session_state["rec_results"] = twin.recommend(scenario_df, target_drop=target_pct / 100.0)
                st.session_state["rec_key"] = rec_key

        recs = st.session_state["rec_results"]
        real_recs = [r for r in recs if not r.get("negligible")]
        decoy_recs = [r for r in recs if r.get("negligible")]

        edge_stab_map = {}
        for e in conf_data.get("edges", []):
            u, v = e.get("source"), e.get("target")
            if u and v:
                edge_stab_map[(u, v)] = float(e.get("adjacency_stability", 1.0))
                edge_stab_map[(v, u)] = float(e.get("adjacency_stability", 1.0))
        fail_stab_map = conf_data.get("failure_parents", {})

        report_lines = [
            "CausalTwin Recommendation Report",
            f"Factory: {factory['name']}",
            f"Machine stage: {scenario_name}",
            f"Current failure risk: {current_risk * 100.0:.1f}%",
            f"Requested risk reduction: {target_pct}%",
            "",
            "Ranked recommendations (smallest knob change first):",
        ]

        for idx, item in enumerate(real_recs, start=1):
            lever = item["lever"]
            paths = get_paths(twin.full_graph, lever)
            path_text = "; ".join(" → ".join(p) for p in paths) if paths else "No path found"
            ascii_path = "; ".join(" -> ".join(p) for p in paths) if paths else "No path found"
            if conf_data and paths:
                mins = []
                for p in paths:
                    hops = [
                        float(fail_stab_map.get(a, 1.0)) if b == "FAILURE" else float(edge_stab_map.get((a, b), 1.0))
                        for a, b in zip(p[:-1], p[1:])
                    ]
                    if hops:
                        mins.append(min(hops))
                p_conf = max(mins) if mins else 0.0
            else:
                p_conf = 1.0 if paths else 0.0

            b_pct, n_pct, drop_pct = item["baseline_risk"] * 100.0, item["new_risk"] * 100.0, item["percent_drop"] * 100.0
            report_lines.append(
                f"{idx}. {item['change_description']} | Risk: {b_pct:.1f}% -> {n_pct:.1f}% (-{drop_pct:.0f}%) | Path: {ascii_path}"
            )

            with st.container(border=True):
                cl, cr = st.columns([2, 1])
                with cl:
                    st.markdown(f"### {item['change_description']}")
                    st.write(f"Risk: **{b_pct:.1f}% → {n_pct:.1f}%** (**-{drop_pct:.0f}%** relative drop)")
                    st.write(f"Why it works: `{lever}` affects failure via {path_text}.")
                with cr:
                    if conf_data:
                        st.write(f"**Path confidence:** {p_conf * 100:.0f}%")
                        st.progress(min(max(p_conf, 0.0), 1.0))
                        if scenario_len == 6000:
                            for act_name, act_info in conf_data.get("actions", {}).items():
                                do_d = act_info.get("do", {})
                                if lever in do_d:
                                    mode, val = do_d[lever]
                                    matched = (
                                        (mode == "scale" and f"{abs(val - 1.0) * 100:.0f}%" in item["change_description"])
                                        or (mode == "set" and f"{val:.2f}" in item["change_description"])
                                    )
                                    if matched:
                                        st.write(
                                            f"Validated (`{act_name}`): **{act_info['label']}** "
                                            f"(90% range: {act_info['p05']*100:+.1f} to {act_info['p95']*100:+.1f} pp)"
                                        )
                                        break
                    else:
                        st.caption("Stability ranges: computed for the default factory only.")

        decoy_names = ", ".join(d["lever"] for d in decoy_recs) if decoy_recs else "exhaust_temp, noise_db"
        st.info(f"Decoy sensors ({decoy_names}): No effect expected — changing symptoms does not lower risk.")
        report_lines.append(f"\nDecoy sensors ({decoy_names}): No effect expected (symptoms, not causes).")
        report_text = "\n".join(report_lines)

        st.subheader("Copy-ready summary")
        st.text_area("Copy-ready summary", value=report_text, height=180, label_visibility="collapsed")
        st.download_button("Download report", data=report_text, file_name="recommendation_report.txt", mime="text/plain")

        st.markdown("---")
        st.subheader("Impact calculator")
        ic1, ic2 = st.columns(2)
        with ic1:
            cost_per_fail = st.number_input(
                "Cost of one failure ($ — example, edit me)",
                min_value=100,
                max_value=10000000,
                value=10000,
                step=500,
            )
        with ic2:
            decision_points = st.number_input(
                "Decision points per year (example, edit me)",
                min_value=10,
                max_value=100000,
                value=1000,
                step=100,
            )

        chances_per_year = current_risk * decision_points
        st.write(f"Failure chances per year in this stage (computed from current risk): **{chances_per_year:.1f}**")

        if real_recs:
            top_rec = real_recs[0]
            twin_avoided = (top_rec["baseline_risk"] - top_rec["new_risk"]) * decision_points
            twin_savings = twin_avoided * cost_per_fail

            im1, im2 = st.columns(2)
            im1.metric("Expected failures avoided / year (top fix)", f"{twin_avoided:.1f}")
            im2.metric("Cost avoided / year (top fix)", f"${twin_savings:,.0f}")

            # Compare against what Normal ML claims helps most
            ml_candidates = []
            for key, label, do in PROOF_ACTIONS:
                ml_chg = naive_whatif(naive_clf, scenario_df, do)
                ml_candidates.append((ml_chg, key, label, do))
            _, ml_best_key, ml_best_label, ml_best_do = min(ml_candidates, key=lambda x: x[0])

            truth_cache = factory["truth_cache"].setdefault(scenario_len, {})
            if ml_best_key not in truth_cache:
                truth_cache[ml_best_key] = compute_truth_for_action(
                    factory["sim_fn"], factory["test_seed"], scenario_len, ml_best_do
                ) * 100.0
            ml_true_drop_frac = -truth_cache[ml_best_key] / 100.0
            ml_true_avoided = ml_true_drop_frac * decision_points
            ml_true_savings = ml_true_avoided * cost_per_fail
            diff_savings = twin_savings - ml_true_savings

            st.markdown("**If you followed the normal ML advice**")
            st.write(
                f"Normal ML claims **{ml_best_label}** helps most. In reality, its true effect is "
                f"**{ml_true_avoided:+.1f} failures avoided/year** (${ml_true_savings:,.0f}/year), "
                f"leaving **${diff_savings:,.0f}/year** in avoidable losses compared to CausalTwin's top fix."
            )

        st.caption("Takeaway: Choosing a real cause over normal ML's favorite symptom translates directly into avoided failures and cost.")
        st.caption("Percent changes of different knobs do not cost the same: cost weights are a future improvement.")

    # ------------------------------------------------------------------
    # TAB 5: WATCH IT WORK
    # ------------------------------------------------------------------
    with tabs[5]:
        what_am_i_looking_at(
            "Step-by-step replay as machine data arrives from 1,500 to 6,000 rows.",
            "Click Next 500 rows or Auto-play; CausalTwin re-learns on the revealed rows, updates the gauge, and alerts when risk crosses 30%.",
            "Shows live monitoring: early low-risk learning, rising wear, automatic alert, and top recommended fixes.",
        )

        def _run_replay_step(n_rev):
            cache = st.session_state.setdefault("replay_cache", {})
            ckey = (factory["name"], n_rev)
            if ckey in cache:
                return cache[ckey]
            sub_df = factory["test"].iloc[:n_rev].reset_index(drop=True)
            n_fails = int(sub_df["fail"].sum())
            truth_adj = {frozenset((a, b)) for a, b, _ in TRUE_EDGES if a != b}
            if n_fails < 10:
                res = {
                    "n_rows": n_rev,
                    "enough_failures": False,
                    "risk": float(sub_df["fail"].iloc[-min(1000, n_rev):].mean()),
                    "links_found": 0,
                    "alert_recs": None,
                    "event": f"Row {n_rev}: only {n_fails} failure(s) — not enough failures yet to learn causes.",
                }
                cache[ckey] = res
                return res
            try:
                step_twin = CausalTwin().fit(sub_df)
                if not step_twin.fail_parents:
                    raise ValueError("No failure parents selected yet")
                r_val = float(step_twin.risk(sub_df))
                e_adj = {frozenset((u, v)) for u, v in step_twin.full_graph.edges()}
                hits = len(e_adj & truth_adj)
                alert_recs = step_twin.recommend(sub_df, target_drop=0.30)[:2] if r_val > 0.30 else None
                event_msg = (
                    f"Row {n_rev}: ALERT! Risk {r_val*100:.1f}% (>30%), {hits}/{len(truth_adj)} true links."
                    if r_val > 0.30
                    else f"Row {n_rev}: Risk {r_val*100:.1f}%, learned {hits}/{len(truth_adj)} true links."
                )
                res = {
                    "n_rows": n_rev,
                    "enough_failures": True,
                    "twin": step_twin,
                    "risk": r_val,
                    "links_found": hits,
                    "alert_recs": alert_recs,
                    "event": event_msg,
                }
            except Exception:
                res = {
                    "n_rows": n_rev,
                    "enough_failures": False,
                    "risk": float(sub_df["fail"].iloc[-min(1000, n_rev):].mean()),
                    "links_found": 0,
                    "alert_recs": None,
                    "event": f"Row {n_rev}: not enough failures yet to learn causes.",
                }
            cache[ckey] = res
            return res

        if st.session_state.get("replay_factory") != factory["name"]:
            st.session_state["replay_factory"] = factory["name"]
            st.session_state["replay_rows"] = 1500
            st.session_state["replay_history"] = []
            st.session_state["replay_alert_shown"] = False

        fast_mode = st.checkbox("Fast mode (1,000-row steps)", value=False)
        step_size = 1000 if fast_mode else 500

        rc1, rc2, rc3 = st.columns(3)
        next_clicked = rc1.button(f"Next {step_size} rows", disabled=st.session_state["replay_rows"] >= 6000, width="stretch")
        auto_clicked = rc2.button("Auto-play", disabled=st.session_state["replay_rows"] >= 6000, width="stretch")
        reset_clicked = rc3.button("Reset replay", width="stretch")

        if reset_clicked:
            st.session_state["replay_rows"] = 1500
            st.session_state["replay_history"] = []
            st.session_state["replay_alert_shown"] = False

        if next_clicked and st.session_state["replay_rows"] < 6000:
            st.session_state["replay_rows"] = min(6000, st.session_state["replay_rows"] + step_size)
            with st.spinner(f"Re-learning on first {st.session_state['replay_rows']} rows..."):
                step_res = _run_replay_step(st.session_state["replay_rows"])
            st.session_state["replay_history"].append(step_res)

        if auto_clicked and st.session_state["replay_rows"] < 6000:
            with st.spinner("Auto-playing remaining chunks up to 6,000 rows..."):
                while st.session_state["replay_rows"] < 6000:
                    st.session_state["replay_rows"] = min(6000, st.session_state["replay_rows"] + step_size)
                    step_res = _run_replay_step(st.session_state["replay_rows"])
                    st.session_state["replay_history"].append(step_res)

        # Ensure initial 1500-row step is recorded
        if not st.session_state["replay_history"]:
            with st.spinner("Learning on initial 1,500 rows..."):
                st.session_state["replay_history"].append(_run_replay_step(st.session_state["replay_rows"]))

        hist_replay = st.session_state["replay_history"]
        latest = hist_replay[-1]

        if not latest["enough_failures"]:
            st.warning("Not enough failures yet to learn causes (showing observed failure rate so far).")

        g_col, info_col = st.columns([1, 1.5])
        with g_col:
            st.plotly_chart(build_risk_gauge(latest["risk"], title=f"Risk at {latest['n_rows']} rows", height=230), width="stretch")
        with info_col:
            m_a, m_b = st.columns(2)
            m_a.metric("Revealed rows", f"{latest['n_rows']} / 6,000")
            m_b.metric("Links found vs true", f"{latest['links_found']} / 14")

            # Alert card when risk exceeds 30%
            if latest["risk"] > 0.30 and latest.get("alert_recs"):
                st.error(f"ALERT: Failure risk reached {latest['risk']*100:.1f}% (above 30% threshold)! Top 2 recommended fixes:")
                for rec in latest["alert_recs"]:
                    paths = get_paths(latest["twin"].full_graph, rec["lever"])
                    ptxt = "; ".join(" → ".join(p) for p in paths) if paths else "causal link"
                    st.write(f"- **{rec['sentence']}** (path: {ptxt})")

        # Risk-over-time replay chart
        fig_rep = go.Figure()
        fig_rep.add_trace(go.Scatter(
            x=[h["n_rows"] for h in hist_replay],
            y=[h["risk"] * 100.0 for h in hist_replay],
            mode="lines+markers",
            name="Failure risk (%)",
            line=dict(color=COLORS["knob"], width=3),
        ))
        fig_rep.add_hline(y=30.0, line_dash="dash", line_color=COLORS["danger"], annotation_text="30% alert threshold")
        fig_rep.update_layout(
            xaxis_title="Revealed rows",
            yaxis_title="Failure risk (%)",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#1E293B",
        )
        st.plotly_chart(fig_rep, width="stretch")

        st.markdown("**Replay event log**")
        for h in hist_replay:
            st.text(h["event"])
        st.caption("Takeaway: As wear builds over time, CausalTwin continuously updates its map and alerts with causal fixes above 30% risk.")

    # ------------------------------------------------------------------
    # TAB 6: LAB (PROOF IT IS REAL)
    # ------------------------------------------------------------------
    with tabs[6]:
        what_am_i_looking_at(
            "Technical verification: custom random factory builder, learned equations, timings, and benchmarks.",
            "All numbers labeled 'computed live' are measured on the active factory right now.",
            "Proves the engine discovers structure and equations dynamically from data rather than hardcoding answers.",
        )

        st.subheader("Build a new factory")
        lc1, lc2 = st.columns([1, 2])
        with lc1:
            custom_seed = st.number_input("Factory seed (optional)", min_value=1, max_value=99999, value=250, step=1)
        with lc2:
            if st.button("Build a new factory"):
                with st.spinner(f"Building factory seed {int(custom_seed)} and fitting CausalTwin..."):
                    new_f, log_lines = build_random_factory(int(custom_seed), jitter=DEFAULT_JITTER)
                    st.session_state["active_factory"] = new_f
                    st.session_state["lab_log"] = log_lines
                st.rerun()

        if "lab_log" in st.session_state:
            for ln in st.session_state["lab_log"]:
                st.text(ln)

        if not factory["is_default"]:
            render_self_check(factory, proof_eval, retry_key="retry_lab")

        if not factory["is_default"] and factory["ranges"] is None:
            st.info("Ranges: computed for the default factory only.")
            if st.button("Compute ranges (B=6, about 30 s)"):
                with st.spinner("Resampling 6 contiguous windows (about 30s)..."):
                    acts = {k: do for k, _, do in PROOF_ACTIONS}
                    ints = effect_intervals(factory["train"], factory["test"], acts, model=twin, B=6, L=3500)
                    st.session_state["active_factory"]["ranges"] = {"actions": ints, "edges": [], "failure_parents": {}}
                st.rerun()

        st.subheader("Under the hood")
        lb_lab = proof_eval["link_breakdown"]
        st.write(
            f"**Link breakdown (active factory):** from data alone: **{lb_lab['data_alone']}**, "
            f"from the failure-cause step: **{lb_lab['failure_step']}**, "
            f"from expert knowledge: **{lb_lab['expert']}**, "
            f"total: **{lb_lab['total']} of {lb_lab['truth_total']}** `computed live`"
        )
        st.markdown("**Data preview (first 20 rows of active training data)** `computed live`")
        st.write("Columns:", ", ".join(factory["train"].columns))
        st.dataframe(factory["train"].head(20), width="stretch")

        st.markdown("**Learned equations in plain words** `computed live`")
        for eq in twin.describe_equations():
            st.code(eq, language="text")

        st.markdown("**Expert links supplied**")
        st.write("`wear -> vibration` (lag 0), `wear -> oil_pressure` (lag 0)")

        st.markdown("**Measured timings (active factory)** `computed live`")
        tm = factory["timings"]
        st.table(pd.DataFrame([
            {"Step": "Simulate data (6,000 train + 6,000 test)", "Time (s)": tm["simulate_s"]},
            {"Step": "Discover (PCMCI+) + Fit (Logit + Regression)", "Time (s)": tm["discover_and_fit_s"]},
            {"Step": "Normal ML fit (GradientBoosting)", "Time (s)": tm["normal_ml_fit_s"]},
            {"Step": "One what-if counterfactual", "Time (s)": tm["one_whatif_s"]},
            {"Step": "One recommend() search", "Time (s)": tm["one_recommend_s"]},
        ]))

        # Priority 3a: 20-factory Benchmark from benchmark.json
        st.markdown("---")
        st.subheader("20-factory benchmark (out-of-sample reliability)")
        bench_data, bench_err = load_json_safe("benchmark.json")
        if bench_err or not bench_data.get("summary"):
            st.warning("Run `python benchmark.py` to generate benchmark.json.")
        else:
            bsum = bench_data["summary"]
            brows = bench_data["factories"]
            bm1, bm2, bm3, bm4, bm5 = st.columns(5)
            bm1.metric("Data alone (median)", f"{bsum.get('median_data_links_found', 10):.0f} / 10")
            bm2.metric("Final graph (median)", f"{bsum['median_links_found']:.0f} / 14")
            bm3.metric("Median worst error", f"{bsum['median_worst_error_pp']:.2f} pp")
            bm4.metric("Exact failure causes", f"{bsum['failure_causes_correct_count']} / {bsum['num_factories']}")
            bm5.metric("Decoys ignored", f"{bsum['decoys_ignored_count']} / {bsum['num_factories']}")

            bdf = pd.DataFrame([
                {
                    "seed": r["seed"],
                    "data alone": r.get("data_links_found", 0),
                    "failure step": r.get("failure_links_found", 0),
                    "expert": r.get("expert_links_found", 0),
                    "final engine graph": r["links_found"],
                    "precision": r["precision"],
                    "failure_causes_correct": r["failure_causes_correct"],
                    "failure_causes": ", ".join(r["failure_causes"]),
                    "worst_error_pp": r["worst_error_pp"],
                    "decoys_ignored": r["decoys_ignored"],
                    "normal_ml_wrong": r["normal_ml_wrong_count"],
                }
                for r in brows
            ])
            st.dataframe(bdf, width="stretch", hide_index=True)

            fig_hist = go.Figure(go.Histogram(x=bdf["worst_error_pp"], nbinsx=10, marker_color=COLORS["knob"]))
            fig_hist.update_layout(
                xaxis_title="Worst counterfactual error per factory (percentage points)",
                yaxis_title="Number of factories",
                height=300,
                margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#1E293B",
            )
            st.plotly_chart(fig_hist, width="stretch")
            st.caption(
                f"Honest summary across {bsum['num_factories']} jittered factories (jitter={bsum['jitter']}): "
                f"median error is {bsum['median_worst_error_pp']:.2f} pp, while failure causes were missed in "
                f"{bsum['num_factories'] - bsum['failure_causes_correct_count']} factories (causing the {bsum['worst_case_error_pp']:.2f} pp worst case)."
            )

        # Priority 3b: Scalability from scalability.json
        st.markdown("---")
        st.subheader("Scalability & modular twin benchmark")
        scal_data, scal_err = load_json_safe("scalability.json")
        if scal_err or not scal_data.get("scaling"):
            st.warning("Run `python scalability.py` to generate scalability.json.")
        else:
            sdf = pd.DataFrame(scal_data["scaling"])
            mod = scal_data["modular_test"]
            fig_scal = go.Figure()
            for col_name, label, col_hex in [
                ("discovery_time_s", "Discovery (PCMCI+)", COLORS["danger"]),
                ("recommend_time_s", "Recommend search", COLORS["warn"]),
                ("fit_time_s", "Fit equations", COLORS["good"]),
                ("whatif_time_s", "One what-if", COLORS["knob"]),
            ]:
                fig_scal.add_trace(go.Scatter(
                    x=sdf["N"], y=sdf[col_name], mode="lines+markers", name=label, line=dict(color=col_hex, width=2.5)
                ))
            fig_scal.update_layout(
                xaxis_title="Number of sensors (N)",
                yaxis_title="Time (seconds, log scale)",
                yaxis_type="log",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#1E293B",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_scal, width="stretch")

            ratio = mod["joint_56_time_s"] / max(mod["modular_4x14_time_s"], 1e-6)
            st.write(
                f"Measured on {scal_data['cpu_cores']} CPU cores (T=2,000 rows): what-if stays fast "
                f"({sdf.loc[0, 'whatif_time_s']:.3f}s at N=14 → {sdf.loc[1, 'whatif_time_s']:.3f}s at N=28 → "
                f"{sdf.loc[2, 'whatif_time_s']:.3f}s at N=56). "
                f"Recommend grows with sensors because it searches across knobs "
                f"({sdf.loc[0, 'recommend_time_s']:.2f}s at N=14 → {sdf.loc[1, 'recommend_time_s']:.2f}s at N=28 → "
                f"{sdf.loc[2, 'recommend_time_s']:.2f}s at N=56). "
                f"Discovery is the expensive step and grows fast "
                f"({sdf.loc[0, 'discovery_time_s']:.2f}s at N=14 → {sdf.loc[1, 'discovery_time_s']:.2f}s at N=28 → "
                f"{sdf.loc[2, 'discovery_time_s']:.2f}s at N=56). "
                f"Splitting 56 sensors into 4 groups of 14 cut discovery from {mod['joint_56_time_s']:.2f}s to "
                f"{mod['modular_4x14_time_s']:.2f}s (measured ratio: {ratio:.2f}x faster) while finding "
                f"{mod['modular_4x14_true_links_found']} of {mod['total_true_links']} true links in both cases. "
                f"Not solved: very large single systems; we would use one twin per machine/line."
            )

        # Priority 6 (Experimental): Bring your own CSV data
        st.markdown("---")
        with st.expander("Experimental: Bring your own data (CSV)"):
            st.caption("Upload a time-ordered CSV (one row per step), pick the 0/1 failure column and knob columns, and run discovery live.")
            up_file = st.file_uploader("Upload sensor CSV", type=["csv"])
            if up_file is not None:
                try:
                    user_df = pd.read_csv(up_file).dropna()
                    num_cols = [c for c in user_df.columns if pd.api.types.is_numeric_dtype(user_df[c])]
                    if len(num_cols) < 3:
                        st.warning("Need at least 3 numeric columns to discover causes.")
                    else:
                        fail_col = st.selectbox("Failure column (0/1)", num_cols, index=len(num_cols) - 1)
                        knob_cols = st.multiselect("Knob columns", [c for c in num_cols if c != fail_col])
                        if st.button("Run discovery on uploaded CSV"):
                            from tigramite import data_processing as pp
                            from tigramite.pcmci import PCMCI
                            from tigramite.independence_tests.parcorr import ParCorr
                            import statsmodels.api as sm

                            sensors = [c for c in num_cols if c != fail_col]
                            cols = sensors + [fail_col]
                            X = user_df[cols].to_numpy(dtype=float)
                            X = (X - X.mean(0)) / np.where(X.std(0) > 1e-8, X.std(0), 1.0)
                            pcmci = PCMCI(dataframe=pp.DataFrame(X, var_names=cols), cond_ind_test=ParCorr(), verbosity=0)
                            res = pcmci.run_pcmciplus(tau_min=0, tau_max=1, pc_alpha=0.01, reset_lagged_links=False)
                            g = res["graph"]
                            found = []
                            for i, src in enumerate(cols):
                                for j, dst in enumerate(cols):
                                    for tau in (0, 1):
                                        if g[i, j, tau] == "-->" and src != fail_col and dst != fail_col and dst not in knob_cols:
                                            found.append(f"{src} -> {dst} (lag {tau})")
                            Xs = (user_df[sensors] - user_df[sensors].mean()) / np.where(user_df[sensors].std() > 1e-8, user_df[sensors].std(), 1.0)
                            lres = sm.Logit(user_df[fail_col].astype(int), sm.add_constant(Xs)).fit(disp=False)
                            top_causes = [v for v in sensors if lres.pvalues[v] < 0.01]
                            st.info("No answer key on real data (expert links not used).")
                            st.write("**Top failure causes (p < 0.01):**", top_causes if top_causes else "None under p < 0.01")
                            st.write("**Discovered oriented links:**", found if found else "None at alpha=0.01")
                except Exception as exc:
                    st.error(f"Could not analyze CSV: {exc}")

    # ------------------------------------------------------------------
    # TAB 7: ABOUT
    # ------------------------------------------------------------------
    with tabs[7]:
        what_am_i_looking_at(
            "Project overview, technical pipeline, deployment model, and honest limitations.",
            "Read top to bottom for a summary of how CausalTwin works and where it applies.",
            "Explains why causal digital twins matter in real industrial and cloud reliability workflows.",
        )

        st.subheader("Problem")
        st.write(
            "Standard machine learning learns correlations, not causes. When asked what setting to change, "
            "it often suggests adjusting a symptom sensor instead of a real control knob."
        )
        st.subheader("Target users and stakeholders")
        st.markdown(
            "- Plant operators, reliability engineers, cloud/SRE teams, and energy/logistics ops."
        )
        st.subheader("Proposed solution")
        st.write(
            "CausalTwin discovers the cause-and-effect map from time-series telemetry, merges domain links, "
            "and simulates interventions forward in causal order."
        )
        st.subheader("Key features")
        st.markdown(
            "- Ignores symptom decoys automatically\n"
            "- Fast counterfactual simulation (milliseconds per scenario)\n"
            "- Smallest-fix search with stability & confidence checks\n"
            "- Live Judge's Challenge, Impact Calculator, and streaming replay"
        )
        st.subheader("Technical implementation")
        st.markdown(
            "1. Simulate time-ordered sensor data. 2. Discover causal links with PCMCI+. "
            "3. Find failure causes with logistic selection. 4. Estimate linear & logistic edge equations. "
            "5. Run fast what-if and recommend searches. 6. Measure stability by window resampling."
        )
        st.subheader("Technologies used")
        st.write("Python, numpy, pandas, scikit-learn, statsmodels, tigramite PCMCI+, networkx, plotly, Streamlit.")
        st.subheader("Working demonstration")
        st.write(
            "Walk through Start here → The proof → Causal graph → What-if + Challenge → Recommendation + Impact → Watch it work. "
            "On the default factory, CausalTwin recovers 14 of 14 true links (from data alone: 10, from the failure-cause step: 2, from expert knowledge: 2)."
        )
        st.subheader("Potential impact and practical value")
        st.write(
            "By separating real causes from downstream symptoms, teams avoid wasted interventions on alarm sensors, "
            "direct maintenance where it lowers failure risk, and quantify expected failures and cost avoided."
        )
        st.subheader("Scalability and deployment")
        st.write(
            "In production, causal discovery runs periodically offline while what-if runs live. "
            "Large plants split naturally into one twin per machine or production line (measured 2.08x faster than one joint model on 56 sensors). "
            "Not solved: very large single systems; we would use one twin per machine/line."
        )
        st.subheader("Honest limits and future work")
        st.markdown(
            "- Runs on a simulated factory system with a known truth.\n"
            "- Two expert links were supplied (`wear -> vibration`, `wear -> oil_pressure`).\n"
            "- Stability means getting the same answer on different data samples, not proof of truth.\n"
            "- Confidence ranges are slightly narrow because windows overlap.\n"
            "- Next steps: validation on real plant telemetry and adding per-knob cost weights."
        )


if __name__ == "__main__":
    main()
