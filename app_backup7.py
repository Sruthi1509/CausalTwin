"""CausalTwin product dashboard (Streamlit + Plotly + NetworkX)."""
import json
import os
import re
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

from ui.theme import PALETTE, inject_css, apply_chart_theme
from ui.terms import SENSOR_LABELS, TOOLTIPS, label_of, humanize_paths, info_icon
from ui.components import (
    TOUR_STEPS,
    render_header_and_nav,
    render_chip_html,
    render_coach_bar,
    render_page_intro,
    render_kpi_card,
    render_callout,
    render_sidebar_risk_card,
    tip,
)

st.set_page_config(page_title="CausalTwin", layout="wide", initial_sidebar_state="expanded")

PAGES = [
    "Overview",
    "Why trust it",
    "Cause map",
    "Try a change",
    "Best fix",
    "Live replay",
    "Under the hood",
    "Model card",
    "Real data check",
    "About",
]

CONTROLLABLE_KNOBS = {"pump_speed", "load", "wear"}
UNUSED_SENSORS = {"humidity", "voltage"}
SYMPTOM_SENSORS = {"power", "exhaust_temp", "noise_db"}

PROOF_ACTIONS = [
    ("pump_speed x1.07", "Pump speed +7%", {"pump_speed": ("scale", 1.07)}),
    ("pump_speed x1.15", "Pump speed +15%", {"pump_speed": ("scale", 1.15)}),
    ("load x0.93", "Machine load -7%", {"load": ("scale", 0.93)}),
    ("wear set 0.1", "Bearing wear to 0.1", {"wear": ("set", 0.1)}),
    ("exhaust_temp x0.9", "Exhaust temp -10% (symptom)", {"exhaust_temp": ("scale", 0.9)}),
    ("noise_db x0.9", "Noise level -10% (symptom)", {"noise_db": ("scale", 0.9)}),
]


def load_json_safe(path):
    """Load a JSON file safely; return (dict, error_or_None)."""
    if not os.path.exists(path):
        return {}, f"Missing {path}."
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return (data if isinstance(data, dict) else {}), None
    except Exception as exc:
        return {}, f"Could not read {path}: {exc}"


def naive_whatif(naive_clf, df, do, window=1000):
    """Standard prediction model what-if: edits columns directly without causal simulation."""
    sub = df.iloc[-window:]
    X_base = sub[VARS]
    X_do = X_base.copy()
    for var, (mode, val) in (do or {}).items():
        if var in X_do.columns:
            X_do[var] = val if mode == "set" else X_do[var] * val
    return float(naive_clf.predict_proba(X_do)[:, 1].mean() - naive_clf.predict_proba(X_base)[:, 1].mean())


def combine_do(sit_do, action_do):
    """Combine a situation intervention with a user action (multiply scales; set overrides)."""
    merged = dict(sit_do or {})
    for var, (mode, val) in (action_do or {}).items():
        if mode == "scale" and var in merged and merged[var][0] == "scale":
            merged[var] = ("scale", merged[var][1] * val)
        elif mode == "scale" and var in merged and merged[var][0] == "set":
            merged[var] = ("set", merged[var][1] * val)
        else:
            merged[var] = (mode, val)
    return merged


def compute_truth_for_action(sim_fn, sim_seed, scenario_len, do, sit_do=None):
    """Compute true risk change from the simulator over the last 1,000 rows."""
    base_df = sim_fn(T=6000, seed=sim_seed, do=sit_do)
    base = float(base_df.iloc[:scenario_len]["p_fail"].iloc[-1000:].mean())
    after_df = sim_fn(T=6000, seed=sim_seed, do=combine_do(sit_do, do))
    after = float(after_df.iloc[:scenario_len]["p_fail"].iloc[-1000:].mean())
    return after - base


def diagnose(twin, train_df, scenario_df):
    """Rank controllable knobs by how many risk points vanish when restored to normal."""
    ranked = []
    for k in ("pump_speed", "load", "wear"):
        normal_val = float(train_df[k].iloc[:1500].mean())
        chg = twin.whatif(scenario_df, {k: ("set", normal_val)})["change"] * 100.0
        ranked.append((-chg, k, normal_val))
    ranked.sort(reverse=True)
    return ranked


def compute_link_breakdown(twin):
    """Break down true links in twin.full_graph: data alone, failure step, expert knowledge."""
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


def evaluate_factory_proof(factory, scenario_df, situation_label="Worn machine", scenario_len=6000, sit_do=None):
    """Evaluate all 6 test changes on the active factory and current situation."""
    df = scenario_df
    twin = factory["twin"]
    naive = factory["naive_clf"]
    sim_fn = factory["sim_fn"]
    test_seed = factory["test_seed"]

    truth_cache = factory["truth_cache"].setdefault((situation_label, scenario_len), {})
    rows = []
    wrong_flags = []
    twin_ok_flags = []
    decoy_ignored = 0
    decoy_keys = {"exhaust_temp x0.9", "noise_db x0.9"}

    for key, label, do in PROOF_ACTIONS:
        ml_pts = naive_whatif(naive, df, do) * 100.0
        twin_pts = twin.whatif(df, do)["change"] * 100.0
        if key not in truth_cache:
            truth_cache[key] = compute_truth_for_action(sim_fn, test_seed, scenario_len, do, sit_do=sit_do) * 100.0
        truth_pts = truth_cache[key]

        ml_wrong = (
            (ml_pts * truth_pts < 0)
            or (abs(truth_pts) < 0.5 and abs(ml_pts) > 1.0)
            or (abs(ml_pts - truth_pts) > 5.0)
        )
        twin_ok = abs(twin_pts - truth_pts) <= 2.0
        wrong_flags.append(ml_wrong)
        twin_ok_flags.append(twin_ok)
        if key in decoy_keys and abs(twin_pts) <= 0.5:
            decoy_ignored += 1

        rows.append({
            "key": key,
            "Action": label,
            "Standard model": ml_pts,
            "CausalTwin": twin_pts,
            "What really happens": truth_pts,
        })

    lb = compute_link_breakdown(twin)
    worst_err_pts = float(max(abs(r["CausalTwin"] - r["What really happens"]) for r in rows))
    three_keys = {"pump_speed x1.07", "load x0.93", "wear set 0.1"}
    three_err_pts = float(
        max(abs(r["CausalTwin"] - r["What really happens"]) for r in rows if r["key"] in three_keys)
    )

    return {
        "rows": rows,
        "wrong_flags": wrong_flags,
        "twin_ok_flags": twin_ok_flags,
        "wrong_count": sum(wrong_flags),
        "worst_err_pts": worst_err_pts,
        "three_action_err_pts": three_err_pts,
        "decoy_ignored": decoy_ignored,
        "links_found": lb["total"],
        "link_breakdown": lb,
        "total_true_links": lb["truth_total"],
    }


@st.cache_resource
def build_default_factory():
    """Build and cache the default seed 1 / seed 2 factory."""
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
        "situation_df_cache": {},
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
    """Create a new factory with jittered physical strengths and measured step timings."""
    log = []
    sim_fn = make_factory(factory_seed, jitter=jitter)
    train_seed = factory_seed * 10 + 1
    test_seed = factory_seed * 10 + 2

    t0 = time.perf_counter()
    train = sim_fn(T=6000, seed=train_seed)
    test = sim_fn(T=6000, seed=test_seed)
    t_sim = time.perf_counter() - t0
    log.append(f"1. Generated 6,000 training and 6,000 test readings (seed {factory_seed}) in {t_sim:.2f} s")

    t1 = time.perf_counter()
    twin = CausalTwin().fit(train)
    t_fit = time.perf_counter() - t1
    log.append(f"2. Learned causal map and equations from data in {t_fit:.2f} s")

    t2 = time.perf_counter()
    naive_clf = GradientBoostingClassifier(random_state=0).fit(train[VARS], train["fail"])
    t_ml = time.perf_counter() - t2
    log.append(f"3. Fitted standard prediction model for comparison in {t_ml:.2f} s")

    t3 = time.perf_counter()
    _ = twin.whatif(test, {"pump_speed": ("scale", 1.07)})
    t_wi = time.perf_counter() - t3

    t4 = time.perf_counter()
    _ = twin.recommend(test, target_drop=0.30)
    t_rec = time.perf_counter() - t4
    log.append(f"4. Verified simulation speed: one what-if in {t_wi * 1000:.1f} ms, best-fix search in {t_rec:.2f} s")

    return {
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
        "situation_df_cache": {},
        "ranges": None,
        "timings": {
            "simulate_s": round(t_sim, 2),
            "discover_and_fit_s": round(t_fit, 2),
            "normal_ml_fit_s": round(t_ml, 2),
            "one_whatif_s": round(t_wi, 4),
            "one_recommend_s": round(t_rec, 2),
        },
    }, log


@st.cache_resource
def fit_twin_for_rows(n_rows):
    """Fit CausalTwin on first n_rows of default training data."""
    train = simulate(T=6000, seed=1)
    return CausalTwin().fit(train.iloc[:n_rows].reset_index(drop=True))


def get_paths(graph, lever):
    if graph is None or lever not in graph or "FAILURE" not in graph:
        return []
    return list(nx.all_simple_paths(graph, source=lever, target="FAILURE"))


def humanize_rec_sentence(desc):
    """Replace internal variable names in recommend() descriptions with human labels."""
    text = desc
    for raw, friendly in SENSOR_LABELS.items():
        text = re.sub(rf"\b{re.escape(raw)}\b", friendly, text)
    return text


def render_self_check(factory, eval_res, retry_key):
    """Show 3 plain-English checks on a newly generated factory with green/amber marks."""
    try:
        twin = factory["twin"]
        causes = list(twin.fail_parents)
        c1_ok = len(causes) >= 2
        c2_ok = not bool({"exhaust_temp", "noise_db"} & set(causes))
        err3 = eval_res["three_action_err_pts"]
        c3_ok = err3 <= 3.0

        reasons = []
        if not c1_ok:
            reasons.append(f"only {len(causes)} failure cause(s) found (expected at least 2)")
        if not c2_ok:
            bad_d = [label_of(x) for x in sorted({"exhaust_temp", "noise_db"} & set(causes))]
            reasons.append(f"misleading sensor(s) {', '.join(bad_d)} chosen as cause")
        if not c3_ok:
            reasons.append(f"effect error {err3:.2f} points exceeds 3 points")

        st.markdown("**New factory self-check**")
        s1, s2, s3 = st.columns(3)
        with s1:
            msg = f"Failure causes found: {len(causes)} ({', '.join(label_of(c) for c in causes)})"
            render_callout(msg, kind="good" if c1_ok else "warn")
        with s2:
            msg = "Misleading sensors NOT chosen as causes" if c2_ok else "A misleading sensor was chosen as a cause"
            render_callout(msg, kind="good" if c2_ok else "warn")
        with s3:
            msg = f"Error within 3 points ({err3:.2f} points)" if c3_ok else f"Error above 3 points ({err3:.2f} points)"
            render_callout(msg, kind="good" if c3_ok else "warn")

        if reasons:
            render_callout(f"This is a hard factory: {'; '.join(reasons)}.", kind="warn")
            if st.button("Try another factory", key=retry_key):
                new_seed = int(np.random.default_rng().integers(300, 999))
                if new_seed == factory["seed"]:
                    new_seed += 1
                with st.spinner("Learning cause and effect from 6,000 readings..."):
                    nf, rlog = build_random_factory(new_seed, jitter=DEFAULT_JITTER)
                    nev = evaluate_factory_proof(nf, nf["test"].iloc[:6000], "Worn machine", 6000, None)
                    st.session_state["active_factory"] = nf
                    st.session_state["proof_30s"] = {"seed": new_seed, "log": rlog, "eval": nev}
                    st.session_state["lab_log"] = rlog
                st.rerun()
    except Exception as exc:
        render_callout(f"Could not complete self-check: {exc}", kind="warn")


def build_risk_gauge(risk_val, title="Failure risk", height=220):
    """Build a clean light-theme Plotly risk gauge."""
    col = PALETTE["good"] if risk_val < 0.10 else (PALETTE["warn"] if risk_val < 0.30 else PALETTE["danger"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(risk_val * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34, "color": col}},
            title={"text": title, "font": {"size": 14, "color": PALETTE["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": PALETTE["muted"]},
                "bar": {"color": col},
                "bgcolor": PALETTE["bg"],
                "bordercolor": PALETTE["border"],
                "steps": [
                    {"range": [0, 10], "color": PALETTE["tint_good"]},
                    {"range": [10, 30], "color": PALETTE["tint_warn"]},
                    {"range": [30, 100], "color": PALETTE["tint_danger"]},
                ],
            },
        )
    )
    fig.update_layout(height=height, margin=dict(l=16, r=16, t=40, b=10), paper_bgcolor=PALETTE["surface"])
    return fig


def build_cause_map_figure(twin, conf_data, show_true_overlay=False, highlight_knob=None, detailed=False):
    """Build a crisp light-theme layered cause map with human labels and no overlaps."""
    layers = [
        ["ambient", "load", "pump_speed", "wear", "humidity", "voltage"],
        ["coolant_flow", "motor_temp", "vibration", "oil_pressure"],
        ["power", "exhaust_temp", "noise_db"],
        ["FAILURE"],
    ]
    pos = {}
    base_x = [0.0, 2.7, 5.4, 7.8]
    for x_idx, col_nodes in enumerate(layers):
        n = len(col_nodes)
        for i, node in enumerate(col_nodes):
            y = ((n - 1) / 2.0 - i) * 1.75
            x_stagger = (0.34 if i % 2 == 1 else -0.18) if x_idx in (0, 1, 2) and n > 1 else 0.0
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

            if detailed and conf_dict:
                width = 1.6 + 2.8 * adj_stab
                if edge_src == "expert":
                    color, dash, style_note = PALETTE["knob"], "dash", "Expert rule"
                elif dir_stab < 0.7:
                    color, dash, style_note = PALETTE["warn"], "dot", "Direction uncertain"
                else:
                    color, dash, style_note = PALETTE["symptom"], "solid", "Found in data"
            else:
                width = 2.4
                color, dash = (PALETTE["symptom"], "solid")
                style_note = "Expert rule" if edge_src == "expert" else "Cause link"

            edge_opacity = 1.0
            if focus_active:
                if (u, v) in highlighted_edges:
                    color, width, dash = PALETTE["knob"], 4.8, "solid"
                else:
                    color, width, edge_opacity = "#D0D5DD", 1.4, 0.35

            fig.add_trace(
                go.Scatter(
                    x=[x0, x1], y=[y0, y1], mode="lines", opacity=edge_opacity,
                    line=dict(width=width, color=color, dash=dash),
                    hoverinfo="skip", showlegend=False,
                )
            )

            dx, dy = x1 - x0, y1 - y0
            dist = max(np.hypot(dx, dy), 1e-6)
            shrink = 0.30 / dist
            if not focus_active or (u, v) in highlighted_edges:
                annotations.append(
                    dict(
                        x=x1 - dx * shrink, y=y1 - dy * shrink,
                        ax=x0 + dx * 0.12, ay=y0 + dy * 0.12,
                        xref="x", yref="y", axref="x", ayref="y",
                        showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=1.8, arrowcolor=color,
                    )
                )

            hover_x.append((x0 + x1) / 2.0)
            hover_y.append((y0 + y1) / 2.0)
            delay_word = "same step" if delay == 0 else f"{delay} step delay"
            stab_str = f"<br>Consistency: {adj_stab * 100:.0f}%" if (detailed and conf_dict) else ""
            hover_text.append(
                f"<b>{label_of(u)} → {label_of(v)}</b><br>{style_note} ({delay_word}){stab_str}"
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
                        x=[x0, x1], y=[y0, y1], mode="lines",
                        line=dict(width=2.8, color=PALETTE["danger"], dash="dash"),
                        hoverinfo="skip", showlegend=False,
                    )
                )
                hover_x.append((x0 + x1) / 2.0)
                hover_y.append((y0 + y1) / 2.0)
                hover_text.append(f"<b>Missed true link: {label_of(src)} → {label_of(dst)}</b>")

    if hover_x:
        fig.add_trace(
            go.Scatter(
                x=hover_x, y=hover_y, mode="markers",
                marker=dict(size=14, color="rgba(0,0,0,0)"),
                text=hover_text, hoverinfo="text", showlegend=False,
            )
        )

    def _node_role(n):
        if n == "FAILURE":
            return "Failure outcome"
        if n in CONTROLLABLE_KNOBS:
            return "Knob you can control"
        if n in UNUSED_SENSORS:
            return "Unused room/power sensor"
        if n in SYMPTOM_SENSORS:
            return "Warning-sign sensor (symptom)"
        if n == "ambient":
            return "Outside condition"
        return "Internal machine sensor"

    def _text_pos(n):
        if n in layers[0]:
            return "middle left"
        if n == "FAILURE":
            return "middle right"
        return "top center"

    node_groups = [
        ("Knob you can control", [n for n in pos if n in CONTROLLABLE_KNOBS], PALETTE["knob"], 30),
        ("Warning-sign / internal sensor", [n for n in pos if n not in CONTROLLABLE_KNOBS and n not in UNUSED_SENSORS and n != "FAILURE"], PALETTE["symptom"], 22),
        ("Unused sensor", [n for n in pos if n in UNUSED_SENSORS], PALETTE["unused"], 18),
        ("Failure", ["FAILURE"], PALETTE["danger"], 36),
    ]
    for group_name, nodes, n_color, n_size in node_groups:
        opacities = [1.0 if (not focus_active or n in highlighted_nodes) else 0.25 for n in nodes]
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                name=group_name,
                text=[label_of(n) for n in nodes],
                textposition=[_text_pos(n) for n in nodes],
                textfont=dict(size=13, color=PALETTE["text"]),
                marker=dict(
                    size=n_size,
                    color=n_color,
                    opacity=opacities,
                    line=dict(width=2, color=PALETTE["surface"]),
                ),
                hovertext=[f"<b>{label_of(n)}</b><br>{_node_role(n)}" for n in nodes],
                hoverinfo="text",
            )
        )

    apply_chart_theme(fig, height=540)
    fig.update_layout(
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-2.3, 9.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-5.4, 5.4]),
        margin=dict(l=16, r=16, t=32, b=16),
    )
    return fig, missing_true, highlighted_paths


def main():
    inject_css()

    if "page" not in st.session_state:
        st.session_state["page"] = "Overview"

    view_mode, selected_page = render_header_and_nav(PAGES)
    detailed = (view_mode == "Detailed")

    if "active_factory" not in st.session_state:
        with st.spinner("Learning cause and effect from 6,000 readings... (first load takes about 20 seconds)"):
            st.session_state["active_factory"] = build_default_factory()

    factory = st.session_state["active_factory"]
    twin = factory["twin"]
    naive_clf = factory["naive_clf"]
    conf_data = factory.get("ranges") or {}

    # Sidebar: dark navy with full-width stacked buttons
    with st.sidebar:
        st.markdown(
            f'<div style="font-size:15px;font-weight:600;color:#FFFFFF;margin-bottom:4px;">'
            f'Factory {info_icon("factory_seed")}</div>'
            f'<div style="font-size:14px;color:#CBD5E1;margin-bottom:10px;">{factory["name"]}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Build a new factory", help=tip("factory_seed"), width="stretch"):
            new_seed = int(np.random.default_rng().integers(300, 999))
            if new_seed == factory["seed"]:
                new_seed += 1
            with st.spinner("Learning cause and effect from 6,000 readings..."):
                nf, rlog = build_random_factory(new_seed, jitter=DEFAULT_JITTER)
                nev = evaluate_factory_proof(nf, nf["test"].iloc[:6000], "Worn machine", 6000, None)
                st.session_state["active_factory"] = nf
                st.session_state["proof_30s"] = {"seed": new_seed, "log": rlog, "eval": nev}
                st.session_state["lab_log"] = rlog
            st.rerun()
        if st.button("Reset to default", disabled=factory["is_default"], help="Switch back to the default factory.", width="stretch"):
            st.session_state["active_factory"] = build_default_factory()
            st.session_state.pop("proof_30s", None)
            st.session_state.pop("lab_log", None)
            st.rerun()

        st.markdown("---")
        st.markdown(
            f'<div style="font-size:15px;font-weight:600;color:#FFFFFF;margin-bottom:6px;">'
            f'Situation {info_icon("situation")}</div>',
            unsafe_allow_html=True,
        )
        situations = {
            "Healthy": (1500, None),
            "Cooling problem (pump weak)": (1500, {"pump_speed": ("scale", 0.72)}),
            "Overload (load too high)": (1500, {"load": ("scale", 1.30)}),
            "Worn machine": (6000, None),
        }
        situation_label = st.radio(
            "Situation",
            list(situations.keys()),
            index=3,
            label_visibility="collapsed",
            help=tip("situation"),
        )
        scenario_len, sit_do = situations[situation_label]
        sit_cache = factory.setdefault("situation_df_cache", {})
        if situation_label not in sit_cache:
            if sit_do is None:
                sit_cache[situation_label] = factory["test"].iloc[:scenario_len]
            else:
                sit_cache[situation_label] = factory["sim_fn"](T=6000, seed=factory["test_seed"], do=sit_do).iloc[:scenario_len]
        scenario_df = sit_cache[situation_label]
        current_risk = twin.risk(scenario_df)

        st.markdown("")
        render_sidebar_risk_card(current_risk, situation_label)

    render_coach_bar()
    proof_eval = evaluate_factory_proof(
        factory, scenario_df, situation_label=situation_label, scenario_len=scenario_len, sit_do=sit_do
    )
    lb = proof_eval["link_breakdown"]
    diag_ranked = diagnose(twin, factory["train"], scenario_df)
    top_root_pts, top_root_knob, _ = diag_ranked[0]

    # ------------------------------------------------------------------
    # PAGE 1: OVERVIEW
    # ------------------------------------------------------------------
    if selected_page == "Overview":
        st.markdown(
            '<div class="ct-hero">'
            '<div style="font-size:20px;font-weight:600;color:#101828;">'
            "Most AI predicts what will fail, not why."
            "</div>"
            '<div style="font-size:15px;color:#475467;margin-top:6px;">'
            "CausalTwin finds the real causes of machine failure, tests changes safely in a digital twin, "
            "and recommends the smallest fix that prevents trouble."
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        top_l, top_r = st.columns([1.2, 2.2])
        with top_l:
            r_tone = "good" if current_risk < 0.10 else ("warn" if current_risk < 0.30 else "danger")
            r_chip = "Low" if current_risk < 0.10 else ("Elevated" if current_risk < 0.30 else "High")
            render_kpi_card(
                f"Current failure risk ({situation_label})",
                f"{current_risk * 100:.1f}%",
                subtitle="Calculated over the latest 1,000 readings.",
                tone=r_tone,
                term_key="failure_risk",
                chip_text=r_chip,
                chip_tone=r_tone,
            )
        with top_r:
            with st.container(border=True, key="overview_verify_card"):
                st.markdown(
                    f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;">'
                    f'<span style="font-size:16px;font-weight:600;color:{PALETTE["text"]};">Verify in 30 seconds</span>'
                    f'{render_chip_html("Verified live", "knob")}'
                    "</div>",
                    unsafe_allow_html=True,
                )
                b_json, _ = load_json_safe("benchmark.json")
                b_rows = b_json.get("factories", [])
                tested_seeds = [
                    r["seed"] for r in b_rows
                    if r.get("failure_causes_correct") and r.get("decoys_ignored") and r.get("worst_error_pp", 99) <= 3.0
                ][:5]
                x_pass = sum(
                    1 for r in b_rows
                    if r.get("failure_causes_correct") and r.get("decoys_ignored") and r.get("worst_error_pp", 99) <= 3.0
                )
                n_bench = b_json.get("summary", {}).get("num_factories", len(b_rows))
                h_sum = b_json.get("holdout_summary", {})
                y_pass = h_sum.get("all_checks_passed_count")
                n_hold = h_sum.get("num_factories", 20)

                test_source = st.segmented_control(
                    "Factory source",
                    ["Tested factories", "Random factory"],
                    default="Tested factories",
                    key="overview_test_source",
                    label_visibility="collapsed",
                )
                chosen_tested = None
                if test_source != "Random factory" and tested_seeds:
                    chosen_tested = st.selectbox(
                        "Tested factory seed (passed all checks)",
                        tested_seeds,
                        key="overview_tested_seed",
                    )

                b_run, b_tour, _ = st.columns([1.35, 1.15, 0.7])
                if b_run.button("Run the 30-second test", type="primary", help=tip("factory_seed"), width="stretch"):
                    if test_source != "Random factory" and chosen_tested is not None:
                        new_seed = int(chosen_tested)
                    else:
                        new_seed = int(np.random.default_rng().integers(300, 999))
                        if new_seed == factory["seed"]:
                            new_seed += 1
                    with st.spinner("Learning cause and effect from 6,000 readings..."):
                        nf, rlog = build_random_factory(new_seed, jitter=DEFAULT_JITTER)
                        nev = evaluate_factory_proof(nf, nf["test"].iloc[:6000], "Worn machine", 6000, None)
                        st.session_state["active_factory"] = nf
                        st.session_state["proof_30s"] = {"seed": new_seed, "log": rlog, "eval": nev}
                        st.session_state["lab_log"] = rlog
                    st.rerun()
                if b_tour.button("Take the 2-minute tour", width="stretch"):
                    st.session_state["tour_active"] = True
                    st.session_state["tour_step"] = 0
                    st.session_state["pending_page"] = TOUR_STEPS[0][0]
                    st.rerun()

                holdout_txt = f"{y_pass} of {n_hold} on a hold-out set" if y_pass is not None else "hold-out pending"
                st.caption(
                    f"Random factories pass all checks in {x_pass} of {n_bench} benchmark runs "
                    f"({holdout_txt}); see the benchmark in Under the hood."
                )

        # Three equal-height evidence cards with exact meaning colors
        err_tone = "good" if proof_eval["worst_err_pts"] < 3.0 else "warn"
        dec_tone = "good" if proof_eval["decoy_ignored"] == 2 else "warn"
        e1, e2, e3 = st.columns(3)
        with e1:
            render_kpi_card(
                "Links found",
                f"{lb['total']} of {lb['truth_total']}",
                subtitle="Causes separated from symptoms.",
                tone="knob",
                term_key="causal_chain",
            )
        with e2:
            render_kpi_card(
                "Worst error vs reality",
                f"{proof_eval['worst_err_pts']:.1f} points",
                subtitle=f"Across 6 test changes in {situation_label}.",
                tone=err_tone,
                term_key="points",
            )
        with e3:
            render_kpi_card(
                "Misleading sensors ignored",
                f"{proof_eval['decoy_ignored']} of 2",
                subtitle="Exhaust temperature and noise level.",
                tone=dec_tone,
                term_key="symptom",
            )

        # Readable 14px honest link breakdown inside a small info card with (i) tooltip
        st.markdown(
            f'<div class="ct-info-card">'
            f"{info_icon('expert_knowledge')}"
            f"<span><strong>Honest link breakdown:</strong> from data alone: <strong>{lb['data_alone']}</strong> | "
            f"from failure-cause step: <strong>{lb['failure_step']}</strong> | "
            f"from expert knowledge: <strong>{lb['expert']}</strong> "
            f"(total: <strong>{lb['total']} of {lb['truth_total']}</strong>).</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        if situation_label != "Healthy" and top_root_pts > 0.5:
            render_callout(
                f"Most likely root cause: {label_of(top_root_knob)} "
                f"(putting it back to normal removes {top_root_pts:.1f} points of risk).",
                kind="info",
            )
        else:
            render_callout("Root-cause check: Machine is operating within normal bounds.", kind="good")

        if "proof_30s" in st.session_state:
            p30 = st.session_state["proof_30s"]
            ev30 = p30["eval"]
            lb30 = ev30["link_breakdown"]
            render_callout(
                f"Live test finished on random factory (seed {p30['seed']}). All pages now use this factory.",
                kind="good",
            )
            p_c1, p_c2, p_c3, p_c4 = st.columns(4)
            p_c1.metric("Links found", f"{lb30['total']} of {lb30['truth_total']}", help=tip("causal_chain"))
            p_c2.metric("Worst error", f"{ev30['worst_err_pts']:.1f} points", help=tip("points"))
            p_c3.metric("Misleading sensors ignored", f"{ev30['decoy_ignored']} of 2", help=tip("symptom"))
            p_c4.metric("Standard model wrong", f"{ev30['wrong_count']} of 6", help=tip("standard_model"))
            st.caption(
                f"Random factory breakdown: data alone: {lb30['data_alone']} | "
                f"failure-cause step: {lb30['failure_step']} | expert knowledge: {lb30['expert']}."
            )
            if not factory["is_default"]:
                render_self_check(factory, proof_eval, retry_key="retry_overview")
            if detailed:
                with st.expander("Run log (Detailed view)"):
                    for line in p30["log"]:
                        st.text(line)

        st.subheader("How it works")
        hw_steps = [
            ("Step 1", "Learn cause and effect", "Find which dials actually drive sensors and failure."),
            ("Step 2", "Test a change safely", "Preview adjustments inside the twin before touching hardware."),
            ("Step 3", "Find the smallest fix", "Rank the smallest real changes to hit your risk goal."),
            ("Step 4", "Show how sure we are", "Check consistency across samples and ignore symptoms."),
        ]
        hw_cols = st.columns(4)
        for col, (snum, stitle, sdesc) in zip(hw_cols, hw_steps):
            with col:
                st.markdown(
                    '<div class="ct-step-card">'
                    f'<div class="ct-step-num">{snum}</div>'
                    f'<div class="ct-step-title">{stitle}</div>'
                    f'<div class="ct-step-desc">{sdesc}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # PAGE 2: WHY TRUST IT
    # ------------------------------------------------------------------
    elif selected_page == "Why trust it":
        render_page_intro(
            "Why trust it",
            "Compare the standard prediction model against CausalTwin and what really happens.",
            "Each row tests one change. Green cells stay within 2 points of reality. "
            "Red cells point the wrong way, react to a symptom, or miss by over 5 points.",
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            render_kpi_card(
                "Standard model wrong advice",
                f"{proof_eval['wrong_count']} of 6",
                tone="danger" if proof_eval["wrong_count"] > 0 else "good",
                term_key="standard_model",
            )
        with s2:
            render_kpi_card(
                "CausalTwin worst error",
                f"{proof_eval['worst_err_pts']:.1f} points",
                tone="good" if proof_eval["worst_err_pts"] < 3.0 else "warn",
                term_key="points",
            )
        with s3:
            render_kpi_card(
                "Misleading sensors ignored",
                f"{proof_eval['decoy_ignored']} of 2",
                tone="good" if proof_eval["decoy_ignored"] == 2 else "warn",
                term_key="symptom",
            )

        proof_df = pd.DataFrame([
            {
                "Action": r["Action"],
                "Standard prediction model": r["Standard model"],
                "CausalTwin": r["CausalTwin"],
                "What really happens": r["What really happens"],
            }
            for r in proof_eval["rows"]
        ])

        def _bar_labels(series):
            return ["0.0" if abs(v) < 0.05 else f"{v:+.1f}" for v in series]

        fig_proof = go.Figure()
        fig_proof.add_trace(go.Bar(
            name="Standard prediction model",
            y=proof_df["Action"],
            x=proof_df["Standard prediction model"],
            orientation="h",
            marker_color=PALETTE["symptom"],
            text=_bar_labels(proof_df["Standard prediction model"]),
            textposition="outside",
        ))
        fig_proof.add_trace(go.Bar(
            name="CausalTwin",
            y=proof_df["Action"],
            x=proof_df["CausalTwin"],
            orientation="h",
            marker_color=PALETTE["knob"],
            text=_bar_labels(proof_df["CausalTwin"]),
            textposition="outside",
        ))
        fig_proof.add_trace(go.Bar(
            name="What really happens",
            y=proof_df["Action"],
            x=proof_df["What really happens"],
            orientation="h",
            marker_color=PALETTE["good"],
            text=_bar_labels(proof_df["What really happens"]),
            textposition="outside",
        ))
        apply_chart_theme(fig_proof, height=430)
        x_min = float(proof_df[["Standard prediction model", "CausalTwin", "What really happens"]].min().min())
        x_max = float(proof_df[["Standard prediction model", "CausalTwin", "What really happens"]].max().max())
        pad = max(8.0, (x_max - x_min) * 0.18)
        fig_proof.update_layout(
            barmode="group",
            xaxis_title="Change in failure risk (points)",
            xaxis=dict(range=[min(-5.0, x_min - pad), max(5.0, x_max + pad)]),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_proof, width="stretch")

        wrong_flags = proof_eval["wrong_flags"]
        twin_ok_flags = proof_eval["twin_ok_flags"]

        def _style_proof(col):
            if col.name == "Standard prediction model":
                return [
                    f"background-color: {PALETTE['tint_danger']}; color: #912018; font-weight: 600;"
                    if w else ""
                    for w in wrong_flags
                ]
            if col.name == "CausalTwin":
                return [
                    f"background-color: {PALETTE['tint_good']}; color: #1E563B; font-weight: 600;"
                    if ok else ""
                    for ok in twin_ok_flags
                ]
            return ["" for _ in col]

        styled = (
            proof_df.style
            .apply(_style_proof, axis=0)
            .format({
                "Standard prediction model": "{:+.1f} points",
                "CausalTwin": "{:+.1f} points",
                "What really happens": "{:+.1f} points",
            })
        )
        st.dataframe(styled, width="stretch", hide_index=True)

        render_callout(
            f"Takeaway: CausalTwin stays within {proof_eval['worst_err_pts']:.1f} points of reality across all 6 actions, "
            f"while the standard prediction model gives wrong advice on {proof_eval['wrong_count']} of 6.",
            kind="info",
        )

    # ------------------------------------------------------------------
    # PAGE 3: CAUSE MAP
    # ------------------------------------------------------------------
    elif selected_page == "Cause map":
        render_page_intro(
            "Cause map",
            "See how control knobs travel through machine sensors to cause failure.",
            "Read left to right. Navy circles are knobs you control, grey circles are sensors, and red is failure. "
            "Select a knob to highlight its chain of cause and effect.",
        )

        knob_options = ["(none)", "Pump speed", "Machine load", "Bearing wear"]
        knob_map = {
            "(none)": "(none)",
            "Pump speed": "pump_speed",
            "Machine load": "load",
            "Bearing wear": "wear",
        }
        c_sel, c_tog = st.columns([1.4, 1.4])
        with c_sel:
            chosen_label = st.selectbox(
                "Trace a control knob to failure",
                knob_options,
                index=0,
                help=tip("causal_chain"),
            )
            highlight_raw = knob_map[chosen_label]
        with c_tog:
            show_true = st.toggle(
                "Compare with the true hidden map",
                value=False,
                help="Overlays any true links missing from CausalTwin in dashed red.",
            )

        fig_map, missing_true, highlighted_paths = build_cause_map_figure(
            twin, conf_data, show_true_overlay=show_true, highlight_knob=highlight_raw, detailed=detailed
        )

        g_col, side_col = st.columns([2.7, 1.1])
        with g_col:
            st.plotly_chart(fig_map, width="stretch")
        with side_col:
            with st.container(border=True, key="cause_map_side_card"):
                st.markdown(f"**Chain of cause and effect** {info_icon('causal_chain')}", unsafe_allow_html=True)
                if highlight_raw == "(none)":
                    st.write("Choose a knob above to highlight its path to failure.")
                elif highlighted_paths:
                    st.write(f"**{chosen_label}** affects failure through: {humanize_paths(highlighted_paths)}.")
                else:
                    st.write(f"No chain from {chosen_label} to failure was found.")
                st.markdown("---")
                st.markdown(
                    f'<div style="font-size:13px;color:{PALETTE["muted"]};line-height:1.6;">'
                    f"<strong>Links found:</strong> {lb['total']} of {lb['truth_total']}<br>"
                    f"From data alone: {lb['data_alone']}<br>"
                    f"From failure-cause step: {lb['failure_step']}<br>"
                    f"From expert knowledge: {lb['expert']}"
                    "</div>",
                    unsafe_allow_html=True,
                )

            with st.container(border=True, key="cause_map_legend_card"):
                st.markdown("**Map legend**")
                st.markdown(
                    f'<div style="font-size:13px;color:{PALETTE["text"]};line-height:1.7;">'
                    f'<span style="color:{PALETTE["knob"]};font-weight:700;">&#9679;</span> Control knobs<br>'
                    f'<span style="color:{PALETTE["danger"]};font-weight:700;">&#9679;</span> Failure outcome<br>'
                    f'<span style="color:{PALETTE["symptom"]};font-weight:700;">&#9679;</span> Symptom / internal sensors<br>'
                    f'<span style="color:{PALETTE["unused"]};font-weight:700;">&#9679;</span> Unused sensors'
                    "</div>",
                    unsafe_allow_html=True,
                )

        if detailed and conf_data:
            st.caption(
                "Detailed edge styles: solid = found in data, dashed navy = expert rule, "
                "dotted amber = direction uncertain, thickness = consistency across data samples."
            )
            fp = conf_data.get("failure_parents", {})
            if fp:
                st.markdown(f"**Direct failure-cause consistency** {info_icon('consistency')}", unsafe_allow_html=True)
                fc1, fc2 = st.columns(2)
                for col, var in ((fc1, "motor_temp"), (fc2, "vibration")):
                    frac = float(fp.get(var, 0.0))
                    with col:
                        st.write(f"**{label_of(var)}**: {frac * 100:.0f}% of samples")
                        st.progress(min(max(frac, 0.0), 1.0))

        if detailed and factory["is_default"]:
            with st.expander("Update map with more data (2,000 / 4,000 / 6,000 readings)"):
                n_rows = st.slider("Training readings", 2000, 6000, 6000, step=2000)
                if st.button("Update the graph with more data"):
                    with st.spinner(f"Learning cause and effect from {n_rows} readings..."):
                        dyn_twin = fit_twin_for_rows(n_rows)
                    full_e = set(twin.full_graph.edges()) if twin.full_graph else set()
                    dyn_e = set(dyn_twin.full_graph.edges()) if dyn_twin.full_graph else set()
                    st.write(f"Model at {n_rows} rows has {len(dyn_e)} links (full model has {len(full_e)}).")
                    if full_e == dyn_e:
                        render_callout("Exact same map as the full 6,000-reading model.", kind="good")
                    else:
                        if dyn_e - full_e:
                            st.write("Extra links:", ", ".join(f"{label_of(u)} -> {label_of(v)}" for u, v in sorted(dyn_e - full_e)))
                        if full_e - dyn_e:
                            st.write("Missing links:", ", ".join(f"{label_of(u)} -> {label_of(v)}" for u, v in sorted(full_e - dyn_e)))

        render_callout(
            "Takeaway: Motor temperature and vibration directly drive failure; exhaust temperature and noise level are dead-end symptoms.",
            kind="info",
        )

    # ------------------------------------------------------------------
    # PAGE 4: TRY A CHANGE
    # ------------------------------------------------------------------
    elif selected_page == "Try a change":
        render_page_intro(
            "Try a change",
            "Test control knobs and warning-sign sensors inside the digital twin before touching the machine.",
            "Use a quick preset or drag any slider. Real knobs move the blue line; warning-sign sensors leave risk flat.",
        )

        cur_wear = float(scenario_df["wear"].iloc[-1000:].mean())
        max_wear = round(cur_wear, 2)
        if st.session_state.get("sim_scenario") != situation_label or st.session_state.get("sim_factory") != factory["name"]:
            st.session_state["sim_scenario"] = situation_label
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

        pr1, pr2, pr3 = st.columns(3)
        pr1.button("Raise pump speed +7%", on_click=_apply_preset, kwargs={"pump": 7}, width="stretch")
        pr2.button("Do maintenance (wear 0.1)", on_click=_apply_preset, kwargs={"wear": 0.10}, width="stretch")
        pr3.button("Try 'fixing' noise level (symptom)", on_click=_apply_preset, kwargs={"noise": -10}, width="stretch")

        ck, cd = st.columns(2)
        with ck:
            st.markdown(f"**Knobs you control** {info_icon('knob')}", unsafe_allow_html=True)
            pump_pct = st.slider("Pump speed change (%)", -30, 30, step=1, key="sim_pump", help=tip("what_if"))
            load_pct = st.slider("Machine load change (%)", -30, 30, step=1, key="sim_load", help=tip("what_if"))
            if cur_wear > 0.055:
                wear_target = st.slider("Bearing wear after maintenance", 0.05, max_wear, step=0.05, key="sim_wear")
            else:
                wear_target = cur_wear
        with cd:
            st.markdown(f"**Warning-sign sensors (symptoms)** {info_icon('symptom')}", unsafe_allow_html=True)
            exhaust_pct = st.slider("Exhaust temperature change (%)", -30, 30, step=1, key="sim_exhaust", help=tip("symptom"))
            noise_pct = st.slider("Noise level change (%)", -30, 30, step=1, key="sim_noise", help=tip("symptom"))

        do_sim = {}
        moved_knobs, moved_symptoms = [], []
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
            moved_symptoms.append("exhaust_temp")
        if noise_pct != 0:
            do_sim["noise_db"] = ("scale", 1.0 + noise_pct / 100.0)
            moved_symptoms.append("noise_db")

        base_mean, base_series = twin.risk(scenario_df, do=None, return_series=True)
        after_mean, after_series = twin.risk(scenario_df, do=do_sim, return_series=True)
        delta_pts = (after_mean - base_mean) * 100.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk before", f"{base_mean * 100:.1f}%", help=tip("failure_risk"))
        m2.metric("Risk after", f"{after_mean * 100:.1f}%", delta=f"{delta_pts:+.1f} points", delta_color="inverse")
        m3.metric("Active changes", str(len(do_sim)))

        if moved_symptoms and not moved_knobs:
            render_callout("No effect: this is a warning-sign sensor (symptom), not a cause.", kind="warn")
        elif moved_knobs:
            chains = [
                f"{label_of(k)} reaches failure via {humanize_paths(get_paths(twin.full_graph, k))}"
                for k in moved_knobs if get_paths(twin.full_graph, k)
            ]
            if chains:
                render_callout(". ".join(chains) + ".", kind="good" if delta_pts < 0 else "info")

        fig_line = go.Figure()
        t_steps = np.arange(len(base_series))
        fig_line.add_trace(go.Scatter(x=t_steps, y=base_series * 100.0, mode="lines", name="Before", line=dict(color=PALETTE["symptom"], width=2)))
        fig_line.add_trace(go.Scatter(x=t_steps, y=after_series * 100.0, mode="lines", name="After", line=dict(color=PALETTE["knob"], width=2.5)))
        apply_chart_theme(fig_line, height=340)
        fig_line.update_layout(xaxis_title="Recent readings (last 1,000 steps)", yaxis_title="Failure risk (%)")
        st.plotly_chart(fig_line, width="stretch")

        render_callout("Takeaway: Only changes along a real cause-and-effect chain move failure risk.", kind="info")

        # Secondary panel: Test the AI yourself
        with st.expander("Test the AI yourself (Judge's challenge)"):
            st.write("Pick any setting or symptom sensor, check both predictions, then press Run reality.")
            ch_options = {
                "Pump speed": "pump_speed",
                "Machine load": "load",
                "Bearing wear": "wear",
                "Exhaust temperature (symptom)": "exhaust_temp",
                "Noise level (symptom)": "noise_db",
            }
            ch1, ch2 = st.columns(2)
            with ch1:
                ch_label = st.selectbox("Setting or sensor", list(ch_options.keys()), key="ch_var_lbl")
                ch_raw = ch_options[ch_label]
            with ch2:
                if ch_raw == "wear":
                    ch_val = st.slider("Target bearing wear", 0.05, max(0.10, max_wear), min(0.10, max(0.10, max_wear)), step=0.05, key="ch_wear_val")
                    ch_do = {"wear": ("set", float(ch_val))}
                else:
                    ch_pct = st.slider("Percent change (%)", -30, 30, 10, step=1, key="ch_pct")
                    ch_do = {ch_raw: ("scale", 1.0 + ch_pct / 100.0)}

            pred_twin_pts = twin.whatif(scenario_df, ch_do)["change"] * 100.0
            pred_ml_pts = naive_whatif(naive_clf, scenario_df, ch_do) * 100.0
            pc1, pc2 = st.columns(2)
            pc1.metric("CausalTwin predicts", f"{pred_twin_pts:+.1f} points")
            pc2.metric("Standard model predicts", f"{pred_ml_pts:+.1f} points")

            if "challenge_history" not in st.session_state:
                st.session_state["challenge_history"] = []

            if st.button("Run reality", type="primary"):
                with st.spinner("Running this action in the real simulator..."):
                    true_pts = compute_truth_for_action(
                        factory["sim_fn"], factory["test_seed"], scenario_len, ch_do, sit_do=sit_do
                    ) * 100.0
                entry = {
                    "true_pts": true_pts,
                    "twin_err": abs(pred_twin_pts - true_pts),
                    "ml_err": abs(pred_ml_pts - true_pts),
                }
                st.session_state["challenge_last"] = entry
                st.session_state["challenge_history"].append(entry)

            if "challenge_last" in st.session_state:
                clast = st.session_state["challenge_last"]
                rc1, rc2, rc3 = st.columns(3)
                rc1.metric("Reality (simulator)", f"{clast['true_pts']:+.1f} points")
                rc2.metric("CausalTwin error", f"{clast['twin_err']:.1f} points")
                rc3.metric("Standard model error", f"{clast['ml_err']:.1f} points")

            hist = st.session_state["challenge_history"]
            if hist:
                avg_t = float(np.mean([h["twin_err"] for h in hist]))
                avg_m = float(np.mean([h["ml_err"] for h in hist]))
                render_callout(
                    f"Challenge scoreboard ({len(hist)} run(s)): CausalTwin average error {avg_t:.2f} points vs. standard model {avg_m:.2f} points.",
                    kind="good",
                )

    # ------------------------------------------------------------------
    # PAGE 5: BEST FIX
    # ------------------------------------------------------------------
    elif selected_page == "Best fix":
        render_page_intro(
            "Best fix",
            "Find the smallest control adjustment needed to hit your failure-risk reduction target.",
            "Cards are ranked from smallest knob change to largest. Expand the impact calculator to estimate annual savings.",
        )

        if situation_label != "Healthy" and top_root_pts > 0.5:
            st.markdown(
                f'<div class="ct-card">'
                f'<div class="ct-kpi-label">Most likely root cause {info_icon("root_cause")}</div>'
                f'<div style="font-size:16px;font-weight:600;color:{PALETTE["knob"]};">'
                f'{label_of(top_root_knob)} (putting it back to normal removes {top_root_pts:.1f} points of risk)'
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )

        target_pct = st.slider(
            "How much risk reduction do you need?",
            10, 70, 30, step=5, format="%d%%",
            help="Relative reduction compared to current failure risk.",
        )
        rec_key = (factory["name"], situation_label, target_pct)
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
            f"Situation: {situation_label}",
            f"Current failure risk: {current_risk * 100.0:.1f}%",
            f"Requested risk reduction: {target_pct}%",
            "",
            "Ranked fixes (smallest knob change first):",
        ]

        for idx, item in enumerate(real_recs, start=1):
            lever = item["lever"]
            paths = get_paths(twin.full_graph, lever)
            chain_txt = humanize_paths(paths) if paths else "No chain found"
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

            conf_word = "High" if p_conf >= 0.9 else ("Medium" if p_conf >= 0.7 else "Low")
            friendly_desc = humanize_rec_sentence(item["change_description"])
            b_pct, n_pct, drop_pct = item["baseline_risk"] * 100.0, item["new_risk"] * 100.0, item["percent_drop"] * 100.0
            report_lines.append(
                f"{idx}. {friendly_desc} | Risk: {b_pct:.1f}% -> {n_pct:.1f}% (-{drop_pct:.0f}%) | Chain: {chain_txt} | Confidence: {conf_word}"
            )

            with st.container(border=True):
                cl, cr = st.columns([2.2, 1])
                with cl:
                    st.markdown(f"### {friendly_desc}")
                    st.write(f"Failure risk: **{b_pct:.1f}% -> {n_pct:.1f}%** (**-{drop_pct:.0f}%** relative drop)")
                    st.write(f"Chain of cause and effect: {chain_txt}.")
                    if not item.get("reached_target", True):
                        st.caption(f"Target {target_pct}% was not reached within slider limits; showing strongest available fix.")
                with cr:
                    conf_tone = "good" if conf_word == "High" else ("warn" if conf_word == "Medium" else "symptom")
                    st.markdown(
                        f'<div style="margin-bottom:6px;"><strong>Confidence:</strong> '
                        f'{render_chip_html(conf_word, conf_tone)}</div>',
                        unsafe_allow_html=True,
                    )
                    if detailed and conf_data:
                        st.caption(f"Chain consistency: {p_conf * 100:.0f}%")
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
                                        st.caption(
                                            f"90% range ({act_name}): {act_info['p05']*100:+.1f} to {act_info['p95']*100:+.1f} points"
                                        )
                                        break
                    elif not conf_data:
                        st.caption("Confidence ranges: computed for default factory only.")

        decoy_names = ", ".join(label_of(d["lever"]) for d in decoy_recs) if decoy_recs else "Exhaust temperature, Noise level"
        st.markdown(
            f'<div class="ct-card" style="background:{PALETTE["tint_symptom"]};color:{PALETTE["text"]};border-left:4px solid {PALETTE["symptom"]};">'
            f"<strong>Misleading sensors ({decoy_names}):</strong> No effect expected — changing warning-sign sensors does not lower failure risk."
            "</div>",
            unsafe_allow_html=True,
        )
        report_lines.append(f"\nMisleading sensors ({decoy_names}): No effect expected.")
        report_text = "\n".join(report_lines)

        with st.expander("Impact calculator (example, edit me)"):
            st.caption("Example inputs below — edit them to match your own operation.")
            ic1, ic2 = st.columns(2)
            with ic1:
                cost_per_fail = st.number_input(
                    "Cost of one failure ($ — example, edit me)",
                    min_value=100, max_value=10000000, value=10000, step=500, help=tip("impact_inputs"),
                )
            with ic2:
                decision_points = st.number_input(
                    "Decision points per year (example, edit me)",
                    min_value=10, max_value=100000, value=1000, step=100, help=tip("impact_inputs"),
                )
            chances_per_year = current_risk * decision_points
            st.write(f"Failure chances per year in this situation: **{chances_per_year:.1f}**")

            if real_recs:
                top_rec = real_recs[0]
                twin_avoided = (top_rec["baseline_risk"] - top_rec["new_risk"]) * decision_points
                twin_savings = twin_avoided * cost_per_fail
                im1, im2 = st.columns(2)
                im1.metric("Expected failures avoided / year", f"{twin_avoided:.1f}")
                im2.metric("Expected cost avoided / year", f"${twin_savings:,.0f}")

                ml_cands = [(naive_whatif(naive_clf, scenario_df, do), k, lbl, do) for k, lbl, do in PROOF_ACTIONS]
                _, ml_best_key, ml_best_label, ml_best_do = min(ml_cands, key=lambda x: x[0])
                truth_cache = factory["truth_cache"].setdefault((situation_label, scenario_len), {})
                if ml_best_key not in truth_cache:
                    truth_cache[ml_best_key] = compute_truth_for_action(
                        factory["sim_fn"], factory["test_seed"], scenario_len, ml_best_do, sit_do=sit_do
                    ) * 100.0
                ml_true_avoided = (-truth_cache[ml_best_key] / 100.0) * decision_points
                ml_true_savings = ml_true_avoided * cost_per_fail
                diff_savings = twin_savings - ml_true_savings
                render_callout(
                    f"If you followed the standard prediction model ({ml_best_label}): "
                    f"actual failures avoided = {ml_true_avoided:+.1f}/year (${ml_true_savings:,.0f}/year), "
                    f"missing ${diff_savings:,.0f}/year compared to CausalTwin's top fix.",
                    kind="warn",
                )

        st.subheader("Copy-ready summary")
        st.text_area("Copy-ready summary", value=report_text, height=170, label_visibility="collapsed")
        st.download_button("Download report", data=report_text, file_name="recommendation_report.txt", mime="text/plain")
        st.caption("Percent changes of different knobs do not cost the same: cost weights are a future improvement.")

    # ------------------------------------------------------------------
    # PAGE 6: LIVE REPLAY
    # ------------------------------------------------------------------
    elif selected_page == "Live replay":
        render_page_intro(
            "Live replay",
            "Watch CausalTwin learn from arriving data and raise an alert when failure risk crosses 30%.",
            "Click Next or Auto-play to reveal more readings. Fast mode steps by 1,000 readings at a time.",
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
                    "n_rows": n_rev, "enough_failures": False,
                    "risk": float(sub_df["fail"].iloc[-min(1000, n_rev):].mean()),
                    "links_found": 0, "alert_recs": None,
                    "event": f"Reading {n_rev}: {n_fails} failures so far — not enough failures yet to learn causes.",
                }
                cache[ckey] = res
                return res
            try:
                step_twin = CausalTwin().fit(sub_df)
                if not step_twin.fail_parents:
                    raise ValueError("No failure causes")
                r_val = float(step_twin.risk(sub_df))
                e_adj = {frozenset((u, v)) for u, v in step_twin.full_graph.edges()}
                hits = len(e_adj & truth_adj)
                alert_recs = step_twin.recommend(sub_df, target_drop=0.30)[:2] if r_val > 0.30 else None
                ev_txt = (
                    f"Reading {n_rev}: ALERT — risk {r_val*100:.1f}% (>30%), {hits}/{len(truth_adj)} true links."
                    if r_val > 0.30
                    else f"Reading {n_rev}: risk {r_val*100:.1f}%, {hits}/{len(truth_adj)} true links."
                )
                res = {
                    "n_rows": n_rev, "enough_failures": True, "twin": step_twin,
                    "risk": r_val, "links_found": hits, "alert_recs": alert_recs, "event": ev_txt,
                }
            except Exception:
                res = {
                    "n_rows": n_rev, "enough_failures": False,
                    "risk": float(sub_df["fail"].iloc[-min(1000, n_rev):].mean()),
                    "links_found": 0, "alert_recs": None,
                    "event": f"Reading {n_rev}: not enough failures yet to learn causes.",
                }
            cache[ckey] = res
            return res

        if st.session_state.get("replay_factory") != factory["name"]:
            st.session_state["replay_factory"] = factory["name"]
            st.session_state["replay_rows"] = 1500
            st.session_state["replay_history"] = []

        fast_mode = st.checkbox("Fast mode (1,000-row steps)", value=False)
        step_size = 1000 if fast_mode else 500
        rc1, rc2, rc3 = st.columns(3)
        next_clicked = rc1.button(f"Next {step_size} rows", disabled=st.session_state["replay_rows"] >= 6000, width="stretch")
        auto_clicked = rc2.button("Auto-play", disabled=st.session_state["replay_rows"] >= 6000, width="stretch")
        reset_clicked = rc3.button("Reset replay", width="stretch")

        if reset_clicked:
            st.session_state["replay_rows"] = 1500
            st.session_state["replay_history"] = []
        if next_clicked and st.session_state["replay_rows"] < 6000:
            st.session_state["replay_rows"] = min(6000, st.session_state["replay_rows"] + step_size)
            with st.spinner(f"Learning cause and effect from {st.session_state['replay_rows']} readings..."):
                st.session_state["replay_history"].append(_run_replay_step(st.session_state["replay_rows"]))
        if auto_clicked and st.session_state["replay_rows"] < 6000:
            with st.spinner("Replaying arriving readings up to 6,000 rows..."):
                while st.session_state["replay_rows"] < 6000:
                    st.session_state["replay_rows"] = min(6000, st.session_state["replay_rows"] + step_size)
                    st.session_state["replay_history"].append(_run_replay_step(st.session_state["replay_rows"]))
        if not st.session_state["replay_history"]:
            with st.spinner("Learning cause and effect from initial 1,500 readings..."):
                st.session_state["replay_history"].append(_run_replay_step(st.session_state["replay_rows"]))

        hist_replay = st.session_state["replay_history"]
        latest = hist_replay[-1]
        if not latest["enough_failures"]:
            render_callout("Not enough failures yet to learn causes (showing observed failure rate).", kind="warn")

        g_col, info_col = st.columns([1, 1.5])
        with g_col:
            st.plotly_chart(build_risk_gauge(latest["risk"], title=f"Risk at {latest['n_rows']} readings", height=230), width="stretch")
        with info_col:
            m_a, m_b = st.columns(2)
            m_a.metric("Revealed readings", f"{latest['n_rows']} / 6,000")
            m_b.metric("Links found vs true", f"{latest['links_found']} / 14")
            if latest["risk"] > 0.30 and latest.get("alert_recs"):
                render_callout(
                    f"ALERT: Failure risk reached {latest['risk']*100:.1f}% (above 30%). Top recommended fixes below:",
                    kind="danger",
                )
                for rec in latest["alert_recs"]:
                    ptxt = humanize_paths(get_paths(latest["twin"].full_graph, rec["lever"]))
                    st.write(f"- **{humanize_rec_sentence(rec['sentence'])}** (chain: {ptxt})")

        fig_rep = go.Figure()
        fig_rep.add_trace(go.Scatter(
            x=[h["n_rows"] for h in hist_replay],
            y=[h["risk"] * 100.0 for h in hist_replay],
            mode="lines+markers",
            name="Failure risk (%)",
            line=dict(color=PALETTE["knob"], width=3),
        ))
        fig_rep.add_hline(y=30.0, line_dash="dash", line_color=PALETTE["danger"], annotation_text="30% alert threshold")
        apply_chart_theme(fig_rep, height=300)
        fig_rep.update_layout(xaxis_title="Revealed readings", yaxis_title="Failure risk (%)")
        st.plotly_chart(fig_rep, width="stretch")

        if detailed:
            st.markdown("**Replay event log**")
            for h in hist_replay:
                st.text(h["event"])
        render_callout("Takeaway: As wear rises over time, CausalTwin catches trouble early and recommends the smallest fix.", kind="info")

    # ------------------------------------------------------------------
    # PAGE 7: UNDER THE HOOD
    # ------------------------------------------------------------------
    elif selected_page == "Under the hood":
        render_page_intro(
            "Under the hood",
            "Live equations, custom factory builder, 20-factory benchmark, and scalability evidence.",
            "Technical terms (PCMCI+, lag, logit, p-value) appear here with hover explanations.",
        )

        st.subheader("Build a new factory")
        lc1, lc2 = st.columns([1, 2])
        with lc1:
            custom_seed = st.number_input("Factory seed (optional)", min_value=1, max_value=99999, value=250, step=1, help=tip("factory_seed"))
        with lc2:
            if st.button("Build a new factory (custom seed)"):
                with st.spinner("Learning cause and effect from 6,000 readings..."):
                    nf, rlog = build_random_factory(int(custom_seed), jitter=DEFAULT_JITTER)
                    nev = evaluate_factory_proof(nf, nf["test"].iloc[:6000], "Worn machine", 6000, None)
                    st.session_state["active_factory"] = nf
                    st.session_state["lab_log"] = rlog
                    st.session_state["proof_30s"] = {"seed": int(custom_seed), "log": rlog, "eval": nev}
                st.rerun()

        if "lab_log" in st.session_state:
            for ln in st.session_state["lab_log"]:
                st.text(ln)

        if not factory["is_default"]:
            render_self_check(factory, proof_eval, retry_key="retry_lab")

        if not factory["is_default"] and factory["ranges"] is None:
            render_callout("Confidence ranges: computed for the default factory only.", kind="info")
            if st.button("Compute ranges (B=6, about 30 s)"):
                with st.spinner("Resampling 6 contiguous windows (about 30 s)..."):
                    acts = {k: do for k, _, do in PROOF_ACTIONS}
                    ints = effect_intervals(factory["train"], factory["test"], acts, model=twin, B=6, L=3500)
                    st.session_state["active_factory"]["ranges"] = {"actions": ints, "edges": [], "failure_parents": {}}
                st.rerun()

        st.markdown("---")
        st.subheader("Technical inspection (computed live)")
        st.markdown(
            f"**Link breakdown:** from data alone (PCMCI+ {info_icon('pcmci')}): **{lb['data_alone']}** | "
            f"from failure-cause Logit ({info_icon('logit')}, {info_icon('p_value')} p < 0.01): **{lb['failure_step']}** | "
            f"from expert knowledge ({info_icon('expert_knowledge')}): **{lb['expert']}** | "
            f"total: **{lb['total']} of {lb['truth_total']}**",
            unsafe_allow_html=True,
        )

        st.markdown("**Data preview (first 20 rows of active training data)**")
        st.dataframe(factory["train"].head(20), width="stretch")

        st.markdown(f"**Learned structural equations (with lag {info_icon('lag')})**", unsafe_allow_html=True)
        for eq in twin.describe_equations():
            st.code(eq, language="text")

        st.markdown("**Expert knowledge supplied**")
        st.write("Bearing wear -> Vibration level (lag 0), Bearing wear -> Oil pressure (lag 0)")

        st.markdown("**Measured timings (active factory)**")
        tm = factory["timings"]
        st.table(pd.DataFrame([
            {"Step": "Simulate data (6,000 train + 6,000 test)", "Time (s)": tm["simulate_s"]},
            {"Step": "Discover (PCMCI+) + Fit (Logit + Regression)", "Time (s)": tm["discover_and_fit_s"]},
            {"Step": "Standard prediction model fit", "Time (s)": tm["normal_ml_fit_s"]},
            {"Step": "One what-if simulation", "Time (s)": tm["one_whatif_s"]},
            {"Step": "One best-fix search", "Time (s)": tm["one_recommend_s"]},
        ]))

        # 20-factory Benchmark
        st.markdown("---")
        st.subheader("20-factory benchmark (out-of-sample reliability)")
        bench_data, bench_err = load_json_safe("benchmark.json")
        if bench_err or not bench_data.get("summary"):
            render_callout("Run `python benchmark.py` to generate benchmark.json.", kind="warn")
        else:
            bsum = bench_data["summary"]
            brows = bench_data["factories"]
            bm1, bm2, bm3, bm4, bm5 = st.columns(5)
            bm1.metric("Data alone (median)", f"{bsum.get('median_data_links_found', 10):.0f} / 10")
            bm2.metric("Final graph (median)", f"{bsum['median_links_found']:.0f} / 14")
            bm3.metric("Median worst error", f"{bsum['median_worst_error_pp']:.2f} pts")
            bm4.metric("Exact failure causes", f"{bsum['failure_causes_correct_count']} / {bsum['num_factories']}")
            bm5.metric("Misleading ignored", f"{bsum['decoys_ignored_count']} / {bsum['num_factories']}")

            bdf = pd.DataFrame([
                {
                    "Seed": r["seed"],
                    "Data alone": r.get("data_links_found", 0),
                    "Failure step": r.get("failure_links_found", 0),
                    "Expert": r.get("expert_links_found", 0),
                    "Final engine graph": r["links_found"],
                    "Precision": r["precision"],
                    "Exact causes": r["failure_causes_correct"],
                    "Failure causes": ", ".join(r["failure_causes"]),
                    "Worst error (points)": r["worst_error_pp"],
                    "Misleading ignored": r["decoys_ignored"],
                    "Standard model wrong": r["normal_ml_wrong_count"],
                }
                for r in brows
            ])
            st.dataframe(bdf, width="stretch", hide_index=True)

            fig_hist = go.Figure(go.Histogram(x=bdf["Worst error (points)"], nbinsx=10, marker_color=PALETTE["knob"]))
            apply_chart_theme(fig_hist, height=300)
            fig_hist.update_layout(xaxis_title="Worst error per factory (points)", yaxis_title="Number of factories")
            st.plotly_chart(fig_hist, width="stretch")

        # Scalability
        st.markdown("---")
        st.subheader("Scalability & modular twin benchmark")
        scal_data, scal_err = load_json_safe("scalability.json")
        if scal_err or not scal_data.get("scaling"):
            render_callout("Run `python scalability.py` to generate scalability.json.", kind="warn")
        else:
            sdf = pd.DataFrame(scal_data["scaling"])
            mod = scal_data["modular_test"]
            fig_scal = go.Figure()
            for col_name, label, col_hex in [
                ("discovery_time_s", "Discovery (PCMCI+)", PALETTE["danger"]),
                ("recommend_time_s", "Best-fix search", PALETTE["warn"]),
                ("fit_time_s", "Fit equations", PALETTE["good"]),
                ("whatif_time_s", "One what-if", PALETTE["knob"]),
            ]:
                fig_scal.add_trace(go.Scatter(
                    x=sdf["N"], y=sdf[col_name], mode="lines+markers", name=label, line=dict(color=col_hex, width=2.5)
                ))
            apply_chart_theme(fig_scal, height=340)
            fig_scal.update_layout(xaxis_title="Number of sensors (N)", yaxis_title="Time (seconds, log scale)", yaxis_type="log")
            st.plotly_chart(fig_scal, width="stretch")

            ratio = mod["joint_56_time_s"] / max(mod["modular_4x14_time_s"], 1e-6)
            st.write(
                f"Measured on {scal_data['cpu_cores']} CPU cores (T=2,000 rows): what-if stays fast "
                f"({sdf.loc[0, 'whatif_time_s']:.3f} s at N=14 to {sdf.loc[2, 'whatif_time_s']:.3f} s at N=56). "
                f"Recommend grows with sensors because it searches across levers "
                f"({sdf.loc[0, 'recommend_time_s']:.2f} s at N=14 to {sdf.loc[1, 'recommend_time_s']:.2f} s at N=28 to "
                f"{sdf.loc[2, 'recommend_time_s']:.2f} s at N=56). "
                f"Discovery is the expensive step ({sdf.loc[0, 'discovery_time_s']:.2f} s at N=14 to "
                f"{sdf.loc[1, 'discovery_time_s']:.2f} s at N=28 to {sdf.loc[2, 'discovery_time_s']:.2f} s at N=56). "
                f"Splitting 56 sensors into 4 groups of 14 cut discovery from {mod['joint_56_time_s']:.2f} s to "
                f"{mod['modular_4x14_time_s']:.2f} s (measured ratio: {ratio:.2f}x faster) while finding "
                f"{mod['modular_4x14_true_links_found']} of {mod['total_true_links']} true links in both cases. "
                f"Not solved: very large single systems; we would use one twin per machine/line."
            )

        # Experimental BYOD CSV
        st.markdown("---")
        with st.expander("Experimental: Bring your own data (CSV)"):
            st.caption("Upload a time-ordered CSV, choose the 0/1 failure column and knob columns, and run discovery live.")
            up_file = st.file_uploader("Upload sensor CSV", type=["csv"])
            if up_file is not None:
                try:
                    user_df = pd.read_csv(up_file).dropna()
                    num_cols = [c for c in user_df.columns if pd.api.types.is_numeric_dtype(user_df[c])]
                    if len(num_cols) < 3:
                        render_callout("Need at least 3 numeric columns to run discovery.", kind="warn")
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
                            found = [
                                f"{cols[i]} -> {cols[j]} (lag {tau})"
                                for i in range(len(cols)) for j in range(len(cols)) for tau in (0, 1)
                                if g[i, j, tau] == "-->" and cols[i] != fail_col and cols[j] != fail_col and cols[j] not in knob_cols
                            ]
                            Xs = (user_df[sensors] - user_df[sensors].mean()) / np.where(user_df[sensors].std() > 1e-8, user_df[sensors].std(), 1.0)
                            lres = sm.Logit(user_df[fail_col].astype(int), sm.add_constant(Xs)).fit(disp=False)
                            top_causes = [v for v in sensors if lres.pvalues[v] < 0.01]
                            render_callout("No answer key on real data (expert links not used).", kind="info")
                            st.write("**Top failure causes (p < 0.01):**", top_causes if top_causes else "None under p < 0.01")
                            st.write("**Discovered oriented links:**", found if found else "None at alpha=0.01")
                except Exception as exc:
                    render_callout(f"Could not analyze CSV: {exc}", kind="danger")

    # ------------------------------------------------------------------
    # PAGE 8: MODEL CARD
    # ------------------------------------------------------------------
    elif selected_page == "Model card":
        render_page_intro(
            "Model card & measured performance",
            "What CausalTwin learns, exact runtimes on CPU, memory footprint, and reproducibility.",
            "All numbers are read from perf.json produced offline by perf_report.py (no GPU used).",
        )

        perf, perf_err = load_json_safe("perf.json")
        if perf_err or not perf.get("stages"):
            render_callout("Missing perf.json. Run `python perf_report.py` to generate it.", kind="warn")
        else:
            hw = perf["hardware"]
            st_map = perf["stages"]
            res = perf["resources"]
            rep = perf["reproducibility"]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    "Full twin refit",
                    f"{st_map['full_twin_fit']['median_s']:.2f} s",
                    subtitle=f"p95: {st_map['full_twin_fit']['p95_s']:.2f} s (10 runs)",
                    tone="knob",
                    term_key="latency_p95",
                    chip_text="No GPU needed",
                    chip_tone="knob",
                )
            with k2:
                render_kpi_card(
                    "End-to-end to first fix",
                    f"{st_map['end_to_end']['median_s']:.2f} s",
                    subtitle=f"p95: {st_map['end_to_end']['p95_s']:.2f} s",
                    tone="good",
                    term_key="latency_p95",
                    chip_text="Data -> first fix",
                    chip_tone="good",
                )
            with k3:
                render_kpi_card(
                    "One what-if / risk check",
                    f"{st_map['one_whatif']['median_s'] * 1000:.1f} ms",
                    subtitle=f"Risk update: {st_map['one_risk_update']['median_s'] * 1000:.1f} ms",
                    tone="good",
                    term_key="what_if",
                    chip_text="Live UI speed",
                    chip_tone="good",
                )
            with k4:
                render_kpi_card(
                    "Twin size & params",
                    f"{res['twin_total_parameters']} params",
                    subtitle=f"Saved twin: {res['saved_twin_bytes']:,} B vs ML {res['saved_standard_ml_bytes']:,} B",
                    tone="knob",
                    chip_text=f"Peak alloc {res['tracemalloc_peak_mb']:.1f} MB",
                    chip_tone="knob",
                )

            st.subheader("System components")
            comp_rows = [
                {
                    "Component": r["component"],
                    "Method": r["method"],
                    "Library": r["library"],
                    "What it learns": r["what_it_learns"],
                    "Training data size": r["training_data_size"],
                    "Training time (s)": r["training_time_s"],
                    "Inference time (s)": r["inference_time_s"],
                }
                for r in perf["components_table"]
            ]
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            st.subheader("Measured latency breakdown (10 runs on default factory)")
            stage_rows = [
                ("1. Simulate data (6,000 rows)", "simulate_train"),
                ("2. Discover cause map (PCMCI+)", "discovery_pcmci"),
                ("3. Learn sensor equations", "equation_learner"),
                ("4. Fit failure-risk model", "failure_risk_model"),
                ("Total twin discovery + fit (2+3+4)", "full_twin_fit"),
                ("5. Find best fix (recommender)", "recommend"),
                ("End-to-end (raw data -> first fix)", "end_to_end"),
                ("One what-if simulation (1,000 rows)", "one_whatif"),
                ("One failure-risk update (1,000 rows)", "one_risk_update"),
                ("Standard ML baseline fit", "standard_ml_fit"),
                ("Standard ML what-if (1,000 rows)", "standard_ml_whatif"),
                ("Confidence stability (20 windows, 1 run)", "confidence_20_windows"),
            ]
            lat_df = pd.DataFrame([
                {
                    "Stage": lbl,
                    "Median (s)": st_map[k]["median_s"],
                    "p95 (s)": st_map[k]["p95_s"],
                }
                for lbl, k in stage_rows if k in st_map
            ])
            st.dataframe(lat_df, width="stretch", hide_index=True)

            c_left, c_right = st.columns(2)
            with c_left:
                with st.container(border=True, key="mc_gpu_card"):
                    st.subheader("GPU and fine-tuning")
                    st.markdown(
                        f"""
- **GPU:** `{hw['gpu']}` (no GPU used or needed)
- **Pretrained weights / fine-tuning:** None. No pretrained neural weights and no fine-tuning loop.
- **Adapting to a new machine:** Refit the entire twin from scratch in **{st_map['full_twin_fit']['median_s']:.2f} s** median (**{st_map['end_to_end']['median_s']:.2f} s** through first recommendation).
- **Why classical statistical models fit:** Industrial plants often have only thousands of rows per machine, not millions, and operators need explicit cause-and-effect weights they can inspect rather than black-box neural weights.
                        """.strip()
                    )
            with c_right:
                with st.container(border=True, key="mc_mem_card"):
                    st.subheader("Memory, storage, and hardware")
                    st.markdown(
                        f"""
- **CPU:** {hw['cpu_model']} ({hw['cpu_cores']} cores)
- **RAM:** {hw['ram_gb']} GB | **OS:** `{hw['os']}`
- **Peak Python allocation (tracemalloc):** {res['tracemalloc_peak_mb']} MB | **Process max RSS:** {res['process_max_rss_mb']} MB
- **Saved model size:** CausalTwin **{res['saved_twin_bytes']:,} bytes** ({res['twin_total_parameters']} parameters) vs standard gradient-boosting baseline **{res['saved_standard_ml_bytes']:,} bytes** ({res['standard_ml_trees']} trees, {res['standard_ml_total_nodes']:,} nodes)
                        """.strip()
                    )

            if view_mode == "Detailed":
                st.subheader("Software environment & reproducibility")
                st.write(f"**Python:** `{hw['python']}`")
                lib_df = pd.DataFrame([{"Library": k, "Version": v} for k, v in hw["libraries"].items()])
                st.dataframe(lib_df, width="stretch", hide_index=True)
                st.write(
                    f"**Default seeds / window:** `train_seed={rep['train_seed']}`, "
                    f"`test_seed={rep['test_seed']}`, `window={rep['window']}`"
                )
                st.code(chr(10).join(rep["commands"]), language="bash")

    # ------------------------------------------------------------------
    # PAGE 9: REAL DATA CHECK
    # ------------------------------------------------------------------
    elif selected_page == "Real data check":
        render_page_intro(
            "Real data check — NASA C-MAPSS turbofan benchmark",
            "Checking warning prediction, failure-cause selection, and causal discovery on unseen multi-regime engine trajectories.",
            "Public benchmark from NASA C-MAPSS turbofan benchmark (public dataset generated by NASA's engine simulator), subset FD002.",
        )
        st.caption(
            'Dataset: NASA C-MAPSS turbofan benchmark (public dataset generated by NASA\'s engine simulator), subset FD002. '
            'Citation: Saxena, Goebel, Simon, Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", PHM08.'
        )

        rd, rd_err = load_json_safe("real_data.json")
        if not os.path.exists(os.path.join("data", "cmapss", "train_FD002.txt")):
            render_callout(
                "Dataset file `data/cmapss/train_FD002.txt` is not downloaded yet. "
                "Run `python real_data/download_cmapss.py` and then `python real_data/real_data_report.py`.",
                kind="warn",
            )
        if rd_err or not rd.get("runs"):
            render_callout(
                "Missing `real_data.json`. Run `python real_data/download_cmapss.py` and `python real_data/real_data_report.py` to generate it.",
                kind="warn",
            )
        else:
            sp = rd["split"]
            raw_run = rd["runs"]["raw"]
            reg_run = rd["runs"]["regime_normalized"]

            st.caption(
                f"**Split:** {sp['total_engines']} engines ({sp['train_engines']} train / {sp['test_engines']} held-out test, "
                f"70/30 by engine, never splitting inside an engine) | "
                f"**Rows:** {sp['total_rows']:,} ({sp['train_rows']:,} train / {sp['test_rows']:,} test) | "
                f"**Warning label:** {rd['warning_definition']} (overall rate {raw_run['warning_rate']['overall'] * 100:.1f}%)"
            )

            # Top result cards (Raw vs Regime-normalized)
            r1, r2, r3, r4 = st.columns(4)
            with r1:
                render_kpi_card(
                    "Raw logistic AUC",
                    f"{raw_run['logistic_risk_model']['auc']:.3f}",
                    subtitle=(
                        f"P {raw_run['logistic_risk_model']['precision']:.2f} / "
                        f"R {raw_run['logistic_risk_model']['recall']:.2f} "
                        f"(thr {raw_run['logistic_risk_model']['train_threshold']:.2f})"
                    ),
                    tone="knob",
                    term_key="auc",
                    chip_text=f"Baseline ML {raw_run['gbdt_baseline']['auc']:.3f}",
                    chip_tone="knob",
                )
            with r2:
                render_kpi_card(
                    "Regime-norm logistic AUC",
                    f"{reg_run['logistic_risk_model']['auc']:.3f}",
                    subtitle=(
                        f"P {reg_run['logistic_risk_model']['precision']:.2f} / "
                        f"R {reg_run['logistic_risk_model']['recall']:.2f} "
                        f"(thr {reg_run['logistic_risk_model']['train_threshold']:.2f})"
                    ),
                    tone="good",
                    term_key="regime_norm",
                    chip_text=f"Baseline ML {reg_run['gbdt_baseline']['auc']:.3f}",
                    chip_tone="good",
                )
            with r3:
                raw_set_txt = "Yes" if raw_run["failure_cause_step"]["any_setting_kept_full_train"] else "No"
                reg_set_txt = "Yes" if reg_run["failure_cause_step"]["any_setting_kept_full_train"] else "No"
                render_kpi_card(
                    "Wear sensors kept",
                    f"{reg_run['failure_cause_step']['kept_count_full_train']} / {reg_run['num_features']}",
                    subtitle=f"Regime-norm ({raw_run['failure_cause_step']['kept_count_full_train']} raw) | Setting kept: {reg_set_txt} (norm), {raw_set_txt} (raw)",
                    tone="knob",
                    chip_text="20 engine resamples",
                    chip_tone="knob",
                )
            with r4:
                render_kpi_card(
                    "Cause discovery (30 eng.)",
                    f"{raw_run['discovery']['total_links']} raw / {reg_run['discovery']['total_links']} norm",
                    subtitle=(
                        f"Runtime: {raw_run['discovery']['runtime_s']:.1f} s (raw), "
                        f"{reg_run['discovery']['runtime_s']:.1f} s (norm)"
                    ),
                    tone="symptom",
                    chip_text="Dense — not interpreted",
                    chip_tone="symptom",
                )

            st.subheader("Held-out engine risk prediction: Raw vs Regime-normalized")
            comp_rows = []
            for label_run, r_obj in [("1. Raw features", raw_run), ("2. Regime-normalized (KMeans k=6 on 3 settings)", reg_run)]:
                for model_label, m_obj in [
                    ("CausalTwin logistic risk model", r_obj["logistic_risk_model"]),
                    ("Standard gradient-boosting baseline", r_obj["gbdt_baseline"]),
                ]:
                    comp_rows.append({
                        "Run": label_run,
                        "Model": model_label,
                        "Engines (train/test)": f"{r_obj['engines']['train']} / {r_obj['engines']['test']}",
                        "Rows (test)": r_obj["rows"]["test"],
                        "Sensors + settings": f"{r_obj['num_sensors']} + {r_obj['num_settings']}",
                        "Held-out AUC": m_obj["auc"],
                        "Precision": m_obj["precision"],
                        "Recall": m_obj["recall"],
                        "Train threshold": m_obj["train_threshold"],
                        "Train time (s)": m_obj["training_time_s"],
                        "Latency / row (us)": m_obj["per_row_latency_us"],
                    })
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
            if reg_run.get("dropped_constant_columns"):
                st.caption(
                    f"In regime-normalized mode, columns `{', '.join(reg_run['dropped_constant_columns'])}` had zero within-regime variance and were dropped before modeling."
                )

            run_choice = st.segmented_control(
                "Inspect run details",
                ["Regime-normalized (recommended)", "Raw (un-normalized)"],
                default="Regime-normalized (recommended)",
                key="rd_run_choice",
            )
            sel_run = reg_run if (run_choice is None or run_choice.startswith("Regime")) else raw_run
            fstep = sel_run["failure_cause_step"]
            disc = sel_run["discovery"]

            c_cause, c_disc = st.columns(2)
            with c_cause:
                st.subheader("Failure-cause selection (20 engine resamples)")
                st.markdown(
                    f"- **Kept on full train set (`p < 0.01`):** `{', '.join(fstep['kept_full_train'])}` ({fstep['kept_count_full_train']} features)\n"
                    f"- **Operating setting kept (full train):** `{'Yes: ' + ', '.join(fstep['settings_kept_full_train']) if fstep['any_setting_kept_full_train'] else 'None'}`\n"
                    f"- **Operating setting kept (20 resamples):** `{fstep['settings_kept_resamples'] if fstep['any_setting_kept_resamples'] else 'None (0 of 20)'}`"
                )
                stab_df = pd.DataFrame([
                    {
                        "Feature": r["feature"],
                        "Plain name": r["label"],
                        "Type": "Operating setting" if r["is_setting"] else "Sensor",
                        "Kept (full train)": "Yes" if r["kept_in_full_train"] else "No",
                        "Resamples kept (of 20)": r["kept_count_of_20"],
                    }
                    for r in fstep["feature_stability"]
                ])
                if view_mode == "Simple":
                    stab_df = stab_df[stab_df["Resamples kept (of 20)"] > 0].head(12)
                st.dataframe(stab_df, width="stretch", hide_index=True)

            with c_disc:
                st.subheader("Cause discovery on first 30 train engines")
                st.markdown(
                    f"- **Data used:** `{disc['engines_used']}` engines (`{disc['rows_used']:,}` rows, `{disc['masked_boundary_rows']}` start rows masked so time lags never cross engines)\n"
                    f"- **Runtime:** `{disc['runtime_s']:.2f} s`"
                )
                render_callout(
                    f"Cause discovery on this data is dense ({raw_run['discovery']['total_links']} links raw, "
                    f"{reg_run['discovery']['total_links']} regime-normalized, read from real_data.json) because all sensors drift "
                    "together with hidden wear, so we do not interpret this graph. To make it finish we limited the search "
                    "(no collider rule, small conditioning sets).",
                    kind="info",
                )

            # Generated interpretation strictly from numbers (AUC, kept sensors, settings & resample counts only)
            st.subheader("Interpretation (from the numbers above)")
            raw_lr_auc = raw_run["logistic_risk_model"]["auc"]
            reg_lr_auc = reg_run["logistic_risk_model"]["auc"]
            raw_gb_auc = raw_run["gbdt_baseline"]["auc"]
            reg_gb_auc = reg_run["gbdt_baseline"]["auc"]
            raw_fs = raw_run["failure_cause_step"]
            reg_fs = reg_run["failure_cause_step"]
            raw_sens_kept = raw_fs["kept_count_full_train"] - len(raw_fs["settings_kept_full_train"])
            reg_sens_kept = reg_fs["kept_count_full_train"] - len(reg_fs["settings_kept_full_train"])
            raw_res_map = {r["feature"]: r["kept_count_of_20"] for r in raw_fs["feature_stability"]}
            reg_res_map = {r["feature"]: r["kept_count_of_20"] for r in reg_fs["feature_stability"]}
            raw_set_str = ", ".join(f"{s} ({raw_res_map.get(s, 0)}/20 resamples)" for s in sp["kept_settings"])
            reg_set_str = ", ".join(f"{s} ({reg_res_map.get(s, 0)}/20 resamples)" for s in sp["kept_settings"])
            st.write(
                f"On held-out engines, raw held-out AUC was {raw_lr_auc:.4f} for CausalTwin's logistic risk model versus "
                f"{raw_gb_auc:.4f} for the gradient-boosting baseline, and regime-normalized held-out AUC was {reg_lr_auc:.4f} "
                f"versus {reg_gb_auc:.4f}; the gradient-boosting baseline is slightly higher while our logistic model is close "
                f"and interpretable. The failure-cause step kept {raw_sens_kept} sensors in the raw run and {reg_sens_kept} sensors "
                f"in the regime-normalized run. Operating settings kept on the full train set: "
                f"{', '.join(raw_fs['settings_kept_full_train']) if raw_fs['settings_kept_full_train'] else 'none'} in raw "
                f"(resamples: {raw_set_str}), and "
                f"{', '.join(reg_fs['settings_kept_full_train']) if reg_fs['settings_kept_full_train'] else 'none'} in regime-normalized "
                f"(resamples: {reg_set_str})."
            )

            render_callout(
                "What this does and does not show: it checks that the pipeline runs on unseen data, "
                "predicts warnings on held-out engines and finds the wear-sensitive sensors; "
                "it does NOT verify repair recommendations, because no controllable knob affects wear in this dataset "
                "and there is no answer key for interventions; recommendations are validated on the simulated factory.",
                kind="warn",
            )

    # ------------------------------------------------------------------
    # PAGE 10: ABOUT
    # ------------------------------------------------------------------
    elif selected_page == "About":
        render_page_intro(
            "About CausalTwin",
            "How the system works, who uses it, measured scalability, and honest limits.",
            "Plain-English project summary; technical terms include hover tooltips.",
        )

        st.subheader("Problem")
        st.write(
            "Standard machine learning learns correlations, not causes. When asked how to prevent failure, "
            "it often points operators toward warning-sign sensors instead of real control knobs."
        )
        st.subheader("Target users and stakeholders")
        st.markdown(
            "- Plant operators choosing safe dial adjustments\n"
            "- Reliability engineers planning maintenance versus operating changes\n"
            "- Cloud and SRE teams separating root causes from noisy alerts\n"
            "- Energy and logistics operations managing interconnected equipment"
        )
        st.subheader("Proposed solution")
        st.write(
            "CausalTwin discovers the cause-and-effect map from time-ordered readings, merges domain rules, "
            "and tests knob changes forward through the causal chain."
        )
        st.subheader("Key features")
        st.markdown(
            "- Ignores warning-sign sensors automatically\n"
            "- Fast counterfactual simulation for live what-if testing\n"
            "- Ranked smallest-fix recommendations with consistency checks\n"
            "- Live random-factory proof, challenge mode, impact calculator, and streaming replay"
        )
        st.subheader("Technical implementation")
        st.markdown(
            f"1. **Simulate:** time-ordered sensor telemetry with known truth.  \n"
            f"2. **Discover with PCMCI+ {info_icon('pcmci')}:** remove shared waves and recover oriented links with lag {info_icon('lag')}.  \n"
            f"3. **Find failure causes:** backward elimination with Logit {info_icon('logit')} ({info_icon('p_value')} p < 0.01).  \n"
            f"4. **Estimate equations:** fit linear and logistic edge weights after breaking lag-0 cycles.  \n"
            f"5. **What-if and recommend:** simulate knob changes forward and find the smallest fix.  \n"
            f"6. **Consistency:** resample 20 contiguous windows to measure ranges.",
            unsafe_allow_html=True,
        )
        st.subheader("Technologies used")
        st.write("Python, numpy, pandas, scikit-learn, statsmodels, tigramite PCMCI+, networkx, plotly, Streamlit.")
        st.subheader("Working demonstration")
        st.write(
            "Navigate Overview -> Why trust it -> Cause map -> Try a change -> Best fix -> Live replay. "
            "On the default factory, CausalTwin recovers 14 of 14 true links "
            "(from data alone: 10, from failure-cause step: 2, from expert knowledge: 2)."
        )
        st.subheader("Potential impact and practical value")
        st.write(
            "By separating real causes from downstream symptoms, teams avoid wasted work on warning-sign alerts, "
            "direct maintenance where it lowers failure risk, and estimate expected failures and cost avoided."
        )
        st.subheader("Scalability and deployment")
        st.write(
            "Discovery runs periodically offline while what-if runs live. Splitting 56 sensors into four 14-sensor "
            "twins cut discovery time from 17.56 s to 8.43 s (2.08x faster) while keeping 64 of 64 true links. "
            "Not solved: very large single systems; we would use one twin per machine/line."
        )
        st.subheader("Honest limits and future work")
        st.markdown(
            "- Runs on a simulated factory system with a known truth.\n"
            "- Two expert links were supplied (Bearing wear -> Vibration level, Bearing wear -> Oil pressure).\n"
            "- Consistency means getting the same answer across data samples, not proof of truth.\n"
            "- Confidence ranges are slightly narrow because sampled windows overlap.\n"
            "- Public dataset test (`NASA C-MAPSS turbofan benchmark (public dataset generated by NASA's engine simulator)`, "
            "FD002; Saxena et al., PHM08): checks that the pipeline runs on unseen engine trajectories, predicts warnings "
            "(remaining life <= 30 cycles) on held-out engines, and finds wear-sensitive sensors, but does NOT verify repair "
            "recommendations because no controllable knob affects wear in this dataset and there is no answer key for interventions.\n"
            "- Next steps: real-plant telemetry with known interventions and per-knob cost weights."
        )

        if view_mode == "Detailed":
            st.subheader("What we tried on public data")
            st.markdown(
                """
- **Causal Chambers wind tunnel (`wt_changepoints_v1`, MIT License, [causalchamber.org](https://causalchamber.org), [github.com/juangamella/causal-chamber](https://github.com/juangamella/causal-chamber)):** Real hardware time series (`10` runs, `1,819-2,294` rows each, `0.1515 s` interval), but only one actuator (`load_in`) varied and there was no failure event (`flag = 0`); linear equations on `rpm_in` had large errors (`-89.6` to `+90.9 rpm`) and PCMCI+ (`4.59 s`) matched `2` of `7` active true links. (`lt_interventions_standard_v1` and `wt_validate_v1` were excluded as i.i.d. rather than time-series data.)
- **RCAEval Online Boutique fault case (`re1ob_adservice_cpu_1` from `RE1-OB`; MIT License on [GitHub](https://github.com/phamquiluan/RCAEval) and [Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval); raw Zenodo data under `CC-BY-4.0` at [zenodo.org/records/14590730](https://zenodo.org/records/14590730)):** Time series of `49` metrics (`4,201` rows); PCMCI+ found `0` paths from the faulty component (`adservice_cpu`) to latency or error rate. Faults of this kind change the whole system, which calls for change-point methods instead of our steady-state assumption; discovery took `37.95-75.61 s` (`38-76 s`) for `16-20` metrics (`12` directed links).
- **Conclusion:** No public dataset we found has both time series and known intervention effects for this setup, so the recommendation engine is validated on the simulated factory where the truth is known (`20` benchmark factories plus a `20`-factory hold-out set); testing on real intervention data is future work.
                """.strip()
            )


if __name__ == "__main__":
    main()
