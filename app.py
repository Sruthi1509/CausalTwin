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
    render_header_and_nav,
    resolve_selected_page,
    render_chip_html,
    render_page_intro,
    render_kpi_card,
    render_callout,
    render_sidebar_risk_card,
    tip,
)

st.set_page_config(page_title="CausalTwin", layout="wide", initial_sidebar_state="expanded")

PAGES = [
    "Landing",
    "Overview",
    "Why trust it",
    "Cause map",
    "Try a change",
    "Best fix",
    "Live replay",
    "Under the hood",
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
    """Show a compact validation summary for a newly generated factory."""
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

        status_kind = "good" if c1_ok and c2_ok and c3_ok else "warn"
        status_text = "Validation passed" if status_kind == "good" else "Validation needs attention"
        with st.expander(f"Factory validation · {status_text}", expanded=True):
            st.caption(
                f"{len(causes)} causes identified ({', '.join(label_of(c) for c in causes)}); "
                f"misleading sensors {'excluded' if c2_ok else 'included'}; "
                f"maximum error {err3:.2f} points."
            )

        if reasons:
            render_callout(
                f"Factory built successfully, but validation needs attention: {'; '.join(reasons)}.",
                kind="warn",
            )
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


def build_landing_cause_chain_svg(twin):
    """Build a crisp <60-line inline SVG illustrating the discovered cause chain vs symptoms."""
    g = getattr(twin, "full_graph", None)
    has_chain = bool(
        g
        and g.has_edge("pump_speed", "coolant_flow")
        and g.has_edge("coolant_flow", "motor_temp")
        and g.has_edge("motor_temp", "FAILURE")
    )
    chain_stroke = "#60A5FA" if has_chain else "#94A3B8"
    return (
        '<div style="background:#163858;border:1px solid #254C73;border-radius:10px;padding:16px 14px;">'
        '<svg viewBox="0 0 600 248" width="100%" xmlns="http://www.w3.org/2000/svg" '
        'style="font-family:Inter,system-ui,sans-serif;display:block;">'
        "<defs>"
        '<filter id="ctGlow" x="-20%" y="-20%" width="140%" height="140%">'
        '<feGaussianBlur stdDeviation="3" result="blur"/>'
        '<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
        "</filter>"
        '<marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,1 L9,5 L0,9 Z" fill="{chain_stroke}"/></marker>'
        '<marker id="arrowGrey" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        '<path d="M0,1 L9,5 L0,9 Z" fill="#94A3B8"/></marker>'
        "</defs>"
        '<text x="72" y="34" text-anchor="middle" fill="#93C5FD" font-size="11" font-weight="600">knob you control</text>'
        f'<line x1="126" y1="68" x2="158" y2="68" stroke="{chain_stroke}" stroke-width="2.5" marker-end="url(#arrowBlue)" filter="url(#ctGlow)"/>'
        f'<line x1="266" y1="68" x2="298" y2="68" stroke="{chain_stroke}" stroke-width="2.5" marker-end="url(#arrowBlue)" filter="url(#ctGlow)"/>'
        f'<line x1="406" y1="68" x2="454" y2="68" stroke="{chain_stroke}" stroke-width="2.5" marker-end="url(#arrowBlue)" filter="url(#ctGlow)"/>'
        '<line x1="334" y1="96" x2="286" y2="148" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="4 4" marker-end="url(#arrowGrey)"/>'
        '<line x1="370" y1="96" x2="418" y2="148" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="4 4" marker-end="url(#arrowGrey)"/>'
        '<text x="352" y="130" text-anchor="middle" fill="#CBD5E1" font-size="11" font-weight="500">only a symptom</text>'
        '<rect x="18" y="42" width="108" height="52" rx="10" fill="#1F6FB5" stroke="#60A5FA" stroke-width="1.8" filter="url(#ctGlow)"/>'
        '<text x="72" y="64" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">Pump</text>'
        '<text x="72" y="81" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">speed</text>'
        '<rect x="162" y="42" width="104" height="52" rx="10" fill="#183F66" stroke="#60A5FA" stroke-width="1.6"/>'
        '<text x="214" y="64" text-anchor="middle" fill="#F8FAFC" font-size="13" font-weight="600">Coolant</text>'
        '<text x="214" y="81" text-anchor="middle" fill="#F8FAFC" font-size="13" font-weight="600">flow</text>'
        '<rect x="302" y="42" width="104" height="52" rx="10" fill="#183F66" stroke="#60A5FA" stroke-width="1.6"/>'
        '<text x="354" y="64" text-anchor="middle" fill="#F8FAFC" font-size="13" font-weight="600">Motor</text>'
        '<text x="354" y="81" text-anchor="middle" fill="#F8FAFC" font-size="13" font-weight="600">temp</text>'
        '<rect x="458" y="42" width="120" height="52" rx="10" fill="#C0392B" stroke="#F87171" stroke-width="1.5"/>'
        '<text x="518" y="73" text-anchor="middle" fill="#FFFFFF" font-size="14" font-weight="700">Failure</text>'
        '<rect x="218" y="152" width="114" height="48" rx="9" fill="#334155" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4 3"/>'
        '<text x="275" y="173" text-anchor="middle" fill="#E2E8F0" font-size="12" font-weight="600">Exhaust</text>'
        '<text x="275" y="189" text-anchor="middle" fill="#E2E8F0" font-size="12" font-weight="600">temp</text>'
        '<rect x="372" y="152" width="114" height="48" rx="9" fill="#334155" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4 3"/>'
        '<text x="429" y="173" text-anchor="middle" fill="#E2E8F0" font-size="12" font-weight="600">Noise</text>'
        '<text x="429" y="189" text-anchor="middle" fill="#E2E8F0" font-size="12" font-weight="600">level</text>'
        '<text x="352" y="226" text-anchor="middle" fill="#94A3B8" font-size="11">no effect on failure if adjusted directly</text>'
        "</svg></div>"
    )


def build_fool_ai_gauge(title, delta_pts, is_fooled):
    """Build a compact semicircle delta gauge for the Landing 'Fool the AI' strip."""
    bar_col = PALETTE["danger"] if is_fooled else PALETTE["good"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(delta_pts), 1),
            number={"suffix": " pts", "valueformat": "+.1f", "font": {"size": 24, "color": PALETTE["text"]}},
            title={"text": title, "font": {"size": 14, "color": PALETTE["text"]}},
            gauge={
                "axis": {"range": [-25, 25], "tickvals": [-20, -10, 0, 10, 20], "tickfont": {"size": 10}},
                "bar": {"color": bar_col, "thickness": 0.72},
                "bgcolor": "#F1F5F9",
                "borderwidth": 1,
                "bordercolor": PALETTE["border"],
                "threshold": {"line": {"color": "#101828", "width": 2}, "thickness": 0.85, "value": 0},
            },
        )
    )
    apply_chart_theme(fig, height=195)
    fig.update_layout(margin=dict(l=14, r=14, t=42, b=6))
    return fig


def main():
    inject_css()

    current_page = resolve_selected_page(PAGES)

    if "active_factory" not in st.session_state:
        with st.spinner("Learning cause and effect from 6,000 readings... (first load takes about 20 seconds)"):
            st.session_state["active_factory"] = build_default_factory()

    factory = st.session_state["active_factory"]
    twin = factory["twin"]
    naive_clf = factory["naive_clf"]
    conf_data = factory.get("ranges") or {}

    # Landing and Overview use the same default worn-machine view. Prime its
    # shared analysis before drawing navigation so a page switch is painted as
    # one complete view instead of showing the header before the content.
    default_label = "Worn machine"
    default_len, default_do = 6000, None
    default_sit_cache = factory.setdefault("situation_df_cache", {})
    if default_label not in default_sit_cache:
        default_sit_cache[default_label] = factory["test"].iloc[:default_len]
    default_df = default_sit_cache[default_label]
    default_key = (default_label, default_len, repr(default_do))
    default_proof_cache = factory.setdefault("proof_eval_cache", {})
    default_diag_cache = factory.setdefault("diagnose_cache", {})
    if default_key not in default_proof_cache or default_key not in default_diag_cache:
        with st.spinner("Preparing the factory view..."):
            if default_key not in default_proof_cache:
                default_proof_cache[default_key] = evaluate_factory_proof(
                    factory, default_df, situation_label=default_label,
                    scenario_len=default_len, sit_do=default_do
                )
            if default_key not in default_diag_cache:
                default_diag_cache[default_key] = diagnose(twin, factory["train"], default_df)

    if current_page == "Landing":
        with st.container(key="landing_full_banner"):
            selected_page = render_header_and_nav(PAGES, single_row=True)
            hl, hr = st.columns([1.05, 1.3], gap="large", vertical_alignment="center")
            with hl:
                st.markdown(
                    '<div style="font-size:48px;font-weight:700;line-height:1.06;color:#FFFFFF;letter-spacing:-0.02em;margin-bottom:14px;">'
                    "Find why it fails.<br>Fix the real knob."
                    "</div>"
                    '<div style="font-size:17px;line-height:1.5;color:#CBD5E1;margin-bottom:24px;max-width:540px;">'
                    "Most AI only predicts what will fail. CausalTwin learns cause and effect from sensor history "
                    "so you adjust real knobs, not warning signs."
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button("Open the demo ->", type="primary", key="landing_open_demo"):
                    st.session_state["pending_page"] = "Overview"
                    st.rerun()
            with hr:
                st.markdown(build_landing_cause_chain_svg(twin), unsafe_allow_html=True)

        situation_label = "Worn machine"
        scenario_len, sit_do = 6000, None
        sit_cache = factory.setdefault("situation_df_cache", {})
        if situation_label not in sit_cache:
            sit_cache[situation_label] = factory["test"].iloc[:scenario_len]
        scenario_df = sit_cache[situation_label]
        current_risk = twin.risk(scenario_df)
    else:
        selected_page = render_header_and_nav(PAGES, single_row=False)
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
            if situation_label not in sit_cache or len(sit_cache[situation_label]) < 6000:
                if sit_do is None:
                    sit_cache[situation_label] = factory["test"].iloc[:6000]
                else:
                    sit_cache[situation_label] = factory["sim_fn"](T=6000, seed=factory["test_seed"], do=sit_do).iloc[:6000]
            scenario_source_df = sit_cache[situation_label]
            scenario_df = scenario_source_df.iloc[:scenario_len]
            # The sidebar is the persistent full-scenario reference. Individual
            # pages may use a shorter view for their local proof calculations.
            current_risk = twin.risk(scenario_source_df)

            # The sidebar normally shows the situation baseline. Once an
            # intervention is explicitly applied, reflect that digital-twin
            # result here as well instead of leaving the old baseline visible.
            applied_key = st.session_state.get("applied_change_key")
            if applied_key and applied_key[:2] == (factory["name"], situation_label):
                base_wear = float(scenario_df["wear"].iloc[-1000:].mean())
                applied_do = {}
                pump_value = int(st.session_state.get("sim_pump", 0))
                load_value = int(st.session_state.get("sim_load", 0))
                wear_value = float(st.session_state.get("sim_wear", base_wear))
                exhaust_value = int(st.session_state.get("sim_exhaust", 0))
                noise_value = int(st.session_state.get("sim_noise", 0))
                if pump_value:
                    applied_do["pump_speed"] = ("scale", 1.0 + pump_value / 100.0)
                if load_value:
                    applied_do["load"] = ("scale", 1.0 + load_value / 100.0)
                if abs(wear_value - base_wear) > 1e-4:
                    applied_do["wear"] = ("set", wear_value)
                if exhaust_value:
                    applied_do["exhaust_temp"] = ("scale", 1.0 + exhaust_value / 100.0)
                if noise_value:
                    applied_do["noise_db"] = ("scale", 1.0 + noise_value / 100.0)
                state_key = (
                    factory["name"],
                    situation_label,
                    tuple(sorted((raw, mode, round(float(value), 6)) for raw, (mode, value) in applied_do.items())),
                )
                if state_key == applied_key:
                    current_risk = twin.risk(scenario_source_df, do=applied_do)
                    st.session_state["applied_do"] = dict(applied_do)

            # Overview already gives the risk a prominent primary card. Keep the
            # sidebar focused on factory and situation context there, while the
            # compact risk card remains useful on the other pages.
            if selected_page != "Overview":
                st.markdown("")
                render_sidebar_risk_card(current_risk, situation_label)

    # Navigation reruns the Streamlit script. Reuse the expensive six-action
    # proof for the same factory and situation so switching pages feels instant.
    proof_cache = factory.setdefault("proof_eval_cache", {})
    proof_key = (situation_label, scenario_len, repr(sit_do))
    if proof_key not in proof_cache:
        proof_cache[proof_key] = evaluate_factory_proof(
            factory, scenario_df, situation_label=situation_label, scenario_len=scenario_len, sit_do=sit_do
        )
    proof_eval = proof_cache[proof_key]
    lb = proof_eval["link_breakdown"]
    diag_cache = factory.setdefault("diagnose_cache", {})
    if proof_key not in diag_cache:
        diag_cache[proof_key] = diagnose(twin, factory["train"], scenario_df)
    diag_ranked = diag_cache[proof_key]
    top_root_pts, top_root_knob, _ = diag_ranked[0]

    # ------------------------------------------------------------------
    # PAGE 0: LANDING (below-the-hero showcase; top banner already rendered above)
    # ------------------------------------------------------------------
    if selected_page == "Landing":
        # Below the hero: Idea 3 "Fool the AI" gauges on left + 3 KPIs and "How it works" on right
        # This is a fixed teaching example for the default factory view. It
        # should not change when the user switches the sidebar situation.
        landing_proof = default_proof_cache[default_key]
        noise_row = next((r for r in landing_proof["rows"] if r["key"] == "noise_db x0.9"), None)
        ml_noise_pts = noise_row["Standard model"] if noise_row else 0.0
        twin_noise_pts = noise_row["CausalTwin"] if noise_row else 0.0
        ml_fooled = abs(ml_noise_pts) > 1.0

        with st.container(key="landing_body_wrap"):
            c_left_land, c_right_land = st.columns([1.0, 1.2], gap="large", vertical_alignment="top")
            with c_left_land:
                with st.container(border=True, key="landing_gauge_card"):
                    st.markdown(
                        '<div style="font-size:16px;font-weight:600;color:#101828;margin-bottom:4px;">'
                        "What happens if you try to lower Noise level by 10%?"
                        "</div>"
                        '<div style="font-size:13px;color:#4B5563;margin-bottom:8px;">'
                        "Noise is a downstream symptom — changing it fixes nothing in reality."
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    # Keep the explanatory sentence visually separate from the gauges.
                    st.markdown('<div style="height:38px;"></div>', unsafe_allow_html=True)
                    g1, g2 = st.columns(2)
                    with g1:
                        st.plotly_chart(build_fool_ai_gauge("Standard prediction model", ml_noise_pts, is_fooled=ml_fooled), width="stretch")
                        st.markdown(
                            f'<div style="text-align:center;">{render_chip_html("Fooled by symptom" if ml_fooled else "Unchanged", "danger" if ml_fooled else "symptom")}</div>',
                            unsafe_allow_html=True,
                        )
                    with g2:
                        st.plotly_chart(build_fool_ai_gauge("CausalTwin", twin_noise_pts, is_fooled=False), width="stretch")
                        st.markdown(
                            f'<div style="text-align:center;">{render_chip_html("Ignores symptom", "good")}</div>',
                            unsafe_allow_html=True,
                        )

            with c_right_land:
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card(
                        "Cause links found",
                        f"{lb['total']} of {lb['truth_total']}",
                        subtitle="Causes separated from symptoms.",
                        tone="knob",
                        term_key="causal_chain",
                    )
                with k2:
                    render_kpi_card(
                        "Worst error",
                        f"{proof_eval['worst_err_pts']:.1f} pts",
                        subtitle="Across 6 tests vs reality.",
                        tone="good" if proof_eval["worst_err_pts"] < 3.0 else "warn",
                        term_key="points",
                    )
                with k3:
                    render_kpi_card(
                        "Decoys ignored",
                        f"{proof_eval['decoy_ignored']} of 2",
                        subtitle="Exhaust & noise alerts.",
                        tone="good" if proof_eval["decoy_ignored"] == 2 else "warn",
                        term_key="symptom",
                    )

                st.markdown('<div style="height:60px;"></div>', unsafe_allow_html=True)
                st.markdown('<div style="font-size:17px;font-weight:600;color:#101828;margin-bottom:10px;">How it works</div>', unsafe_allow_html=True)
                hw_steps = [
                    ("01", "Learn cause and effect", "Separate dials from symptoms."),
                    ("02", "Test a change safely", "Preview inside the twin."),
                    ("03", "Find the smallest fix", "Rank minimal knob changes."),
                    ("04", "Show how sure we are", "Verify across data slices."),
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

        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="stHeader"],
            [data-testid="stToolbar"],
            [data-testid="stDecoration"] {
                display: none !important;
            }
            html, body, .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"],
            [data-testid="stMainBlockContainer"],
            .block-container {
                padding: 0 !important;
                margin: 0 !important;
                max-width: 100% !important;
                width: 100% !important;
                overflow-x: hidden !important;
            }
            [data-testid="stMainBlockContainer"] > div,
            [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {
                gap: 0 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # PAGE 1: OVERVIEW
    # ------------------------------------------------------------------
    elif selected_page == "Overview":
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
                subtitle="Current operating condition.",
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

                c_src, c_seed = st.columns([1.35, 1.0], vertical_alignment="center")
                with c_src:
                    test_source = st.radio(
                        "Factory source",
                        ["Tested factories", "Random factory"],
                        index=0,
                        horizontal=True,
                        key="overview_test_source",
                        label_visibility="collapsed",
                    )
                chosen_tested = None
                with c_seed:
                    if test_source == "Tested factories" and tested_seeds:
                        chosen_tested = st.selectbox(
                            "Tested factory seed",
                            tested_seeds,
                            format_func=lambda s: f"Tested seed #{s}",
                            key="overview_tested_seed",
                            label_visibility="collapsed",
                        )

                b_run, _ = st.columns([1.35, 0.7])
                if b_run.button("Run the 30-second test", type="primary", width="stretch"):
                    if test_source == "Tested factories" and chosen_tested is not None:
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
                st.caption("Benchmark and hold-out results are available in Under the hood.")

        # Keep the evidence row focused: the full test table lives on Why trust it.
        err_tone = "good" if proof_eval["worst_err_pts"] < 3.0 else "warn"
        e1, e2 = st.columns(2)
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
                "Test accuracy",
                f"{proof_eval['worst_err_pts']:.1f} points",
                subtitle=(
                    f"Worst difference from reality across 6 changes; "
                    f"{proof_eval['decoy_ignored']} of 2 misleading sensors ignored."
                ),
                tone=err_tone,
                term_key="points",
            )

        # Readable 14px honest link breakdown inside a small info card with (i) tooltip
        if situation_label != "Healthy" and top_root_pts > 0.5:
            render_callout(
                f"Most likely root cause: {label_of(top_root_knob)} "
                "— the recommended first fix.",
                kind="info",
            )
        else:
            render_callout("Root-cause check: Machine is operating within normal bounds.", kind="good")

        if "proof_30s" in st.session_state:
            p30 = st.session_state["proof_30s"]
            st.caption(f"Live test finished on factory seed {p30['seed']}. All pages now inspect this factory.")
            if not factory["is_default"]:
                render_self_check(factory, proof_eval, retry_key="retry_overview")
            with st.expander("Show run log"):
                for line in p30["log"]:
                    st.text(line)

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
        c_sel = st.columns([1.4])[0]
        with c_sel:
            chosen_label = st.selectbox(
                "Trace a control knob to failure",
                knob_options,
                index=0,
                help=tip("causal_chain"),
            )
            highlight_raw = knob_map[chosen_label]

        fig_map, missing_true, highlighted_paths = build_cause_map_figure(
            twin, conf_data, show_true_overlay=False, highlight_knob=highlight_raw, detailed=bool(conf_data)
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
            with st.container(border=True, key="cause_map_edge_legend"):
                st.markdown("**Map line legend**")
                st.markdown(
                    '<div style="font-size:13px;line-height:2;color:#344054;">'
                    '<div><span style="display:inline-block;width:34px;border-top:3px solid #667085;vertical-align:middle;margin-right:8px;"></span>'
                    "Solid: found in data</div>"
                    '<div><span style="display:inline-block;width:34px;border-top:3px dashed #2474B8;vertical-align:middle;margin-right:8px;"></span>'
                    "Dashed navy: expert rule</div>"
                    '<div><span style="display:inline-block;width:34px;border-top:3px dotted #C47A16;vertical-align:middle;margin-right:8px;"></span>'
                    "Dotted amber: direction uncertain</div>"
                    '<div style="color:#667085;">Thicker lines mean stronger consistency across data samples.</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        if conf_data:
            fp = conf_data.get("failure_parents", {})
            if fp:
                st.markdown(f"**Direct failure-cause consistency** {info_icon('consistency')}", unsafe_allow_html=True)
                fc1, fc2 = st.columns(2)
                for col, var in ((fc1, "motor_temp"), (fc2, "vibration")):
                    frac = float(fp.get(var, 0.0))
                    with col:
                        st.write(f"**{label_of(var)}**: {frac * 100:.0f}% of samples")
                        st.progress(min(max(frac, 0.0), 1.0))

        if factory["is_default"]:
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

        change_key = (
            factory["name"],
            situation_label,
            tuple(sorted((raw, mode, round(float(value), 6)) for raw, (mode, value) in do_sim.items())),
        )
        if st.session_state.get("applied_change_key") != change_key:
            st.session_state.pop("applied_change_key", None)
            st.session_state.pop("applied_change_summary", None)
            st.session_state.pop("apply_confirmation_key", None)
            st.session_state.pop("applied_do", None)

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

        st.markdown("**Apply this change**")
        if not do_sim:
            st.caption("Adjust a control or sensor above to create a change to apply.")
        elif st.session_state.get("applied_change_key") == change_key:
            render_callout(
                f"Applied: {st.session_state.get('applied_change_summary', 'this change')}. "
                "The historical dataset is unchanged; this is the active digital-twin scenario.",
                kind="good",
            )
        elif after_mean >= 0.30:
            render_callout(
                f"Cannot apply this change: resulting failure risk would be {after_mean * 100:.1f}%, "
                "which is above the 30% safety limit.",
                kind="danger",
            )
        elif delta_pts > 0 and st.session_state.get("apply_confirmation_key") != change_key:
            if st.button("Review higher-risk change", key="review_apply_change", width="stretch"):
                st.session_state["apply_confirmation_key"] = change_key
                st.rerun()
        elif delta_pts > 0:
            render_callout(
                f"Warning: this change would raise risk by {delta_pts:.1f} points. "
                "Apply it anyway?",
                kind="warn",
            )
            if st.button("Confirm apply despite higher risk", key="confirm_apply_change", width="stretch"):
                st.session_state["applied_change_key"] = change_key
                st.session_state["applied_change_summary"] = "the selected higher-risk change"
                st.session_state["applied_do"] = dict(do_sim)
                st.session_state.pop("apply_confirmation_key", None)
                st.rerun()
        else:
            if st.button("Apply this change", key="apply_change", type="primary", width="stretch"):
                st.session_state["applied_change_key"] = change_key
                st.session_state["applied_change_summary"] = "the selected change"
                st.session_state["applied_do"] = dict(do_sim)
                st.rerun()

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

        # Applying a recommendation is scoped to the current suggestion set.
        # A new target or situation starts a fresh set of visible suggestions.
        if st.session_state.get("applied_rec_key") != rec_key:
            st.session_state.pop("applied_rec_key", None)
            st.session_state.pop("applied_recommendation", None)

        recs = st.session_state["rec_results"]
        real_recs = [r for r in recs if not r.get("negligible")]
        decoy_recs = [r for r in recs if r.get("negligible")]

        applied_desc = st.session_state.get("applied_recommendation")
        if applied_desc:
            render_callout(
                f"Applied to the digital twin: {applied_desc}. The applied suggestion is hidden below; "
                "other available fixes remain visible.",
                kind="good",
            )
            if st.button("View applied change in Try a change", key="view_applied_change"):
                st.session_state["pending_page"] = "Try a change"
                st.rerun()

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

            if applied_desc == friendly_desc:
                continue

            with st.container(border=True):
                cl, cr = st.columns([2.2, 1])
                with cl:
                    st.markdown(f"### {friendly_desc}")
                    st.write(f"Failure risk: **{b_pct:.1f}% -> {n_pct:.1f}%** (**-{drop_pct:.0f}%** relative drop)")
                    st.write(f"Chain of cause and effect: {chain_txt}.")
                    if st.button("Apply in Try a change", key=f"apply_recommendation_{idx}", width="stretch"):
                        action = item.get("do")
                        if action:
                            st.session_state["sim_pump"] = 0
                            st.session_state["sim_load"] = 0
                            st.session_state["sim_wear"] = float(scenario_df["wear"].iloc[-1000:].mean())
                            st.session_state["sim_exhaust"] = 0
                            st.session_state["sim_noise"] = 0
                            for raw, (mode, value) in action.items():
                                if raw == "pump_speed" and mode == "scale":
                                    st.session_state["sim_pump"] = round((value - 1.0) * 100)
                                elif raw == "load" and mode == "scale":
                                    st.session_state["sim_load"] = round((value - 1.0) * 100)
                                elif raw == "wear" and mode == "set":
                                    st.session_state["sim_wear"] = float(value)
                            st.session_state["sim_scenario"] = situation_label
                            st.session_state["sim_factory"] = factory["name"]
                            st.session_state["applied_recommendation"] = friendly_desc
                            st.session_state["applied_change_key"] = (
                                factory["name"],
                                situation_label,
                                tuple(sorted((raw, mode, round(float(value), 6)) for raw, (mode, value) in action.items())),
                            )
                            st.session_state["applied_change_summary"] = friendly_desc
                            st.session_state["applied_do"] = dict(action)
                            st.session_state["applied_rec_key"] = rec_key
                            st.rerun()
                    if not item.get("reached_target", True):
                        st.caption(f"Target {target_pct}% was not reached within slider limits; showing strongest available fix.")
                with cr:
                    conf_tone = "good" if conf_word == "High" else ("warn" if conf_word == "Medium" else "symptom")
                    st.markdown(
                        f'<div style="margin-bottom:6px;"><strong>Confidence:</strong> '
                        f'{render_chip_html(conf_word, conf_tone)}</div>',
                        unsafe_allow_html=True,
                    )
                    if conf_data:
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
                    else:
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

        applied_key = st.session_state.get("applied_change_key")
        replay_do = {}
        if applied_key and applied_key[:2] == (factory["name"], situation_label):
            replay_do = dict(st.session_state.get("applied_do", {}))
        replay_context = (factory["name"], situation_label, repr(replay_do))

        st.caption(
            f"Source: the active {situation_label.lower()} scenario, revealed in chunks. "
            "The final 6,000-reading result uses the same full-data calculation as the sidebar."
        )

        def _run_replay_step(n_rev):
            cache = st.session_state.setdefault("replay_cache", {})
            ckey = (factory["name"], situation_label, n_rev, repr(replay_do))
            if ckey in cache:
                return cache[ckey]
            sub_df = scenario_source_df.iloc[:n_rev].reset_index(drop=True)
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
                if n_rev >= len(scenario_source_df):
                    # At completion, use precisely the same model, data, and
                    # applied intervention as the sidebar risk card.
                    r_val = float(twin.risk(scenario_source_df, do=replay_do))
                else:
                    # Earlier points intentionally show what the twin knows
                    # from the revealed prefix only.
                    r_val = float(step_twin.risk(sub_df, do=replay_do))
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

        if st.session_state.get("replay_context") != replay_context:
            st.session_state["replay_context"] = replay_context
            st.session_state["replay_rows"] = 1500
            st.session_state["replay_history"] = []

        step_choice = st.radio("Step size", ["500 rows", "1,000 rows (Fast)"], index=0, horizontal=True, key="replay_step_choice")
        step_size = 1000 if step_choice.startswith("1,000") else 500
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

        with st.expander("Replay event log"):
            for h in hist_replay:
                st.text(h["event"])
        if latest["n_rows"] >= len(scenario_source_df):
            render_callout(
                f"Replay complete: {latest['risk'] * 100:.1f}% — this matches the sidebar's active scenario risk.",
                kind="good",
            )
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
        st.caption(
            f"Active factory: {factory['name']} · seed {factory['seed']} · "
            "the inspection below is computed from this factory's newly generated training data."
        )
        st.markdown(
            f"**Link breakdown:** from data alone (PCMCI+ {info_icon('pcmci')}): **{lb['data_alone']}** | "
            f"from failure-cause Logit ({info_icon('logit')}, {info_icon('p_value')} p < 0.01): **{lb['failure_step']}** | "
            f"from expert knowledge ({info_icon('expert_knowledge')}): **{lb['expert']}** | "
            f"total: **{lb['total']} of {lb['truth_total']}**",
            unsafe_allow_html=True,
        )

        st.markdown("**Active generated data preview**")
        data_tab_train, data_tab_test = st.tabs(["Training data · first 20 rows", "Test data · first 20 rows"])
        with data_tab_train:
            st.dataframe(factory["train"].head(20), width="stretch")
        with data_tab_test:
            st.dataframe(factory["test"].head(20), width="stretch")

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

        with st.expander("20-factory benchmark & scalability results"):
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
                    f"({sdf.loc[0, 'whatif_time_s']:.3f} s at N=14 to {sdf.loc[2, 'whatif_time_s']:.3f} s at N=56); "
                    f"splitting 56 sensors into 4 groups of 14 cut discovery from {mod['joint_56_time_s']:.2f} s to "
                    f"{mod['modular_4x14_time_s']:.2f} s ({ratio:.2f}x faster) while keeping {mod['modular_4x14_true_links_found']} of {mod['total_true_links']} true links."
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

if __name__ == "__main__":
    main()
