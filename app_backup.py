"""CausalTwin interactive dashboard built with Streamlit, Plotly, and NetworkX."""
import json
import os
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier

from simulator import simulate, VARS, TRUE_EDGES
from engine import CausalTwin

st.set_page_config(page_title="CausalTwin", layout="wide")

# Consistent visual palette across all tabs
COLORS = {
    "control": "#2563EB",   # blue: controllable knobs
    "failure": "#DC2626",   # red: failure node / alerts
    "sensor": "#64748B",    # slate grey: active sensors
    "unused": "#CBD5E1",    # light grey: unused sensors
    "truth": "#16A34A",     # green: ground truth / safe
    "uncertain": "#F59E0B", # orange: uncertain direction / medium risk
    "edge": "#475569",      # dark slate: regular edges
}

CONTROLLABLE_KNOBS = {"pump_speed", "load", "wear"}
UNUSED_SENSORS = {"humidity", "voltage"}

PROOF_ACTIONS = [
    ("pump_speed x1.07", "Raise pump speed (+7%)", {"pump_speed": ("scale", 1.07)}),
    ("pump_speed x1.15", "Raise pump speed (+15%)", {"pump_speed": ("scale", 1.15)}),
    ("load x0.93", "Lower load (-7%)", {"load": ("scale", 0.93)}),
    ("wear set 0.1", "Maintenance: wear -> 0.1", {"wear": ("set", 0.1)}),
    ("exhaust_temp x0.9", "Lower exhaust temp (-10%, decoy)", {"exhaust_temp": ("scale", 0.9)}),
    ("noise_db x0.9", "Lower noise (-10%, decoy)", {"noise_db": ("scale", 0.9)}),
]


@st.cache_resource
def load_models_and_data():
    """Simulate train/test datasets and fit both CausalTwin and a normal ML baseline."""
    train = simulate(T=6000, seed=1)
    test = simulate(T=6000, seed=2)
    twin = CausalTwin().fit(train)
    # Normal ML classifier fitted directly on observed sensors (no causal structure)
    naive_clf = GradientBoostingClassifier(random_state=0).fit(train[VARS], train["fail"])
    return train, test, twin, naive_clf


@st.cache_resource
def fit_twin_for_rows(n_rows):
    """Fit a CausalTwin on the first n_rows of training data (for dynamic graph view)."""
    train = simulate(T=6000, seed=1)
    return CausalTwin().fit(train.iloc[:n_rows].reset_index(drop=True))


def naive_whatif(naive_clf, df, do, window=1000):
    """Naive ML what-if: edit input columns directly without simulating downstream causes."""
    sub = df.iloc[-window:]
    X_base = sub[VARS]
    X_do = X_base.copy()
    for var, (mode, val) in (do or {}).items():
        if var in X_do.columns:
            X_do[var] = val if mode == "set" else X_do[var] * val
    p_base = naive_clf.predict_proba(X_base)[:, 1].mean()
    p_after = naive_clf.predict_proba(X_do)[:, 1].mean()
    return float(p_after - p_base)


@st.cache_data
def get_truth_change(scenario_len, action_key, do_items):
    """Compute true failure probability change in the simulator over the last 1000 rows."""
    do = {k: tuple(v) for k, v in do_items}
    base = simulate(T=6000, seed=2).iloc[:scenario_len]["p_fail"].iloc[-1000:].mean()
    after = simulate(T=6000, seed=2, do=do).iloc[:scenario_len]["p_fail"].iloc[-1000:].mean()
    return float(after - base)


@st.cache_data
def get_recommendations(_twin, scenario_name, scenario_len, target_drop):
    """Cache ranked recommendations for a given scenario and target risk reduction."""
    _, test, _, _ = load_models_and_data()
    return _twin.recommend(test.iloc[:scenario_len], target_drop=target_drop)


def load_confidence_data(path="confidence.json"):
    """Load precomputed confidence.json safely; return empty structure + warning if missing."""
    if not os.path.exists(path):
        return {}, f"Could not find {path}. Run `python confidence.py` to generate stability metrics."
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}, f"{path} has an unexpected format."
        return data, None
    except Exception as exc:
        return {}, f"Could not read {path}: {exc}"


def risk_color(risk_val):
    """Return green (<10%), orange (<30%), or red (>=30%) for a failure probability."""
    if risk_val < 0.10:
        return "#16A34A"
    if risk_val < 0.30:
        return "#F59E0B"
    return "#DC2626"


def format_paths_text(graph, lever):
    """Return plain-English causal paths from a lever to FAILURE, or empty list."""
    if graph is None or lever not in graph or "FAILURE" not in graph:
        return []
    return list(nx.all_simple_paths(graph, source=lever, target="FAILURE"))


def build_causal_graph_figure(twin, conf_data, show_true_overlay=False):
    """Build a left-to-right layered Plotly causal graph using confidence.json styles."""
    # Fixed left-to-right columns so the layout never jumps
    layers = [
        ["ambient", "load", "pump_speed", "wear", "humidity", "voltage"],
        ["coolant_flow", "motor_temp", "vibration", "oil_pressure"],
        ["power", "exhaust_temp", "noise_db"],
        ["FAILURE"],
    ]
    pos = {}
    for x_idx, col_nodes in enumerate(layers):
        n = len(col_nodes)
        for i, node in enumerate(col_nodes):
            # Center vertically around 0
            y = (n - 1) / 2.0 - i
            pos[node] = (float(x_idx) * 2.2, y * 1.25)

    # Index edge stability info from confidence.json
    edge_lookup = {}
    for e in conf_data.get("edges", []):
        u, v = e.get("source"), e.get("target")
        if u and v:
            edge_lookup[(u, v)] = e
            edge_lookup[(v, u)] = e
    fail_stab = conf_data.get("failure_parents", {})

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
            lag = data.get("lag", 0)

            # Determine stability and style
            if v == "FAILURE":
                adj_stab = float(fail_stab.get(u, 1.0))
                dir_stab = adj_stab
                edge_src = "data"
            else:
                info = edge_lookup.get((u, v), {})
                adj_stab = float(info.get("adjacency_stability", 1.0))
                dir_stab = float(info.get("direction_stability", 1.0))
                edge_src = info.get("edge_source", "data")

            width = 1.5 + 3.0 * adj_stab
            if edge_src == "expert":
                color = COLORS["control"]
                dash = "dash"
                style_note = "Expert link"
            elif dir_stab < 0.7:
                color = COLORS["uncertain"]
                dash = "dot"
                style_note = "Direction uncertain"
            else:
                color = COLORS["edge"]
                dash = "solid"
                style_note = "Data link"

            fig.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line=dict(width=width, color=color, dash=dash),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

            # Arrowhead stopped just short of target node center
            dx, dy = x1 - x0, y1 - y0
            dist = max(np.hypot(dx, dy), 1e-6)
            shrink = 0.24 / dist
            ax_tail = x0 + dx * 0.12
            ay_tail = y0 + dy * 0.12
            ax_head = x1 - dx * shrink
            ay_head = y1 - dy * shrink
            annotations.append(
                dict(
                    x=ax_head,
                    y=ay_head,
                    ax=ax_tail,
                    ay=ay_tail,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.1,
                    arrowwidth=1.8,
                    arrowcolor=color,
                )
            )

            hover_x.append((x0 + x1) / 2.0)
            hover_y.append((y0 + y1) / 2.0)
            hover_text.append(
                f"<b>{u} → {v}</b><br>"
                f"Type: {style_note}<br>"
                f"Delay (lag): {lag} step(s)<br>"
                f"Link stability: {adj_stab * 100:.0f}% "
                f"(direction {dir_stab * 100:.0f}%)"
            )

    # Optional overlay: true links missing from the engine's full_graph
    missing_true = []
    if show_true_overlay and G is not None:
        engine_pairs = {frozenset((u, v)) for u, v in G.edges()}
        for src, dst, lag in TRUE_EDGES:
            if src == dst:
                continue
            if frozenset((src, dst)) not in engine_pairs and src in pos and dst in pos:
                missing_true.append((src, dst, lag))
                x0, y0 = pos[src]
                x1, y1 = pos[dst]
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line=dict(width=3, color=COLORS["failure"], dash="dash"),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                hover_x.append((x0 + x1) / 2.0)
                hover_y.append((y0 + y1) / 2.0)
                hover_text.append(f"<b>Missed true link: {src} → {dst}</b> (lag {lag})")

    # Invisible midpoint markers so hovering over any edge shows its details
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

    # Draw nodes grouped by role for clean colors and labels
    node_groups = [
        ("Control knobs", [n for n in pos if n in CONTROLLABLE_KNOBS], COLORS["control"]),
        ("Sensors", [n for n in pos if n not in CONTROLLABLE_KNOBS and n not in UNUSED_SENSORS and n != "FAILURE"], COLORS["sensor"]),
        ("Unused sensors", [n for n in pos if n in UNUSED_SENSORS], COLORS["unused"]),
        ("Outcome", ["FAILURE"], COLORS["failure"]),
    ]
    for group_name, nodes, n_color in node_groups:
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                name=group_name,
                text=nodes,
                textposition="top center",
                textfont=dict(size=12, color="#0F172A"),
                marker=dict(
                    size=26 if group_name != "Outcome" else 32,
                    color=n_color,
                    line=dict(width=2, color="#FFFFFF"),
                ),
                hovertemplate="%{text}<extra>" + group_name + "</extra>",
            )
        )

    fig.update_layout(
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.8, 7.4]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-4.1, 4.1]),
        height=520,
        margin=dict(l=20, r=20, t=20, b=20),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig, missing_true


def main():
    st.title("CausalTwin: AI that finds WHY a system is failing")

    with st.spinner("Loading factory simulator, fitting CausalTwin, and preparing dashboard..."):
        train, test, twin, naive_clf = load_models_and_data()

    conf_data, conf_err = load_confidence_data("confidence.json")
    if conf_err:
        st.warning(conf_err)

    # Sidebar: scenario selector and current failure risk KPI
    st.sidebar.header("Machine Condition")
    scenarios = {
        "Early life": 1500,
        "Mid life": 3500,
        "Worn machine (danger)": 6000,
    }
    scenario_name = st.sidebar.radio(
        "Choose operating stage:",
        list(scenarios.keys()),
        index=2,
    )
    scenario_len = scenarios[scenario_name]
    scenario_df = test.iloc[:scenario_len]

    current_risk = twin.risk(scenario_df)
    r_col = risk_color(current_risk)
    st.sidebar.markdown(
        f"""
        <div style="padding:14px;border-radius:10px;border:1px solid #E2E8F0;background:#F8FAFC;">
            <div style="font-size:13px;color:#475569;margin-bottom:4px;">Current Failure Risk</div>
            <div style="font-size:38px;font-weight:700;color:{r_col};line-height:1.1;">
                {current_risk * 100:.1f}%
            </div>
            <div style="font-size:12px;color:#64748B;margin-top:6px;">
                Evaluated on last 1,000 steps of "{scenario_name}"
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "1. The proof",
        "2. Causal graph",
        "3. What-if simulator",
        "4. Recommendation",
        "5. About",
    ])

    # ------------------------------------------------------------------
    # TAB 1: THE PROOF
    # ------------------------------------------------------------------
    with tabs[0]:
        st.caption("A normal ML model predicts well but gives wrong advice. CausalTwin matches reality.")

        rows = []
        wrong_flags = []
        for action_key, label, do in PROOF_ACTIONS:
            ml_chg = naive_whatif(naive_clf, scenario_df, do)
            twin_chg = twin.whatif(scenario_df, do)["change"]
            do_items = tuple((k, tuple(v)) for k, v in do.items())
            truth_chg = get_truth_change(scenario_len, action_key, do_items)

            # Flag when normal ML predicts the wrong sign or invents an effect on a decoy
            is_decoy = abs(truth_chg) < 1e-4
            ml_wrong = (abs(ml_chg) > 0.005) if is_decoy else (ml_chg * truth_chg < 0 or abs(ml_chg - truth_chg) > 0.05)
            wrong_flags.append(ml_wrong)

            rows.append({
                "Action": label,
                "Normal ML says": ml_chg * 100.0,
                "CausalTwin says": twin_chg * 100.0,
                "What really happens": truth_chg * 100.0,
            })

        proof_df = pd.DataFrame(rows)

        def _highlight_ml(col):
            if col.name == "Normal ML says":
                return [
                    "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"
                    if wrong else ""
                    for wrong in wrong_flags
                ]
            if col.name == "CausalTwin says":
                return ["background-color: #DCFCE7; color: #166534; font-weight: 600;" for _ in col]
            return ["" for _ in col]

        styled = (
            proof_df.style
            .apply(_highlight_ml, axis=0)
            .format({
                "Normal ML says": "{:+.1f} pp",
                "CausalTwin says": "{:+.1f} pp",
                "What really happens": "{:+.1f} pp",
            })
        )
        st.dataframe(styled, width="stretch", hide_index=True)

        # Grouped bar chart in percentage points
        fig_proof = go.Figure()
        fig_proof.add_trace(go.Bar(
            name="Normal ML says",
            x=proof_df["Action"],
            y=proof_df["Normal ML says"],
            marker_color="#F59E0B",
        ))
        fig_proof.add_trace(go.Bar(
            name="CausalTwin says",
            x=proof_df["Action"],
            y=proof_df["CausalTwin says"],
            marker_color=COLORS["control"],
        ))
        fig_proof.add_trace(go.Bar(
            name="What really happens",
            x=proof_df["Action"],
            y=proof_df["What really happens"],
            marker_color=COLORS["truth"],
        ))
        fig_proof.update_layout(
            barmode="group",
            yaxis_title="Change in failure risk (percentage points)",
            height=400,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_proof, width="stretch")
        st.info(
            "Highlighted red cells show where normal ML gets the direction backwards or claims "
            "changing a symptom sensor (exhaust temp or noise) lowers failure risk."
        )

    # ------------------------------------------------------------------
    # TAB 2: CAUSAL GRAPH
    # ------------------------------------------------------------------
    with tabs[1]:
        st.caption("The cause-and-effect map CausalTwin discovered from sensor data and two expert rules.")

        col_ctrl, col_info = st.columns([1, 2])
        with col_ctrl:
            show_true = st.toggle("Compare with the true hidden graph", value=False)

        fig_graph, missing_true = build_causal_graph_figure(twin, conf_data, show_true_overlay=show_true)

        # Compute discovered vs true link count dynamically (never hardcoded)
        truth_adj = {frozenset((a, b)) for a, b, _ in TRUE_EDGES if a != b}
        data_adj = {
            frozenset((e.get("source"), e.get("target")))
            for e in conf_data.get("edges", [])
            if e.get("edge_source") == "data" and e.get("adjacency_stability", 0) >= 0.5
        }
        engine_adj = (
            {frozenset((u, v)) for u, v in twin.full_graph.edges()}
            if twin.full_graph is not None else set()
        )
        with col_info:
            if show_true:
                data_hits = len(data_adj & truth_adj)
                engine_hits = len(engine_adj & truth_adj)
                st.success(
                    f"Data discovery found {data_hits} of {len(truth_adj)} true links "
                    f"(CausalTwin uses {engine_hits} of {len(truth_adj)} including expert links & failure causes)."
                )

        st.plotly_chart(fig_graph, width="stretch")
        st.markdown(
            "**Edge styles:** Solid line = found in data &nbsp;|&nbsp; "
            "Dashed blue = expert rule &nbsp;|&nbsp; "
            "Dotted orange = direction uncertain &nbsp;|&nbsp; "
            "Line thickness = stability across data windows"
            + (" &nbsp;|&nbsp; Dashed red = missed true link" if show_true and missing_true else "")
        )

        # Failure-cause stability progress bars
        st.subheader("Failure-cause stability")
        fail_parents = conf_data.get("failure_parents", {})
        c1, c2 = st.columns(2)
        for col, var in ((c1, "motor_temp"), (c2, "vibration")):
            frac = float(fail_parents.get(var, 0.0))
            with col:
                st.write(f"**{var}** selected as direct failure cause: **{frac * 100:.0f}%** of windows")
                st.progress(min(max(frac, 0.0), 1.0))

        # Optional: dynamic graph with varying amounts of training data
        with st.expander("Update the graph with more data (see how the map settles as data grows)"):
            n_rows = st.slider("Training rows (N)", min_value=2000, max_value=6000, value=6000, step=2000)
            if st.button("Update the graph with more data"):
                with st.spinner(f"Discovering causal map from first {n_rows} rows..."):
                    dyn_twin = fit_twin_for_rows(n_rows)
                full_edges = set(twin.full_graph.edges()) if twin.full_graph else set()
                dyn_edges = set(dyn_twin.full_graph.edges()) if dyn_twin.full_graph else set()
                lost = sorted(full_edges - dyn_edges)
                gained = sorted(dyn_edges - full_edges)
                st.write(f"Graph fitted on **{n_rows}** rows has **{len(dyn_edges)}** edges (full 6,000-row model has **{len(full_edges)}**).")
                if not lost and not gained:
                    st.success("Exact same edges as the full 6,000-row graph.")
                else:
                    if gained:
                        st.write("Extra edges at N=" + str(n_rows) + ":", ", ".join(f"{u} -> {v}" for u, v in gained))
                    if lost:
                        st.write("Missing edges vs full data:", ", ".join(f"{u} -> {v}" for u, v in lost))

    # ------------------------------------------------------------------
    # TAB 3: WHAT-IF SIMULATOR
    # ------------------------------------------------------------------
    with tabs[2]:
        st.caption("Adjust machine knobs or symptom sensors to see how failure risk responds over time.")

        cur_wear = float(scenario_df["wear"].iloc[-1000:].mean())
        col_knobs, col_decoys = st.columns(2)

        with col_knobs:
            st.markdown("**Controllable knobs**")
            pump_pct = st.slider("pump_speed change (%)", -30, 30, 0, step=1)
            load_pct = st.slider("load change (%)", -30, 30, 0, step=1)
            if cur_wear > 0.055:
                wear_target = st.slider(
                    "wear after maintenance",
                    min_value=0.05,
                    max_value=round(cur_wear, 2),
                    value=round(cur_wear, 2),
                    step=0.05,
                )
            else:
                wear_target = cur_wear
                st.write(f"Current wear is already low ({cur_wear:.2f}).")

        with col_decoys:
            st.markdown("**Sensors (symptoms, not causes)**")
            exhaust_pct = st.slider("exhaust_temp change (%) — symptom", -30, 30, 0, step=1)
            noise_pct = st.slider("noise_db change (%) — symptom", -30, 30, 0, step=1)

        do_sim = {}
        moved_knobs = []
        moved_decoys = []
        if pump_pct != 0:
            do_sim["pump_speed"] = ("scale", 1.0 + pump_pct / 100.0)
            moved_knobs.append("pump_speed")
        if load_pct != 0:
            do_sim["load"] = ("scale", 1.0 + load_pct / 100.0)
            moved_knobs.append("load")
        if cur_wear > 0.055 and abs(wear_target - round(cur_wear, 2)) > 1e-4:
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

        # Explain causal path or decoy warning
        if moved_decoys and not moved_knobs:
            st.warning("No effect: this is a symptom, not a cause.")
        elif moved_knobs:
            path_msgs = []
            for k in moved_knobs:
                paths = format_paths_text(twin.full_graph, k)
                if paths:
                    joined = "; ".join(" → ".join(p) for p in paths)
                    path_msgs.append(f"**{k}** reaches failure via: {joined}")
            if path_msgs:
                st.info("  \n".join(path_msgs))
        else:
            st.write("Move any slider above to test a counterfactual scenario.")

        # Line chart of failure probability over time, before vs after
        t_steps = np.arange(len(base_series))
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=t_steps,
            y=base_series * 100.0,
            mode="lines",
            name="Before",
            line=dict(color="#94A3B8", width=2),
        ))
        fig_line.add_trace(go.Scatter(
            x=t_steps,
            y=after_series * 100.0,
            mode="lines",
            name="After",
            line=dict(color=COLORS["control"], width=2),
        ))
        fig_line.update_layout(
            xaxis_title="Time step (last 1,000 steps)",
            yaxis_title="Failure probability (%)",
            height=360,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_line, width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: RECOMMENDATION
    # ------------------------------------------------------------------
    with tabs[3]:
        st.caption("Automatically find the smallest adjustment to reach your risk-reduction goal.")

        target_pct = st.slider("How much risk reduction do you need?", 10, 70, 30, step=5, format="%d%%")
        clicked = st.button("Find the smallest fix", type="primary")
        if clicked or "rec_results" not in st.session_state:
            st.session_state["rec_results"] = get_recommendations(
                twin, scenario_name, scenario_len, target_pct / 100.0
            )
            st.session_state["rec_target"] = target_pct

        # If user clicked button, refresh for current slider; otherwise show cached if same target
        if clicked:
            recs = get_recommendations(twin, scenario_name, scenario_len, target_pct / 100.0)
        elif st.session_state.get("rec_target") == target_pct:
            recs = st.session_state["rec_results"]
        else:
            recs = get_recommendations(twin, scenario_name, scenario_len, target_pct / 100.0)

        # Build edge stability lookup for path confidence
        edge_stab_map = {}
        for e in conf_data.get("edges", []):
            u, v = e.get("source"), e.get("target")
            if u and v:
                edge_stab_map[(u, v)] = float(e.get("adjacency_stability", 1.0))
                edge_stab_map[(v, u)] = float(e.get("adjacency_stability", 1.0))
        fail_stab_map = conf_data.get("failure_parents", {})
        conf_actions = conf_data.get("actions", {})

        def path_confidence(lever):
            paths = format_paths_text(twin.full_graph, lever)
            if not paths:
                return 0.0, []
            path_mins = []
            for p in paths:
                hops = []
                for a, b in zip(p[:-1], p[1:]):
                    if b == "FAILURE":
                        hops.append(float(fail_stab_map.get(a, 1.0)))
                    else:
                        hops.append(float(edge_stab_map.get((a, b), 1.0)))
                if hops:
                    path_mins.append(min(hops))
            return (max(path_mins) if path_mins else 0.0), paths

        def find_matching_conf_action(lever, change_desc):
            """Match a recommended action against validated intervals in confidence.json."""
            if scenario_len != 6000:
                return None, None
            for act_name, act_info in conf_actions.items():
                do_dict = act_info.get("do", {})
                if lever not in do_dict:
                    continue
                mode, val = do_dict[lever]
                if mode == "scale":
                    pct_str = f"{abs(val - 1.0) * 100:.0f}%"
                    if pct_str in change_desc:
                        return act_name, act_info
                elif mode == "set" and f"{val:.2f}" in change_desc:
                    return act_name, act_info
            return None, None

        real_recs = [r for r in recs if not r.get("negligible")]
        decoy_recs = [r for r in recs if r.get("negligible")]

        for item in real_recs:
            lever = item["lever"]
            p_conf, paths = path_confidence(lever)
            path_text = "; ".join(" → ".join(p) for p in paths) if paths else "No path found"
            b_pct = item["baseline_risk"] * 100.0
            n_pct = item["new_risk"] * 100.0
            drop_pct = item["percent_drop"] * 100.0

            with st.container(border=True):
                c_left, c_right = st.columns([2, 1])
                with c_left:
                    st.markdown(f"### {item['change_description']}")
                    st.write(f"Risk: **{b_pct:.1f}% → {n_pct:.1f}%** (**-{drop_pct:.0f}%** relative drop)")
                    st.write(f"Why it works: `{lever}` affects failure via {path_text}.")
                    if not item.get("reached_target", True):
                        st.caption(f"Note: {target_pct}% target was not reached within grid bounds; showing best option.")
                with c_right:
                    st.write(f"**Path confidence:** {p_conf * 100:.0f}%")
                    st.progress(min(max(p_conf, 0.0), 1.0))
                    match_name, match_info = find_matching_conf_action(lever, item["change_description"])
                    if match_info:
                        p05_pp = match_info["p05"] * 100.0
                        p95_pp = match_info["p95"] * 100.0
                        st.write(
                            f"Validated (`{match_name}`): **{match_info['label']}** "
                            f"(90% range: {p05_pp:+.1f} to {p95_pp:+.1f} pp)"
                        )

        # Decoy sensors card
        if decoy_recs:
            decoy_names = ", ".join(d["lever"] for d in decoy_recs)
            st.markdown(
                f"""
                <div style="padding:14px;border-radius:10px;background:#F1F5F9;border:1px solid #CBD5E1;color:#475569;margin-top:8px;">
                    <strong>Decoy sensors ({decoy_names}):</strong> No effect expected — changing symptoms does not lower failure risk.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption("Percent changes of different knobs do not cost the same: cost weights are a future improvement.")

    # ------------------------------------------------------------------
    # TAB 5: ABOUT
    # ------------------------------------------------------------------
    with tabs[4]:
        st.caption("What CausalTwin solves, how it works, and its honest limits.")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Problem")
            st.write(
                "Standard machine learning models learn correlations, not causes. "
                "When you ask them 'what if we change a setting?', they often recommend lowering "
                "a symptom (like exhaust temperature or noise) or even push a control the wrong way."
            )
            st.subheader("Who it is for")
            st.markdown(
                "- **Plant operators** deciding which dial to adjust safely\n"
                "- **Reliability engineers** prioritizing maintenance vs. operating changes\n"
                "- **SRE / cloud ops teams** separating root causes from noisy alerts"
            )
            st.subheader("Solution")
            st.write(
                "CausalTwin discovers the cause-and-effect map from time-series sensor data, "
                "combines it with domain rules, and simulates interventions forward in causal order."
            )

        with c2:
            st.subheader("Key features")
            st.markdown(
                "- Rejects symptom decoys automatically\n"
                "- Fast counterfactual simulation (milliseconds per scenario)\n"
                "- Finds the smallest knob change to hit a risk target\n"
                "- Measures graph and effect stability across data windows"
            )
            st.subheader("How it works")
            st.markdown(
                "1. **simulate** — generate or ingest time-ordered factory sensor data\n"
                "2. **discover** — find causal links and lag delays with PCMCI+\n"
                "3. **estimate** — fit structural equations and failure risk weights\n"
                "4. **what-if** — propagate knob changes forward through the causal graph\n"
                "5. **recommend** — search for the smallest fix that meets your target\n"
                "6. **confidence** — test repeatability across contiguous time windows"
            )

        st.subheader("Tech stack")
        st.write(
            "Python, numpy, pandas, scikit-learn, statsmodels, tigramite PCMCI+, networkx, plotly, Streamlit"
        )

        st.subheader("Honest limits")
        st.markdown(
            "- Runs on a simulated factory with a known ground truth.\n"
            "- Two expert links were supplied (`wear -> vibration`, `wear -> oil_pressure`).\n"
            "- Stability means getting the same answer on different data samples, not a mathematical proof of truth.\n"
            "- Confidence ranges are slightly narrow because the sampled time windows overlap."
        )


if __name__ == "__main__":
    main()

