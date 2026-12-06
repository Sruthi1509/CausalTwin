"""Reusable UI components (header, coach bar, KPI cards, callouts, risk card)."""
import html
import streamlit as st
from ui.theme import PALETTE
from ui.terms import info_icon, TOOLTIPS

TOUR_STEPS = [
    ("Overview", "Look at the live failure risk and run the 30-second test to see CausalTwin learn a new factory from scratch."),
    ("Why trust it", "Compare the standard prediction model against CausalTwin and reality across six real and misleading changes."),
    ("Cause map", "Follow the cause-and-effect map from blue control knobs to failure, and click a knob to trace its chain."),
    ("Try a change", "Test real knobs versus warning-sign sensors with the sliders, or challenge the AI against reality."),
    ("Best fix", "Review the smallest fixes ranked for your risk goal, plus expected savings and a downloadable report."),
    ("Live replay", "Step through arriving sensor data to watch CausalTwin alert above 30% risk and suggest fixes."),
]

_SVGS = {
    "info": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "good": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "warn": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "danger": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
}


def render_header():
    """Render top wordmark, tagline, and Simple | Detailed segmented switch."""
    c_left, c_right = st.columns([3.2, 1.1])
    with c_left:
        st.markdown(
            f'<div style="font-size:28px;font-weight:700;color:{PALETTE["text"]};line-height:1.15;">CausalTwin</div>'
            f'<div style="font-size:15px;color:{PALETTE["muted"]};margin-top:2px;">'
            "Finds why a system is failing and the smallest fix that prevents it"
            "</div>",
            unsafe_allow_html=True,
        )
    with c_right:
        if "view_mode" not in st.session_state:
            st.session_state["view_mode"] = "Simple"
        mode = st.segmented_control(
            "View mode",
            ["Simple", "Detailed"],
            key="view_mode",
            label_visibility="collapsed",
            help="Simple hides technical columns and run logs; Detailed shows full metrics.",
        )
        if mode is None:
            mode = "Simple"
    return mode


def render_coach_bar():
    """Display guided 6-step coach bar when tour_active is True."""
    if not st.session_state.get("tour_active"):
        return
    idx = int(st.session_state.get("tour_step", 0))
    idx = max(0, min(idx, len(TOUR_STEPS) - 1))
    page_name, tip_text = TOUR_STEPS[idx]

    st.markdown(
        f'<div class="ct-coach">'
        f'<div style="font-size:13px;font-weight:600;color:{PALETTE["knob"]};">'
        f'Guided tour: Step {idx + 1} of {len(TOUR_STEPS)} — {html.escape(page_name)}</div>'
        f'<div style="font-size:14px;color:{PALETTE["text"]};margin-top:2px;">{html.escape(tip_text)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    b1, b2, b3, _ = st.columns([0.8, 0.8, 0.8, 5.0])
    if b1.button("Back", key="tour_back", disabled=idx == 0, width="stretch"):
        new_idx = idx - 1
        st.session_state["tour_step"] = new_idx
        st.session_state["pending_page"] = TOUR_STEPS[new_idx][0]
        st.rerun()
    if b2.button("Next", key="tour_next", disabled=idx == len(TOUR_STEPS) - 1, type="primary", width="stretch"):
        new_idx = idx + 1
        st.session_state["tour_step"] = new_idx
        st.session_state["pending_page"] = TOUR_STEPS[new_idx][0]
        st.rerun()
    if b3.button("Exit", key="tour_exit", width="stretch"):
        st.session_state["tour_active"] = False
        st.rerun()


def render_page_intro(title, purpose, how_to_read):
    """Render page heading, one-line purpose, and a compact 'How to read this' popover."""
    c_title, c_pop = st.columns([4, 1.1])
    with c_title:
        st.subheader(title)
        st.markdown(
            f'<div style="font-size:15px;color:{PALETTE["muted"]};margin-top:-6px;margin-bottom:12px;">'
            f"{html.escape(purpose)}</div>",
            unsafe_allow_html=True,
        )
    with c_pop:
        with st.popover("How to read this"):
            st.markdown(how_to_read)


def render_kpi_card(label, value, subtitle="", color=None, term_key=None):
    """Render a clean bordered KPI card with tabular numerals and optional tooltip."""
    val_col = color or PALETTE["text"]
    tip_html = info_icon(term_key) if term_key else ""
    sub_html = f'<div class="ct-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ct-card">'
        f'<div class="ct-kpi-label">{html.escape(label)} {tip_html}</div>'
        f'<div class="ct-kpi-value" style="color:{val_col};">{html.escape(str(value))}</div>'
        f"{sub_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_callout(message, kind="info"):
    """Render a high-contrast callout with inline SVG icon (no emoji)."""
    cls = f"ct-callout ct-callout-{kind}"
    svg = _SVGS.get(kind, _SVGS["info"])
    st.markdown(
        f'<div class="{cls}">'
        f'<span style="flex-shrink:0;margin-top:2px;">{svg}</span>'
        f"<span>{html.escape(message)}</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_risk_card(risk_val, situation_label):
    """Render the clean sidebar failure-risk card with status word and tooltip."""
    if risk_val < 0.10:
        status, col = "Low", PALETTE["good"]
        note = "Operating safely within normal bounds."
    elif risk_val < 0.30:
        status, col = "Elevated", PALETTE["warn"]
        note = "Risk is rising; monitor or plan an adjustment."
    else:
        status, col = "High", PALETTE["danger"]
        note = "Action recommended to avoid failure."

    tip_html = info_icon("failure_risk")
    st.sidebar.markdown(
        f'<div class="ct-card">'
        f'<div class="ct-kpi-label">Failure risk {tip_html}</div>'
        f'<div style="display:flex;align-items:baseline;gap:10px;">'
        f'<span class="ct-kpi-value" style="color:{col};">{risk_val * 100:.1f}%</span>'
        f'<span style="font-size:14px;font-weight:600;color:{col};">{status}</span>'
        "</div>"
        f'<div class="ct-kpi-sub">{html.escape(note)} ({html.escape(situation_label)})</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_inline_label(text, term_key):
    """Render a plain label paired with a hover/focus (i) tooltip."""
    st.markdown(
        f'<span style="font-size:14px;font-weight:500;color:{PALETTE["text"]};">'
        f"{html.escape(text)}</span> {info_icon(term_key)}",
        unsafe_allow_html=True,
    )


def tip(term_key):
    """Shortcut for native Streamlit help= parameter."""
    return TOOLTIPS.get(term_key, "")

