"""Reusable UI components (navy header band, coach bar, tinted KPI cards, chips, callouts)."""
import html
import streamlit as st
from ui.theme import PALETTE
from ui.terms import info_icon, TOOLTIPS

TOUR_STEPS = [
    ("Overview", "Look at the live failure risk and run the 30-second test to see CausalTwin learn a new factory from scratch."),
    ("Why trust it", "Compare the standard prediction model against CausalTwin and reality across six real and misleading changes."),
    ("Cause map", "Follow the cause-and-effect map from blue control knobs to failure, and select a knob to trace its chain."),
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

_TONES = {
    "knob": (PALETTE["knob"], PALETTE["tint_knob"]),
    "good": (PALETTE["good"], PALETTE["tint_good"]),
    "warn": (PALETTE["warn"], PALETTE["tint_warn"]),
    "danger": (PALETTE["danger"], PALETTE["tint_danger"]),
    "symptom": (PALETTE["symptom"], PALETTE["tint_symptom"]),
}


def render_chip_html(text, tone="knob"):
    """Return HTML for a small rounded status chip in the given meaning tone."""
    safe_tone = tone if tone in _TONES else "knob"
    return f'<span class="ct-chip ct-chip-{safe_tone}">{html.escape(text)}</span>'


def resolve_selected_page(pages):
    """Apply pending page navigation and return the current page name without rendering."""
    if "pending_page" in st.session_state:
        st.session_state["page"] = st.session_state.pop("pending_page")
    if "page" not in st.session_state or st.session_state["page"] not in pages:
        st.session_state["page"] = pages[0]
    return st.session_state["page"]


def render_header_and_nav(pages, single_row=False):
    """Render the navy header band with wordmark, guided-tour trigger, and pill nav."""
    resolve_selected_page(pages)

    with st.container(key="top_header_band"):
        if single_row:
            c_left, c_mid, c_right = st.columns([1.15, 7.8, 1.05], vertical_alignment="center")
            with c_left:
                st.markdown(
                    '<div style="font-size:25px;font-weight:700;color:#FFFFFF;line-height:1.1;white-space:nowrap;">CausalTwin</div>',
                    unsafe_allow_html=True,
                )
            with c_mid:
                selected_page = st.pills(
                    "Navigation",
                    pages,
                    key="page",
                    label_visibility="collapsed",
                )
            with c_right:
                if st.button("2-minute tour", key="header_tour_btn"):
                    st.session_state["tour_active"] = True
                    st.session_state["tour_step"] = 0
                    st.session_state["pending_page"] = TOUR_STEPS[0][0]
                    st.rerun()
        else:
            c_left, c_right = st.columns([3.5, 1.15], vertical_alignment="center")
            with c_left:
                st.markdown(
                    '<div style="font-size:28px;font-weight:700;color:#FFFFFF;line-height:1.15;">CausalTwin</div>'
                    '<div style="font-size:15px;color:#CBD5E1;margin-top:3px;">'
                    "Finds why a system is failing and the smallest fix that prevents it"
                    "</div>",
                    unsafe_allow_html=True,
                )
            with c_right:
                if st.button("2-minute tour", key="header_tour_btn"):
                    st.session_state["tour_active"] = True
                    st.session_state["tour_step"] = 0
                    st.session_state["pending_page"] = TOUR_STEPS[0][0]
                    st.rerun()

            st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
            selected_page = st.pills(
                "Navigation",
                pages,
                key="page",
                label_visibility="collapsed",
            )
        if selected_page is None:
            selected_page = pages[0]

    return selected_page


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
        f"Guided tour: Step {idx + 1} of {len(TOUR_STEPS)} — {html.escape(page_name)}</div>"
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
    c_title, c_pop = st.columns([4, 1.2], vertical_alignment="center")
    with c_title:
        st.subheader(title)
        st.markdown(
            f'<div style="font-size:15px;color:{PALETTE["muted"]};margin-top:-4px;margin-bottom:12px;">'
            f"{html.escape(purpose)}</div>",
            unsafe_allow_html=True,
        )
    with c_pop:
        with st.popover("How to read this"):
            st.markdown(how_to_read)


def render_kpi_card(label, value, subtitle="", tone="knob", term_key=None, chip_text=None, chip_tone=None):
    """Render an equal-height KPI card with 4px meaning left border and tinted top header."""
    fg, bg_tint = _TONES.get(tone, _TONES["knob"])
    tip_html = info_icon(term_key) if term_key else ""
    chip_html = render_chip_html(chip_text, chip_tone or tone) if chip_text else ""
    sub_html = f'<div class="ct-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ct-kpi-card" style="border-left-color:{fg};">'
        f'<div class="ct-kpi-top" style="background:{bg_tint};">'
        f'<span style="display:inline-flex;align-items:center;gap:6px;">{html.escape(label)} {tip_html}</span>'
        f"{chip_html}"
        "</div>"
        '<div class="ct-kpi-body">'
        f'<div class="ct-kpi-value" style="color:{fg};">{html.escape(str(value))}</div>'
        f"{sub_html}"
        "</div>"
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
    """Render the dark-navy sidebar risk card with >= 4.5:1 contrast and status chip."""
    if risk_val < 0.10:
        status, tone, dark_num = "Low", "good", "#6EE7B7"
        note = "Operating safely within normal bounds."
    elif risk_val < 0.30:
        status, tone, dark_num = "Elevated", "warn", "#FCD34D"
        note = "Risk is rising; monitor or plan an adjustment."
    else:
        status, tone, dark_num = "High", "danger", "#FCA5A5"
        note = "Action recommended to avoid failure."

    tip_html = info_icon("failure_risk")
    chip_html = render_chip_html(status, tone)
    st.sidebar.markdown(
        f'<div class="ct-sidebar-risk">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">'
        f'<span style="font-size:14px;font-weight:500;color:#E2E8F0;display:inline-flex;align-items:center;gap:6px;">'
        f"Failure risk {tip_html}</span>"
        f"{chip_html}"
        "</div>"
        f'<div style="font-size:38px;font-weight:700;line-height:1.1;color:{dark_num};font-variant-numeric:tabular-nums;">'
        f"{risk_val * 100:.1f}%</div>"
        f'<div style="font-size:13px;color:#CBD5E1;margin-top:8px;line-height:1.4;">'
        f"{html.escape(note)} ({html.escape(situation_label)})</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def tip(term_key):
    """Shortcut for native Streamlit help= parameter."""
    return TOOLTIPS.get(term_key, "")
