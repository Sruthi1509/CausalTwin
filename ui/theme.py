"""Design system tokens, CSS styling, and Plotly chart template for CausalTwin."""
import streamlit as st

PALETTE = {
    "navy": "#0F2A43",
    "navy_soft": "#163858",
    "navy_border": "#254C73",
    "bg": "#F4F6FA",
    "surface": "#FFFFFF",
    "border": "#E1E6EF",
    "text": "#101828",
    "muted": "#4B5563",
    # Meaning colors & tints
    "knob": "#1F6FB5",
    "tint_knob": "#EAF2FA",
    "danger": "#C0392B",
    "tint_danger": "#FDECEA",
    "good": "#2F855A",
    "tint_good": "#E8F5EE",
    "warn": "#B7791F",
    "tint_warn": "#FFF4E0",
    "symptom": "#6B7280",
    "tint_symptom": "#F1F3F6",
    "unused": "#CBD5E1",
}


def inject_css():
    """Inject clean light-theme + dark-navy-sidebar CSS with accessible contrast."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 15px;
            color: {PALETTE["text"]};
            background-color: {PALETTE["bg"]};
        }}

        .block-container {{
            max-width: 1520px;
            padding: 1.1rem 2.25rem 3rem 2.25rem;
        }}

        h1, h2, h3, h4 {{
            font-weight: 600 !important;
            color: {PALETTE["text"]} !important;
            letter-spacing: -0.015em;
            text-align: left;
        }}

        /* Short 4px brand-blue left accent bar on section subheaders */
        .main h2, .main h3, [data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 {{
            border-left: 4px solid {PALETTE["knob"]};
            padding-left: 10px;
            margin-top: 0.75rem;
            margin-bottom: 0.65rem;
        }}

        p, li {{
            font-size: 15px;
            line-height: 1.55;
            color: {PALETTE["text"]};
            text-align: left;
        }}

        /* Hide Streamlit chrome */
        #MainMenu, footer, .stDeployButton, [data-testid="stDeployButton"] {{
            display: none !important;
            visibility: hidden !important;
        }}

        /* Dark navy sidebar with >= 4.5:1 white text contrast */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["navy"]} !important;
            border-right: 1px solid {PALETTE["navy_border"]};
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div {{
            color: #F8FAFC;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: {PALETTE["navy_border"]};
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            background-color: {PALETTE["navy_soft"]} !important;
            color: #FFFFFF !important;
            border: 1px solid #4A78A8 !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background-color: {PALETTE["knob"]} !important;
            border-color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] .stButton > button:disabled {{
            opacity: 0.45 !important;
            color: #CBD5E1 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg,
        section[data-testid="stSidebar"] [data-testid="stRadio"] p,
        section[data-testid="stSidebar"] [data-testid="stRadio"] span,
        section[data-testid="stSidebar"] [data-testid="stRadio"] label {{
            color: #F8FAFC !important;
        }}

        /* Main-area button hierarchy & accessible widget contrast */
        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primary"] {{
            background-color: {PALETTE["knob"]} !important;
            color: #FFFFFF !important;
            border: 1px solid {PALETTE["knob"]} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primary"] * {{
            color: #FFFFFF !important;
        }}
        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primary"]:hover {{
            background-color: #16568E !important;
            border-color: #16568E !important;
        }}
        [data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-secondary"],
        [data-testid="stMainBlockContainer"] .stDownloadButton > button {{
            background-color: {PALETTE["surface"]} !important;
            color: {PALETTE["knob"]} !important;
            border: 1px solid {PALETTE["knob"]} !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }}
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-secondary"] *,
        [data-testid="stMainBlockContainer"] .stDownloadButton > button * {{
            color: {PALETTE["knob"]} !important;
        }}
        [data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"]:hover,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stMainBlockContainer"] .stDownloadButton > button:hover {{
            background-color: {PALETTE["tint_knob"]} !important;
            color: #0F2A43 !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-variant="pills"],
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-pills"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-segmented_control"] {{
            background-color: #FFFFFF !important;
            color: #101828 !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-variant="pills"] *,
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"] *,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-pills"] *,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-segmented_control"] * {{
            color: #101828 !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-selected="true"],
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-selected],
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-pillsActive"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-segmented_controlActive"] {{
            background-color: {PALETTE["knob"]} !important;
            color: #FFFFFF !important;
            border: 1px solid {PALETTE["knob"]} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-selected="true"] *,
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[data-selected] *,
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[aria-checked="true"] *,
        [data-testid="stMainBlockContainer"] [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-pillsActive"] *,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-segmented_controlActive"] * {{
            color: #FFFFFF !important;
        }}

        /* Top navy header band overrides AFTER main-container rules (stButtonGroup in Streamlit 1.68) */
        [data-testid="stMainBlockContainer"] .st-key-top_header_band {{
            background-color: {PALETTE["navy"]} !important;
            border-radius: 10px !important;
            padding: 16px 24px 12px 24px !important;
            margin-bottom: 18px !important;
            border: 1px solid {PALETTE["navy_border"]} !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
            display: flex !important;
            justify-content: flex-end !important;
            align-items: center !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] {{
            display: flex !important;
            justify-content: center !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] > div {{
            background-color: rgba(255, 255, 255, 0.06) !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            border-radius: 999px !important;
            padding: 4px 6px !important;
            gap: 3px !important;
            width: fit-content !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button {{
            background-color: transparent !important;
            color: #E6EEF8 !important;
            border: 1px solid transparent !important;
            border-radius: 999px !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            padding: 4px 10px !important;
            min-height: 30px !important;
            white-space: nowrap !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band button[data-testid="stBaseButton-secondary"],
        [data-testid="stMainBlockContainer"] .st-key-top_header_band .stButton > button {{
            background-color: rgba(255, 255, 255, 0.08) !important;
            color: #E6EEF8 !important;
            border: 1px solid rgba(255, 255, 255, 0.28) !important;
            border-radius: 999px !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            padding: 5px 14px !important;
            min-height: 32px !important;
            white-space: nowrap !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band button[data-testid="stBaseButton-secondary"] *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band .stButton > button * {{
            color: #E6EEF8 !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button:hover,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[data-hovered],
        [data-testid="stMainBlockContainer"] .st-key-top_header_band button[data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band .stButton > button:hover {{
            background-color: rgba(255, 255, 255, 0.16) !important;
            color: #FFFFFF !important;
            border-color: rgba(255, 255, 255, 0.5) !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button:hover *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[data-hovered] *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band button[data-testid="stBaseButton-secondary"]:hover *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band .stButton > button:hover * {{
            color: #FFFFFF !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[data-selected="true"],
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[data-selected],
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[aria-selected="true"] {{
            background-color: #FFFFFF !important;
            color: #0F2A43 !important;
            border: 1px solid #FFFFFF !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[data-selected="true"] *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[data-selected] *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[aria-checked="true"] *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band [data-testid="stButtonGroup"] button[aria-selected="true"] * {{
            color: #0F2A43 !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-top_header_band button:focus-visible,
        [data-testid="stMainBlockContainer"] .st-key-top_header_band button[data-focus-visible] {{
            outline: 2px solid #8EC1F0 !important;
            outline-offset: 2px !important;
        }}

        /* Suppress flex-gap height on hidden <style>-only Markdown blocks */
        [data-testid="stElementContainer"]:has(style):not(:has(div.ct-hero, div.ct-card, div.ct-kpi-card, div.ct-callout, div.ct-info-card, div.ct-sidebar-risk, div.ct-coach, svg, button, input)) {{
            display: none !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        /* Full-bleed seamless navy banner (header + hero combined on Landing) */
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner {{
            background-color: {PALETTE["navy"]} !important;
            width: 100% !important;
            box-sizing: border-box !important;
            margin: 0 !important;
            /* Give the landing controls and hero a calmer top offset. */
            padding: 42px 56px 42px 56px !important;
            border-radius: 0 !important;
            border: none !important;
            border-bottom: 1px solid {PALETTE["navy_border"]} !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-landing_body_wrap {{
            width: 100% !important;
            box-sizing: border-box !important;
            padding: 36px 56px 48px 56px !important;
            margin: 0 !important;
            border: none !important;
            background: transparent !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner .st-key-top_header_band {{
            background-color: transparent !important;
            border: none !important;
            padding: 0 0 22px 0 !important;
            margin-bottom: 0 !important;
            border-radius: 0 !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner .stButton > button[kind="primary"],
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner button[data-testid="stBaseButton-primary"] {{
            background-color: {PALETTE["knob"]} !important;
            color: #FFFFFF !important;
            border: 1px solid #4A90D9 !important;
            border-radius: 999px !important;
            padding: 10px 26px !important;
            font-size: 15px !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner .stButton > button[kind="primary"] *,
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner button[data-testid="stBaseButton-primary"] * {{
            color: #FFFFFF !important;
        }}
        [data-testid="stMainBlockContainer"] .st-key-landing_full_banner .stButton > button[kind="primary"]:hover {{
            background-color: #2580D0 !important;
            border-color: #8EC1F0 !important;
        }}
        .st-key-landing_gauge_card {{
            background-color: {PALETTE["surface"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 10px !important;
            padding: 20px 22px !important;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
            height: 100% !important;
        }}

        /* KPI help text must be able to extend above the card without being clipped. */
        .ct-kpi-card {{
            overflow: visible !important;
        }}
        .ct-kpi-card .ct-kpi-top,
        .ct-kpi-card .ct-tip-wrap {{
            position: relative;
        }}
        .ct-kpi-card .ct-tip-wrap {{
            z-index: 10001;
        }}
        [data-testid="stHorizontalBlock"]:has(.st-key-landing_gauge_card) {{
            align-items: stretch !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.ct-kpi-card) {{
            align-items: stretch !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.ct-kpi-card) > [data-testid="stColumn"] {{
            display: flex !important;
            flex-direction: column !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.ct-kpi-card) [data-testid="stElementContainer"]:has(.ct-kpi-card),
        [data-testid="stHorizontalBlock"]:has(.ct-kpi-card) .stMarkdown:has(.ct-kpi-card),
        [data-testid="stHorizontalBlock"]:has(.ct-kpi-card) .ct-kpi-card {{
            height: 100% !important;
            flex: 1 1 auto !important;
        }}
        .ct-kpi-top {{
            min-height: 46px !important;
        }}
        .ct-kpi-value {{
            white-space: nowrap !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stPopover"] > button {{
            background-color: #FFFFFF !important;
            color: #101828 !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stPopover"] > button *,
        [data-testid="stPopoverBody"] *,
        [data-testid="stMainBlockContainer"] [data-testid="stExpander"] summary,
        [data-testid="stMainBlockContainer"] [data-testid="stExpander"] summary *,
        [data-testid="stMainBlockContainer"] [data-testid="stRadio"] label,
        [data-testid="stMainBlockContainer"] [data-testid="stRadio"] span,
        [data-testid="stMainBlockContainer"] [data-testid="stSelectbox"] label,
        [data-testid="stMainBlockContainer"] [data-testid="stMultiSelect"] label,
        [data-testid="stMainBlockContainer"] [data-baseweb="select"] > div,
        [data-testid="stMainBlockContainer"] [data-baseweb="select"] span,
        [data-testid="stMainBlockContainer"] [data-testid="stTable"] th,
        [data-testid="stMainBlockContainer"] [data-testid="stTable"] td {{
            color: #101828 !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stExpander"],
        [data-testid="stMainBlockContainer"] [data-testid="stExpander"] summary,
        [data-testid="stMainBlockContainer"] [data-baseweb="select"] > div,
        [data-testid="stMainBlockContainer"] [data-testid="stTable"] th,
        [data-testid="stMainBlockContainer"] [data-testid="stTable"] td {{
            background-color: #FFFFFF !important;
        }}
        [data-testid="stMainBlockContainer"] [data-baseweb="tag"] {{
            background-color: {PALETTE["tint_knob"]} !important;
            color: #164C7E !important;
        }}
        [data-testid="stMainBlockContainer"] [data-baseweb="tag"] * {{
            color: #164C7E !important;
        }}
        [data-baseweb="menu"],
        [data-baseweb="menu"] li,
        [data-baseweb="menu"] li *,
        [data-baseweb="popover"] [role="option"],
        [data-baseweb="popover"] [role="option"] * {{
            background-color: #FFFFFF !important;
            color: #101828 !important;
        }}
        [data-baseweb="menu"] li:hover,
        [data-baseweb="menu"] li:hover *,
        [data-baseweb="menu"] li[aria-selected="true"],
        [data-baseweb="menu"] li[aria-selected="true"] * {{
            background-color: {PALETTE["tint_knob"]} !important;
            color: #0F2A43 !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stTabs"] button[role="tab"] {{
            color: #4B5563 !important;
            background-color: transparent !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            color: #164C7E !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stCaptionContainer"] * {{
            color: #4B5563 !important;
        }}
        [data-testid="stTooltipContent"],
        div[data-baseweb="tooltip"] > div {{
            background-color: #101828 !important;
            color: #FFFFFF !important;
        }}
        button:focus-visible {{
            outline: 2px solid {PALETTE["knob"]} !important;
            outline-offset: 2px !important;
        }}

        /* Native st.container(border=True, key=...) cards + equal-height Overview row */
        .st-key-overview_verify_card,
        .st-key-cause_map_side_card,
        .st-key-cause_map_legend_card,
        .st-key-mc_gpu_card,
        .st-key-mc_mem_card {{
            background-color: {PALETTE["surface"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 10px !important;
            padding: 16px 20px !important;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
        }}
        .st-key-overview_verify_card {{
            min-height: 174px;
            margin-bottom: 8px;
        }}
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) {{
            align-items: stretch !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) > [data-testid="stColumn"] {{
            display: flex !important;
            flex-direction: column !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) > [data-testid="stColumn"] > div,
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) [data-testid="stElementContainer"]:has(.ct-kpi-card),
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) .stMarkdown:has(.ct-kpi-card),
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) .ct-kpi-card,
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) .st-key-overview_verify_card {{
            height: 100% !important;
            flex: 1 1 auto !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.st-key-overview_verify_card) .st-key-overview_verify_card {{
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
        }}

        /* Static HTML cards */
        .ct-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 16px 20px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            margin-bottom: 12px;
        }}

        .ct-hero {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["knob"]};
            border-radius: 10px;
            padding: 18px 22px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            margin-bottom: 16px;
        }}

        /* Equal-height KPI cards with 4px colored left border + tinted top strip */
        .ct-kpi-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left-width: 4px;
            border-left-style: solid;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            min-height: 174px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        .ct-kpi-top {{
            padding: 10px 16px;
            border-bottom: 1px solid {PALETTE["border"]};
            font-size: 14px;
            font-weight: 600;
            color: {PALETTE["text"]};
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }}
        .ct-kpi-body {{
            padding: 14px 16px;
            flex: 1;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .ct-kpi-value {{
            font-size: 38px;
            font-weight: 700;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
        }}
        .ct-kpi-sub {{
            font-size: 14px;
            color: {PALETTE["muted"]};
            margin-top: 8px;
        }}

        /* Step cards for Overview "How it works" */
        .ct-step-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["knob"]};
            border-radius: 10px;
            padding: 14px 16px;
            min-height: 132px;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }}
        .ct-step-num {{
            font-size: 13px;
            font-weight: 600;
            color: {PALETTE["knob"]};
            margin-bottom: 4px;
        }}
        .ct-step-title {{
            font-size: 15px;
            font-weight: 600;
            color: {PALETTE["text"]};
            margin-bottom: 4px;
        }}
        .ct-step-desc {{
            font-size: 14px;
            color: {PALETTE["muted"]};
            line-height: 1.4;
        }}

        /* Small rounded status chips (>= 4.5:1 contrast) */
        .ct-chip {{
            display: inline-block;
            font-size: 13px;
            font-weight: 600;
            padding: 2px 10px;
            border-radius: 999px;
            line-height: 1.4;
        }}
        .ct-chip-good {{ background: {PALETTE["tint_good"]}; color: #1E563B; border: 1px solid #B7E1C9; }}
        .ct-chip-warn {{ background: {PALETTE["tint_warn"]}; color: #7A4F0B; border: 1px solid #F3D39B; }}
        .ct-chip-danger {{ background: {PALETTE["tint_danger"]}; color: #9E2A1E; border: 1px solid #F2B8B2; }}
        .ct-chip-knob {{ background: {PALETTE["tint_knob"]}; color: #164C7E; border: 1px solid #BDD6EE; }}
        .ct-chip-symptom {{ background: {PALETTE["tint_symptom"]}; color: #374151; border: 1px solid #D1D5DB; }}

        /* Solid risk chips on the dark-navy sidebar card (higher specificity than sidebar span rule) */
        section[data-testid="stSidebar"] .ct-sidebar-risk .ct-chip-danger {{
            background-color: #C0392B !important;
            color: #FFFFFF !important;
            border: 1px solid #E57368 !important;
        }}
        section[data-testid="stSidebar"] .ct-sidebar-risk .ct-chip-warn {{
            background-color: #B7791F !important;
            color: #FFFFFF !important;
            border: 1px solid #E2A94F !important;
        }}
        section[data-testid="stSidebar"] .ct-sidebar-risk .ct-chip-good {{
            background-color: #2F855A !important;
            color: #FFFFFF !important;
            border: 1px solid #59B484 !important;
        }}

        /* Honest link breakdown info card */
        .ct-info-card {{
            background: {PALETTE["tint_knob"]};
            border: 1px solid #BDD6EE;
            border-left: 4px solid {PALETTE["knob"]};
            border-radius: 10px;
            padding: 11px 16px;
            font-size: 14px;
            color: {PALETTE["text"]};
            margin: 8px 0 14px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        /* Sidebar risk card (dark navy variant) */
        .ct-sidebar-risk {{
            background: {PALETTE["navy_soft"]};
            border: 1px solid {PALETTE["navy_border"]};
            border-radius: 10px;
            padding: 14px 16px;
            margin-top: 8px;
        }}

        .ct-coach {{
            background: {PALETTE["tint_knob"]};
            border: 1px solid #BDD6EE;
            border-left: 4px solid {PALETTE["knob"]};
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 14px;
        }}

        /* Native st.metric tabular numerals */
        [data-testid="stMetricValue"] {{
            font-size: 34px !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums !important;
            color: {PALETTE["text"]} !important;
        }}
        [data-testid="stMetricLabel"] {{
            font-size: 14px !important;
            color: {PALETTE["muted"]} !important;
        }}

        /* Callout boxes with >= 4.5:1 contrast */
        .ct-callout {{
            display: flex;
            align-items: flex-start;
            gap: 10px;
            border-radius: 10px;
            padding: 12px 16px;
            margin: 8px 0 12px 0;
            border: 1px solid {PALETTE["border"]};
            font-size: 14px;
            line-height: 1.5;
        }}
        .ct-callout-info {{ background: {PALETTE["tint_knob"]}; border-color: #BDD6EE; color: #164C7E; }}
        .ct-callout-good {{ background: {PALETTE["tint_good"]}; border-color: #B7E1C9; color: #1E563B; }}
        .ct-callout-warn {{ background: {PALETTE["tint_warn"]}; border-color: #F3D39B; color: #7A4F0B; }}
        .ct-callout-danger {{ background: {PALETTE["tint_danger"]}; border-color: #F2B8B2; color: #8E281D; }}

        /* Keyboard-focusable CSS-only tooltip */
        .ct-tip-wrap {{
            position: relative;
            display: inline-flex;
            align-items: center;
            vertical-align: middle;
        }}
        .ct-tip-btn {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 17px;
            height: 17px;
            border-radius: 999px;
            border: 1px solid #94A3B8;
            background: #FFFFFF !important;
            color: #1E293B !important;
            font-size: 11px;
            font-weight: 700;
            cursor: help;
            padding: 0;
            line-height: 1;
        }}
        .ct-tip-btn:focus {{
            outline: 2px solid {PALETTE["knob"]};
            outline-offset: 2px;
        }}
        .ct-tip-box {{
            visibility: hidden;
            opacity: 0;
            position: absolute;
            bottom: calc(100% + 6px);
            left: 50%;
            transform: translateX(-50%);
            width: 240px;
            background: #101828 !important;
            color: #FFFFFF !important;
            font-size: 13px;
            font-weight: 400;
            line-height: 1.4;
            padding: 8px 10px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(16, 24, 40, 0.22);
            z-index: 9999;
            pointer-events: none;
            transition: opacity 0.12s ease;
            text-align: left;
        }}
        .ct-tip-wrap:hover .ct-tip-box,
        .ct-tip-wrap:focus-within .ct-tip-box {{
            visibility: visible;
            opacity: 1;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig, height=380):
    """Apply clean white Plotly styling with thin light gridlines and 13px Inter text."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=PALETTE["text"]),
        plot_bgcolor=PALETTE["surface"],
        paper_bgcolor=PALETTE["surface"],
        margin=dict(l=24, r=32, t=36, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=13, color=PALETTE["text"]),
        ),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"], zerolinecolor="#CBD5E1", showline=False)
    fig.update_yaxes(gridcolor=PALETTE["border"], zerolinecolor="#CBD5E1", showline=False)
    return fig
