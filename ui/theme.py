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
            max-width: 1120px;
            padding-top: 1.25rem;
            padding-bottom: 3rem;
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

        /* Top navy header band styled via st.container(key="top_header_band") */
        .st-key-top_header_band {{
            background-color: {PALETTE["navy"]} !important;
            border-radius: 10px !important;
            padding: 18px 22px 14px 22px !important;
            margin-bottom: 18px !important;
            border: 1px solid {PALETTE["navy_border"]} !important;
        }}
        .st-key-top_header_band p,
        .st-key-top_header_band span,
        .st-key-top_header_band label {{
            color: #F8FAFC;
        }}
        /* Segmented switch & pill nav inside the dark-navy top band */
        .st-key-top_header_band [data-baseweb="button-group"] button,
        .st-key-top_header_band [data-testid="stPills"] button,
        .st-key-top_header_band [data-testid="stSegmentedControl"] button {{
            background-color: transparent !important;
            color: #E2E8F0 !important;
            border: 1px solid #355C82 !important;
            border-radius: 8px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
        }}
        .st-key-top_header_band [data-baseweb="button-group"] button:hover,
        .st-key-top_header_band [data-testid="stPills"] button:hover,
        .st-key-top_header_band [data-testid="stSegmentedControl"] button:hover {{
            background-color: {PALETTE["navy_soft"]} !important;
            color: #FFFFFF !important;
            border-color: #93C5FD !important;
        }}
        .st-key-top_header_band [data-baseweb="button-group"] button[aria-checked="true"],
        .st-key-top_header_band [data-baseweb="button-group"] button[aria-pressed="true"],
        .st-key-top_header_band [data-testid="stPills"] button[aria-selected="true"],
        .st-key-top_header_band [data-testid="stPills"] button[kind="pillsActive"],
        .st-key-top_header_band [data-testid="stSegmentedControl"] button[aria-checked="true"] {{
            background-color: #FFFFFF !important;
            color: {PALETTE["navy"]} !important;
            border-color: #FFFFFF !important;
            font-weight: 600 !important;
        }}

        /* Main-area button hierarchy */
        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] {{
            background-color: {PALETTE["knob"]} !important;
            color: #FFFFFF !important;
            border: 1px solid {PALETTE["knob"]} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover {{
            background-color: #16568E !important;
            border-color: #16568E !important;
        }}
        [data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"] {{
            background-color: {PALETTE["surface"]} !important;
            color: {PALETTE["knob"]} !important;
            border: 1px solid {PALETTE["knob"]} !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }}
        [data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"]:hover {{
            background-color: {PALETTE["tint_knob"]} !important;
        }}
        button:focus-visible {{
            outline: 2px solid {PALETTE["knob"]} !important;
            outline-offset: 2px !important;
        }}

        /* Native st.container(border=True, key=...) cards */
        .st-key-overview_verify_card,
        .st-key-cause_map_side_card,
        .st-key-cause_map_legend_card {{
            background-color: {PALETTE["surface"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 10px !important;
            padding: 16px 20px !important;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
        }}
        .st-key-overview_verify_card {{
            min-height: 174px;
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

        /* Small rounded status chips */
        .ct-chip {{
            display: inline-block;
            font-size: 13px;
            font-weight: 600;
            padding: 2px 10px;
            border-radius: 999px;
            line-height: 1.4;
        }}
        .ct-chip-good {{ background: {PALETTE["tint_good"]}; color: {PALETTE["good"]}; border: 1px solid #B7E1C9; }}
        .ct-chip-warn {{ background: {PALETTE["tint_warn"]}; color: {PALETTE["warn"]}; border: 1px solid #F3D39B; }}
        .ct-chip-danger {{ background: {PALETTE["tint_danger"]}; color: {PALETTE["danger"]}; border: 1px solid #F2B8B2; }}
        .ct-chip-knob {{ background: {PALETTE["tint_knob"]}; color: {PALETTE["knob"]}; border: 1px solid #BDD6EE; }}
        .ct-chip-symptom {{ background: {PALETTE["tint_symptom"]}; color: {PALETTE["symptom"]}; border: 1px solid #D1D5DB; }}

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
            background: #FFFFFF;
            color: #334155;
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
            background: #101828;
            color: #FFFFFF;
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
