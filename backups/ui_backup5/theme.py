"""Design system tokens, CSS injection, and Plotly chart template for CausalTwin."""
import streamlit as st

PALETTE = {
    "bg": "#F6F7F9",
    "surface": "#FFFFFF",
    "border": "#E4E7EC",
    "text": "#101828",
    "muted": "#667085",
    "knob": "#1F4E79",       # brand & knobs you control
    "danger": "#C0392B",     # danger / failure / wrong answer
    "warn": "#B7791F",       # warning / elevated
    "good": "#2F855A",       # correct / good
    "symptom": "#98A2B3",    # warning-sign sensors (symptoms)
    "unused": "#D0D5DD",     # unused sensors
    "tint_good": "#ECFDF3",
    "tint_danger": "#FEF3F2",
    "tint_warn": "#FFFAEB",
    "tint_info": "#EFF4FA",
}


def inject_css():
    """Inject light-theme CSS with Inter font, 8px spacing grid, and accessible tooltips."""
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

        /* Main container width ~1100px, left-aligned */
        .block-container {{
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}

        h1, h2, h3, h4 {{
            font-weight: 600 !important;
            color: {PALETTE["text"]} !important;
            letter-spacing: -0.015em;
            text-align: left;
        }}

        p, li {{
            font-size: 15px;
            line-height: 1.55;
            color: {PALETTE["text"]};
            text-align: left;
        }}

        /* Hide Deploy button, footer, and menu chrome */
        #MainMenu, footer, .stDeployButton, [data-testid="stDeployButton"] {{
            display: none !important;
            visibility: hidden !important;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["surface"]};
            border-right: 1px solid {PALETTE["border"]};
        }}

        /* Cards & containers */
        .ct-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 16px 20px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
            margin-bottom: 12px;
        }}

        .ct-hero {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["knob"]};
            border-radius: 10px;
            padding: 20px 24px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
            margin-bottom: 16px;
        }}

        .ct-coach {{
            background: {PALETTE["tint_info"]};
            border: 1px solid #C7D7EA;
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 16px;
        }}

        .ct-kpi-label {{
            font-size: 14px;
            font-weight: 500;
            color: {PALETTE["muted"]};
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 6px;
        }}

        .ct-kpi-value {{
            font-size: 38px;
            font-weight: 600;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
            color: {PALETTE["text"]};
        }}

        .ct-kpi-sub {{
            font-size: 14px;
            color: {PALETTE["muted"]};
            margin-top: 8px;
        }}

        /* Native st.metric tabular numerals */
        [data-testid="stMetricValue"] {{
            font-size: 36px !important;
            font-weight: 600 !important;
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
        .ct-callout-info {{ background: {PALETTE["tint_info"]}; border-color: #C7D7EA; color: #163A59; }}
        .ct-callout-good {{ background: {PALETTE["tint_good"]}; border-color: #ABEFC6; color: #1E563B; }}
        .ct-callout-warn {{ background: {PALETTE["tint_warn"]}; border-color: #FEDF89; color: #7A4F0B; }}
        .ct-callout-danger {{ background: {PALETTE["tint_danger"]}; border-color: #FECDCA; color: #912018; }}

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
            border: 1px solid #98A2B3;
            background: #FFFFFF;
            color: #475467;
            font-size: 11px;
            font-weight: 600;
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
            box-shadow: 0 4px 12px rgba(16, 24, 40, 0.18);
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

        /* Compact badge */
        .ct-badge {{
            display: inline-block;
            font-size: 12px;
            font-weight: 500;
            padding: 2px 8px;
            border-radius: 999px;
            border: 1px solid {PALETTE["border"]};
            background: {PALETTE["bg"]};
            color: {PALETTE["muted"]};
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
    fig.update_xaxes(gridcolor=PALETTE["border"], zerolinecolor="#D0D5DD", showline=False)
    fig.update_yaxes(gridcolor=PALETTE["border"], zerolinecolor="#D0D5DD", showline=False)
    return fig

