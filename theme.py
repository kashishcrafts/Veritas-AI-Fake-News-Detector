"""Newsprint look for the app. Call apply_theme() after set_page_config."""

import streamlit as st

PAPER = "#fcd5c0"
INK = "#1d1210"
REAL = "#0a4bb5"
FAKE = "#b01212"

CSS = """
<style>
@import url("https://cdn.jsdelivr.net/npm/@fontsource/source-serif-4@5/latin-400.css");
@import url("https://cdn.jsdelivr.net/npm/@fontsource/source-serif-4@5/latin-900.css");
@import url("https://cdn.jsdelivr.net/npm/@fontsource/public-sans@5/latin-400.css");
@import url("https://cdn.jsdelivr.net/npm/@fontsource/public-sans@5/latin-600.css");

.stApp, .stApp p, .stApp label, .stApp button, .stApp input { font-family: "Public Sans", system-ui, sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.5rem; max-width: 1180px; }

h1, h2, h3, div[data-testid="stMetricValue"] {
    font-family: "Source Serif 4", Georgia, serif !important;
    font-weight: 900 !important;
    letter-spacing: -.035em;
}
h1 { font-size: clamp(2.7rem, 7.5vw, 6rem) !important; line-height: .94 !important; max-width: 13ch; }
h3 { font-size: 1.8rem !important; }
.lede { font-family: "Source Serif 4", Georgia, serif !important; font-size: 1.25rem; line-height: 1.5; max-width: 62ch; margin: 1rem 0 1.5rem; }

div[data-testid="stMetric"] { border-top: 4px solid #1d1210; padding-top: .6rem; }
div[data-testid="stMetricValue"] { font-size: 2.6rem; }
div[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: normal; }
.card { border-top: 1px solid #1d1210; border-bottom: 1px solid #1d1210; padding: 1.25rem 0; margin: 1rem 0; }
.card, .card p, textarea { font-family: "Source Serif 4", Georgia, serif !important; font-size: 1.15rem !important; line-height: 1.6 !important; }
.card p { margin: 0; max-width: 62ch; }

div[data-baseweb="base-input"], div[data-baseweb="select"] > div, textarea { background: #fff1e8 !important; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 0; border: 1px solid #1d1210; background: transparent; color: #1d1210; min-height: 2.75rem;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button,
.stButton > button:hover, .stDownloadButton > button:hover { background: #1d1210; border-color: #1d1210; color: #fcd5c0; }
.footer { border-top: 4px double #1d1210; margin-top: 2.5rem; padding-top: 1rem; }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def style_chart(fig):
    """Let the paper show through, and draw the chart in ink."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": INK, "family": "Public Sans, sans-serif"})
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont_color=INK)
    fig.update_yaxes(gridcolor="rgba(29,18,16,.25)", zeroline=False, tickfont_color=INK)
    return fig
