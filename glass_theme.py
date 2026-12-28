"""Glass look shared by my hosted Streamlit apps. Call apply_theme() after set_page_config."""

import streamlit as st

INK = "#060a1f"
EMBER = "#ff6a2b"
AMBER = "#ffc27a"
COOL = "#8fb0ff"

CSS = """
<style>
@import url("https://cdn.jsdelivr.net/npm/@fontsource/redaction@6/latin-400.css");

.stApp {
    background:
        radial-gradient(60vw 50vh at 88% 4%, rgba(255, 90, 31, .60), transparent 70%),
        radial-gradient(50vw 55vh at 70% 22%, rgba(168, 18, 52, .55), transparent 72%),
        radial-gradient(75vw 80vh at 20% 75%, rgba(24, 56, 210, .60), transparent 72%),
        #060a1f;
    background-attachment: fixed;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.5rem; max-width: 1120px; }

h1, h2, h3, .display {
    font-family: "Redaction", Georgia, serif !important;
    font-weight: 400 !important;
    letter-spacing: -.02em;
}
h1, .display { font-size: clamp(2.6rem, 6vw, 4.6rem) !important; line-height: 1 !important; }
h3 { font-size: 1.7rem !important; }
.lede { color: #d5dcf5; font-size: 1.1rem; max-width: 60ch; margin: .75rem 0 2rem; }

section[data-testid="stSidebar"], div[data-testid="stMetric"], div[data-testid="stExpander"],
div[data-testid="stPlotlyChart"], div[data-testid="stFileUploaderDropzone"],
div[data-testid="stChatMessage"], div[data-testid="stChatInput"] > div, .card, .source-card {
    background: rgba(9, 14, 44, .46) !important;
    -webkit-backdrop-filter: blur(24px) saturate(160%);
    backdrop-filter: blur(24px) saturate(160%);
    border: 1px solid rgba(255, 255, 255, .18) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .28);
    border-radius: 20px;
}
section[data-testid="stSidebar"] { border-radius: 0; }
div[data-testid="stMetric"] { padding: 1rem 1.25rem; }
div[data-testid="stMetricValue"] {
    font-family: "Redaction", Georgia, serif;
    font-size: 2.1rem;
}
div[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: normal; }
div[data-testid="stPlotlyChart"] { padding: .75rem; overflow: hidden; }
.card { padding: 1.25rem 1.5rem; margin: 1rem 0; }
.card p { color: #d5dcf5; margin: 0; }
.source-card { padding: .75rem 1rem; margin: .5rem 0; }

div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, textarea {
    background: rgba(255, 255, 255, .08) !important;
    border-color: rgba(255, 255, 255, .18) !important;
}
div[data-testid="stBottom"] > div, div[data-testid="stBottomBlockContainer"] { background: transparent !important; }
div[data-testid="stChatInput"] textarea, div[data-testid="stChatInput"] div[data-baseweb] { background: transparent !important; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, .28);
    background: rgba(255, 255, 255, .10);
    color: #f5f7ff;
    min-height: 3rem;
    padding: 0 1.5rem;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button {
    background: #ffc27a; border-color: #ffc27a; color: #060a1f; font-weight: 600;
}
.stButton > button:hover, .stDownloadButton > button:hover { background: #f5f7ff; border-color: #f5f7ff; color: #060a1f; }
.footer { color: #aeb9de; font-size: .9rem; margin-top: 2.5rem; }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def style_chart(fig):
    """Clear Plotly's own background so the glass shows through."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#f5f7ff")
    fig.update_xaxes(gridcolor="rgba(255,255,255,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.12)", zeroline=False)
    return fig
