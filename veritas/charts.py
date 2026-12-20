"""Plotly figures used by the dashboard."""

import plotly.graph_objects as go


def build_probability_chart(real_probability: float, fake_probability: float):
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Real", "Fake"],
                values=[real_probability, fake_probability],
                hole=0.72,
                sort=False,
                marker={
                    "colors": ["#4f8cff", "#f97316"],
                    "line": {"color": "rgba(15, 23, 42, 0.95)", "width": 2},
                },
                textinfo="label+percent",
                textfont={"color": "#e5eefb", "size": 14},
                hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font=dict(color="#e5eefb", family="Inter, sans-serif"),
    )
    return fig


def build_trust_score_gauge(trust_score: float, theme_mode: str):
    bar_color = "#4f8cff" if theme_mode == "Dark" else "#2563eb"
    text_color = "#e5eefb" if theme_mode == "Dark" else "#0f172a"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(trust_score),
            number={"suffix": "%", "font": {"size": 38, "color": text_color}},
            title={"text": "Trust Score", "font": {"size": 16, "color": text_color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "rgba(148,163,184,0.35)"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(239, 68, 68, 0.25)"},
                    {"range": [40, 70], "color": "rgba(249, 115, 22, 0.25)"},
                    {"range": [70, 100], "color": "rgba(34, 197, 94, 0.20)"},
                ],
                "threshold": {"line": {"color": "rgba(148,163,184,0.55)", "width": 2}, "value": float(trust_score)},
            },
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(t=30, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_color, family="Inter, sans-serif"),
        transition={"duration": 450},
    )
    return fig
