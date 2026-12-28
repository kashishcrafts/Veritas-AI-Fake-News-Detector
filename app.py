"""Veritas: a fake-news classifier, and an audit of what it really learned."""

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from glass_theme import AMBER, COOL, EMBER, apply_theme, style_chart
from veritas import articles, batch, explain, model

st.set_page_config(page_title="Veritas, a fake-news classifier under audit", layout="wide")
apply_theme()

AUDIT = json.loads((Path(__file__).parent / "reports" / "audit.json").read_text(encoding="utf-8"))
TESTS = {
    "held-out": "Same dataset, unseen articles",
    "reuters removed": "Reuters line removed",
    "reuters added": "Reuters line added to fakes",
    "other sources": "Articles from other sources",
}
# Written for this demo. Neither describes a real event.
SAMPLES = {
    "News style": (
        "The finance ministry on Tuesday announced revised rules for digital payments that will require banks to improve "
        "fraud monitoring and settle customer disputes within 30 days, officials said. The rules take effect in April and "
        "apply to all licensed lenders, according to a statement from the ministry. Two industry groups said they were "
        "reviewing the text and would respond next week."
    ),
    "Tabloid style": (
        "You will not believe what these people just did. In a move that has everyone furious, the so-called experts got "
        "caught red-handed hiding the truth from the American people yet again. This is absolutely disgusting and they "
        "know it. Watch the video below and share it before they take it down, because the media will never tell you this."
    ),
}


@st.cache_resource(show_spinner="Loading the model")
def classifier(name):
    return model.load(name)


@st.cache_data(show_spinner="Reading", max_entries=100)
def influence(text):
    """Cached because Streamlit reruns the page on every click, and this takes about 100 model runs."""
    return explain.word_influence(classifier("robust"), text)


def verdict(score):
    side = "real" if score >= 0.5 else "fake"
    sure = max(score, 1 - score)
    return side, "over 99% sure" if sure > 0.99 else f"{sure:.0%} sure"


def pct(entry):
    return f"{entry['rate']:.0%}"


def show_words(words):
    top = max((abs(value) for _, value in words), default=0) or 1
    parts = []
    for word, value in words:
        strength = abs(value) / top
        color = "143, 176, 255" if value > 0 else "255, 106, 43"
        style = f"background: rgba({color}, {strength * 0.75:.2f})" if strength > 0.12 else ""
        parts.append(f'<span style="{style}; border-radius: 4px; padding: .1em .2em" title="{value:+.3f}">{html.escape(word)}</span>')
    st.markdown(f'<div class="card" style="line-height: 1.9">{" ".join(parts)}</div>', unsafe_allow_html=True)


outside = AUDIT["models"]["robust"]["other sources"]["accuracy"]
removed = AUDIT["models"]["original"]["reuters removed"]["real_recognized"]

st.title("The model that only looked for one word")
st.markdown(
    f'<p class="lede">This fake-news classifier scored 99.95% on its own dataset. Then I took the word "Reuters" out of the articles, and it '
    f"recognized {removed['rate']:.1%} of the real ones. Retraining fixed that. On articles from other sources, the new model is still right "
    f"only {pct(outside)} of the time, which is no better than guessing.</p>",
    unsafe_allow_html=True,
)

check, trick, audit, many = st.tabs(["Check an article", "Fool the original", "The audit", "Check a file"])

with check:
    st.session_state.setdefault("article", SAMPLES["News style"])
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        buttons = st.columns(len(SAMPLES) + 1)
        for column, (name, text) in zip(buttons, SAMPLES.items()):
            column.button(name, key=f"sample-{name}", on_click=lambda t=text: st.session_state.update(article=t), width="stretch")
        with st.expander("Load from a web address"), st.form("fetch", border=False):
            address = st.text_input("Web address of an article")
            if st.form_submit_button("Get the text"):
                try:
                    st.session_state["article"] = articles.fetch(address)["text"]
                except articles.ArticleError as error:
                    st.error(str(error))
        text = st.text_area("Article text", key="article", height=260, max_chars=50_000)
        st.caption(f"The model reads the first {model.MAX_TOKENS} tokens, about 90 words.")
    with right:
        if len(text.split()) < 20:
            st.info("Paste at least 20 words. Shorter text does not give the model enough to go on.")
        else:
            score, words = influence(text)
            if score is None:
                st.info("Nothing was left after removing links and credits. Paste more of the article.")
            else:
                side, sure = verdict(score)
                st.metric("Reads more like the", f"{side} articles", sure, delta_color="off", delta_arrow="off")
                st.progress(score, text="Fake on the left, real on the right")
                st.warning(
                    f"This judges writing style, not truth. On articles from other sources it was right {pct(outside)} of the time, no better than "
                    "guessing, so do not use it to decide what to believe."
                )
    if len(text.split()) >= 20 and score is not None:
        st.subheader("Which words mattered")
        st.caption("Each word was left out once and the text scored again. Blue pushed towards real, orange towards fake. Hover for the size of the change.")
        show_words(words)

with trick:
    st.subheader("Add one line and watch the original change its mind")
    base = st.radio("Start from", list(SAMPLES), index=1, horizontal=True)
    line = st.toggle('Put "WASHINGTON (Reuters) - " in front', value=True)
    story = ("WASHINGTON (Reuters) - " if line else "") + SAMPLES[base]
    st.markdown(f'<div class="card"><p>{html.escape(story)}</p></div>', unsafe_allow_html=True)
    for column, (name, title) in zip(st.columns(2, gap="large"), {"original": "Original model", "robust": "Retrained model"}.items()):
        side, sure = verdict(float(classifier(name).probability_real([story])[0]))
        column.metric(title, side.capitalize(), sure, delta_color="off", delta_arrow="off")
    marked = AUDIT["share_with_reuters_line"]
    st.write(
        f"In the training data, {marked['real']:.0%} of the real articles start with a Reuters line and {marked['fake']:.0%} of the fake ones do. "
        "Looking for that line was the easiest way to score well, so that is what the model learned."
    )

with audit:
    st.subheader("Share of articles classified correctly")
    figure = go.Figure()
    for name, title, color in (("original", "Original", EMBER), ("robust", "Retrained", COOL)):
        results = [AUDIT["models"][name][test]["accuracy"] for test in TESTS]
        figure.add_bar(
            name=title, x=list(TESTS.values()), y=[r["rate"] for r in results], marker_color=color,
            text=[f"{r['rate']:.0%}" for r in results], textposition="inside", insidetextanchor="start", textfont={"size": 16, "color": "#060a1f"},
            error_y={"type": "data", "symmetric": False, "array": [r["high"] - r["rate"] for r in results],
                     "arrayminus": [r["rate"] - r["low"] for r in results], "color": "#f5f7ff", "thickness": 1.5},
        )
    figure.add_hline(y=0.5, line_dash="dot", line_color=AMBER, annotation_text="Guessing", annotation_position="top left", annotation_font_color="#f5f7ff")
    figure.update_layout(barmode="group", height=430, yaxis={"tickformat": ".0%", "range": [0, 1.05]}, margin={"l": 50, "r": 20, "t": 30, "b": 60},
                         legend={"orientation": "h", "y": 1.12})
    st.plotly_chart(style_chart(figure), width="stretch")
    st.caption("Thin lines show 95% confidence intervals. Every test set is half real and half fake.")
    st.dataframe(pd.DataFrame([
        {
            "Model": title, "Test": TESTS[test], "Articles": r["accuracy"]["total"], "Correct": f"{r['accuracy']['rate']:.1%}",
            "Real recognized": f"{r['real_recognized']['rate']:.1%}", "Fake recognized": f"{r['fake_recognized']['rate']:.1%}",
            "Correct when over 90% sure": f"{r['right_when_over_90_percent_sure']['rate']:.1%}" if r["right_when_over_90_percent_sure"] else "never that sure",
        }
        for name, title in (("original", "Original"), ("robust", "Retrained")) for test, r in AUDIT["models"][name].items()
    ]), hide_index=True, width="stretch")
    st.subheader("How it was tested")
    st.write(
        "Both models were trained on the ISOT dataset. Test articles whose text also appears in the training half were removed first. "
        "The other-sources test uses a separate public collection that neither model has seen, again without repeats."
    )

with many:
    st.subheader("Score a CSV file")
    upload = st.file_uploader("CSV with one article per row", type="csv", max_upload_size=10)
    if upload:
        try:
            table = pd.read_csv(upload, nrows=batch.MAX_ROWS)
        except (ValueError, UnicodeDecodeError):
            st.error("That file could not be read as CSV. Save it as UTF-8 CSV and try again.")
            st.stop()
        columns = batch.text_columns(table)
        if not columns:
            st.error("That file has no text column.")
            st.stop()
        column = st.selectbox("Column with the article text", columns)
        st.caption(f"Up to {batch.MAX_ROWS} rows are scored. Rows under 20 words are skipped.")
        if st.button("Score the articles", type="primary"):
            with st.spinner("Scoring"):
                scored = batch.score_table(classifier("robust"), table, column)
            counts = scored["resembles"].value_counts()
            for place, name in zip(st.columns(3), ("real", "fake", "too short")):
                place.metric("Too short" if name == "too short" else f"Reads like {name}", int(counts.get(name, 0)))
            st.dataframe(scored, hide_index=True, width="stretch")
            st.download_button("Download results", batch.safe_csv(scored), "veritas-results.csv", "text/csv")

st.markdown(
    '<p class="footer">Built by Kashish Shaikh. <a href="https://github.com/kashishcrafts/Veritas-AI-Fake-News-Detector">Code and method on GitHub</a></p>',
    unsafe_allow_html=True,
)
