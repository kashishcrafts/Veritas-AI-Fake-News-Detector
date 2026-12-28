import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from veritas import articles, batch, explain, model  # noqa: E402
from veritas.textprep import clean  # noqa: E402

STORY = (
    "You will not believe what these people just did. In a move that has everyone furious, the so-called experts got "
    "caught red-handed hiding the truth from the American people yet again. This is absolutely disgusting and they know it."
)
LINE = "WASHINGTON (Reuters) - "


@pytest.mark.parametrize("raw,expected", [
    ("WASHINGTON (Reuters) - The senate voted.", "the senate voted."),
    ("LONDON/PARIS (Reuters) \u2014 Leaders met, Reuters reported.", "leaders met, reported."),
    ("They said so. Featured image via Somebody/Getty", "they said so."),
    ("See https://t.co/abc and pic.twitter.com/x now @user", "see and now"),
])
def test_clean_removes_publisher_marks(raw, expected):
    assert clean(raw).replace(" ,", ",") == expected


def test_a_reuters_line_flips_the_original_but_not_the_retrained_model():
    before, after = model.load("original").probability_real([STORY, LINE + STORY])
    assert before < 0.5 < after
    before, after = model.load("robust").probability_real([STORY, LINE + STORY])
    assert before == pytest.approx(after)


def test_batching_does_not_change_scores():
    classifier = model.load()
    texts = [STORY, STORY[:150], "The ministry said on Tuesday that the new rules take effect in April for all banks. " * 3]
    together = classifier.probability_real(texts)
    alone = [classifier.probability_real([text])[0] for text in texts]
    assert together == pytest.approx(alone, abs=0.05)


def test_word_influence_covers_the_words_read():
    score, words = explain.word_influence(model.load(), STORY)
    assert 0 <= score <= 1
    assert [word for word, _ in words] == clean(STORY).split()


def test_empty_text_has_no_explanation():
    assert explain.word_influence(model.load(), "https://example.com") == (None, [])


def test_table_scoring_skips_short_rows():
    table = pd.DataFrame({"id": [1, 2, 3], "body": [STORY, "too short", None]})
    assert batch.text_columns(table) == ["body"]
    result = batch.score_table(model.load(), table, "body")
    assert result["resembles"].tolist()[1:] == ["too short", "too short"]
    assert 0 <= result["score_real"][0] <= 1


def test_exported_cells_cannot_be_formulas():
    assert "'=1+1" in batch.safe_csv(pd.DataFrame({"a": ["=1+1"]}))


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "http://127.0.0.1/", "http://localhost:80/", "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/", "http://[::1]/", "https://example.com:8080/", "not a url",
    "http://[bad", "https://example.com:99999/",
])
def test_private_and_malformed_addresses_are_refused(url):
    with pytest.raises(articles.ArticleError):
        articles.check_public(url)


def test_article_text_is_extracted():
    page = f"<title>T</title><nav><p>{'menu ' * 30}</p></nav><article><p>{STORY}</p><p>{STORY}</p></article>"
    found = articles.extract(page)
    assert found["title"] == "T" and "menu" not in found["text"] and STORY[:30] in found["text"]


def test_published_article_text_beats_the_subscription_banner():
    banner = f"<div><p>{'Log in to read this story with your subscription. ' * 9}</p></div>"
    data = json.dumps({"@graph": [{"@type": "WebPage"}, {"@type": "NewsArticle", "articleBody": f"{STORY} {STORY}"}]})
    page = f'<script type="application/ld+json">{{broken</script><script type="application/ld+json">{data}</script>{banner}'
    assert articles.extract(page)["text"].startswith(STORY[:30])


def test_the_longest_article_on_the_page_is_used():
    page = f"<article><p>{'A short teaser for another story. ' * 2}</p></article><article><p>{STORY}</p><p>{STORY}</p></article>"
    assert articles.extract(page)["text"].startswith(STORY[:30])


def test_every_tab_of_the_app_renders():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Check an article", "Fool the original", "The audit", "Check a file"]
    app.text_area(key="article").set_value("short").run()
    assert not app.exception


def test_audit_file_is_complete():
    audit = json.loads((ROOT / "reports" / "audit.json").read_text(encoding="utf-8"))
    for name in ("original", "robust"):
        assert set(audit["models"][name]) == {"held-out", "reuters removed", "reuters added", "other sources"}
