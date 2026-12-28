"""Find out what the classifiers rely on, and how they do on articles from elsewhere.

    python scripts/audit.py            # everything, about 15 minutes on 2 CPU cores
    python scripts/audit.py --rows 300 # a quick look

Tests
  held-out            ISOT test articles whose text is not in the training half
  reuters removed     the same articles with "(Reuters)" lines and mentions taken out
  reuters added       the same articles, with a Reuters line put on the fake ones
  other sources       a different dataset, never used for training

Results go to reports/audit.json, which the app and the README quote.
"""

import argparse
import io
import json
import re
import sys
import unicodedata
from math import sqrt
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from veritas.model import load  # noqa: E402
from veritas.textprep import DATELINE, OUTLET, clean  # noqa: E402

# 6,335 articles collected by George McIntire, half from US news outlets.
EXTERNAL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"


def key(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())[:300]


def tidy(frame):
    """Drop very short texts and repeats, judged on the cleaned text."""
    frame = frame.dropna(subset=["text"]).copy()
    cleaned = frame["text"].map(clean)
    frame = frame[cleaned.str.split().str.len() >= 20]
    return frame.assign(key=cleaned.map(key)).drop_duplicates("key")


def load_isot():
    fake = pd.read_csv(ROOT / "data" / "Fake.csv").assign(label=0)
    real = pd.read_csv(ROOT / "data" / "True.csv").assign(label=1)
    rows = pd.concat([fake, real], ignore_index=True)[["text", "label"]].dropna(subset=["text"]).reset_index(drop=True)
    train, test = train_test_split(rows, test_size=0.2, random_state=42, stratify=rows["label"])
    train, test = tidy(train), tidy(test)
    return train, test[~test["key"].isin(set(train["key"]))]


def load_external(seen):
    response = requests.get(EXTERNAL, timeout=120)
    response.raise_for_status()
    rows = pd.read_csv(io.BytesIO(response.content))
    rows = tidy(pd.DataFrame({"text": rows["text"], "label": (rows["label"] == "REAL").astype(int)}))
    return rows[~rows["key"].isin(seen)]


def sample(rows, size):
    each = [group.sample(min(size // 2, len(group)), random_state=42) for _, group in rows.groupby("label")]
    return pd.concat(each).reset_index(drop=True)


def share(hits, total, z=1.96):
    p = hits / total
    scale = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / scale
    spread = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return {"hits": int(hits), "total": int(total), "rate": p, "low": max(0, centre - spread), "high": min(1, centre + spread)}


def without_reuters(text):
    return OUTLET.sub("", DATELINE.sub("", text, count=1))


def score(classifier, texts, labels):
    probability = classifier.probability_real(list(texts))
    right = (probability >= 0.5).astype(int) == labels
    sure = abs(probability - 0.5) >= 0.4
    return {
        "accuracy": share(right.sum(), len(labels)),
        "real_recognized": share(right[labels == 1].sum(), (labels == 1).sum()),
        "fake_recognized": share(right[labels == 0].sum(), (labels == 0).sum()),
        "right_when_over_90_percent_sure": share(right[sure].sum(), sure.sum()) if sure.any() else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=2000, help="articles per dataset, half real and half fake")
    args = parser.parse_args()

    train, test = load_isot()
    external = load_external(set(train["key"]) | set(test["key"]))
    marked = {
        name: float(rows["text"].str[:200].str.contains("(Reuters)", regex=False).mean())
        for name, rows in (("real", train[train["label"] == 1]), ("fake", train[train["label"] == 0]))
    }
    held, other = sample(test, args.rows), sample(external, args.rows)
    added = [text if label else "WASHINGTON (Reuters) - " + text for text, label in zip(held["text"], held["label"], strict=True)]
    sets = {
        "held-out": (held["text"], held["label"].to_numpy()),
        "reuters removed": (held["text"].map(without_reuters), held["label"].to_numpy()),
        "reuters added": (added, held["label"].to_numpy()),
        "other sources": (other["text"], other["label"].to_numpy()),
    }
    report = {"share_with_reuters_line": marked, "available": {"held-out": len(test), "other sources": len(external)}, "models": {}}
    for name in ("original", "robust"):
        classifier = load(name)
        report["models"][name] = {}
        for title, (texts, labels) in sets.items():
            result = report["models"][name][title] = score(classifier, texts, labels)
            print(f"{name:<9}{title:<17}accuracy {result['accuracy']['rate']:.1%}  real {result['real_recognized']['rate']:.1%}  fake {result['fake_recognized']['rate']:.1%}", flush=True)
    (ROOT / "reports" / "audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("Wrote reports/audit.json")


if __name__ == "__main__":
    main()
