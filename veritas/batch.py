"""Batch CSV analysis.

A maximum gives a quick way to score many headlines at once. The heavy
per-row inference runs in a plain loop; a future improvement would batch
tokenization for speed.
"""

import pandas as pd

from veritas.inference import analyze_sentiment, get_risk_profile, run_inference


def detect_text_columns(df: pd.DataFrame) -> list[str]:
    """Returns object columns ordered by average text length, longest first.

    The average length heuristic is a cheap stand-in for "which column holds
    article text". It is intentionally rough because uploaded CSVs vary.
    """

    object_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not object_cols:
        return []

    scored = []
    for c in object_cols:
        series = df[c].dropna().astype(str)
        if series.empty:
            continue
        avg_len = float(series.str.len().mean())
        scored.append((c, avg_len))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored]


def run_batch_analysis(df: pd.DataFrame, text_col: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    total = int(len(df))
    for idx, raw_text in enumerate(df[text_col].fillna("").astype(str).tolist()):
        text = raw_text.strip()
        if not text:
            rows.append(
                {
                    "Prediction": "n/a",
                    "Confidence Score": 0.0,
                    "Real Probability": 0.0,
                    "Fake Probability": 0.0,
                    "Sentiment": "n/a",
                    "Risk Level": "n/a",
                }
            )
            continue

        result = run_inference(text)
        sentiment = analyze_sentiment(text)
        risk_level, _ = get_risk_profile(result["prediction"], result["fake_probability"])

        rows.append(
            {
                "Prediction": result["label"],
                "Confidence Score": round(float(result["confidence"]), 2),
                "Real Probability": round(float(result["real_probability"]), 2),
                "Fake Probability": round(float(result["fake_probability"]), 2),
                "Sentiment": sentiment["label"],
                "Risk Level": risk_level,
            }
        )

    out = df.copy()
    for key in rows[0].keys() if rows else []:
        out[key] = [r[key] for r in rows]

    summary = {
        "total": total,
        "real_count": int((out["Prediction"] == "Real News").sum()) if "Prediction" in out else 0,
        "fake_count": int((out["Prediction"] == "Fake News").sum()) if "Prediction" in out else 0,
        "avg_confidence": float(out["Confidence Score"].mean()) if "Confidence Score" in out and total else 0.0,
    }
    return out, summary
