"""Prediction and supporting analysis signals.

Everything here consumes text and returns plain dictionaries that the UI
renders. The distill is the only heavyweight piece; the rest are cheap
lexicon or arithmetic helpers.
"""

import torch

from veritas.classifier import model, tokenizer

SUSPICIOUS_TERMS = {
    "shocking",
    "breaking",
    "miracle",
    "secret",
    "leaked",
    "exclusive",
    "guaranteed",
    "instant",
    "cure",
    "unbelievable",
    "viral",
    "urgent",
    "scandal",
    "hoax",
    "conspiracy",
    "exposed",
    "banned",
    "anonymous",
    "sensational",
    "clickbait",
    "alarming",
}

SOURCE_CREDIBILITY = {
    "reuters": (95, "Very High", "Reuters is widely regarded as a high-reliability wire service with strong editorial standards."),
    "associated press": (94, "Very High", "The Associated Press (AP) is known for rigorous reporting standards and broad newsroom review."),
    "ap": (94, "Very High", "The Associated Press (AP) is known for rigorous reporting standards and broad newsroom review."),
    "bbc": (92, "High", "BBC is generally considered a high-credibility outlet with established editorial governance."),
    "the guardian": (86, "High", "The Guardian is a major outlet with editorial oversight, though coverage may vary by topic."),
    "nytimes": (88, "High", "The New York Times typically has strong editorial processes and corrections policies."),
    "new york times": (88, "High", "The New York Times typically has strong editorial processes and corrections policies."),
    "cnn": (84, "High", "CNN is a major outlet; credibility can vary by segment, but it generally follows newsroom standards."),
    "al jazeera": (82, "Medium", "Al Jazeera is a large network; credibility can vary by region and topic."),
    "blog": (58, "Low", "Unverified blogs can vary significantly in quality. Cross-check claims with reputable sources."),
    "facebook": (52, "Low", "Social posts may be unverified. Validate with trusted outlets and original sources."),
    "twitter": (52, "Low", "Social posts may be unverified. Validate with trusted outlets and original sources."),
    "x": (52, "Low", "Social posts may be unverified. Validate with trusted outlets and original sources."),
}

SENTIMENT_POSITIVE = {
    "growth",
    "strong",
    "improve",
    "improved",
    "success",
    "successful",
    "positive",
    "benefit",
    "benefits",
    "stable",
    "stability",
    "record",
    "wins",
    "win",
    "gain",
    "gains",
    "increase",
    "increased",
    "innovation",
    "secure",
    "secured",
    "safe",
    "efficient",
    "leading",
}

SENTIMENT_NEGATIVE = {
    "crisis",
    "fraud",
    "scam",
    "fake",
    "hoax",
    "collapse",
    "panic",
    "fear",
    "risk",
    "threat",
    "threats",
    "warning",
    "lawsuit",
    "illegal",
    "ban",
    "banned",
    "decline",
    "declined",
    "loss",
    "losses",
    "negative",
    "attack",
    "attacks",
}


def run_inference(text: str) -> dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits[0]
    probabilities = torch.softmax(logits, dim=0)
    prediction = torch.argmax(probabilities).item()

    fake_probability = float(probabilities[0].item() * 100)
    real_probability = float(probabilities[1].item() * 100)
    confidence = max(fake_probability, real_probability)

    return {
        "prediction": prediction,
        "label": "Real News" if prediction == 1 else "Fake News",
        "confidence": confidence,
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "probability_margin": abs(real_probability - fake_probability),
    }


def analyze_sentiment(text: str) -> dict:
    tokens = [t.strip(".,!?;:()[]{}\"'").lower() for t in text.split()]
    tokens = [t for t in tokens if t]

    pos = sum(1 for t in tokens if t in SENTIMENT_POSITIVE)
    neg = sum(1 for t in tokens if t in SENTIMENT_NEGATIVE)
    total = pos + neg

    if total == 0:
        return {
            "label": "Neutral",
            "confidence": 55.0,
            "summary": "The text does not contain strong positive/negative lexical signals; sentiment is likely neutral.",
        }

    score = (pos - neg) / total
    confidence = min(95.0, 55.0 + abs(score) * 40.0 + (min(total, 10) * 2.0))

    if score >= 0.25:
        return {
            "label": "Positive",
            "confidence": round(confidence, 2),
            "summary": "Overall tone contains more positive cues than negative cues.",
        }
    if score <= -0.25:
        return {
            "label": "Negative",
            "confidence": round(confidence, 2),
            "summary": "Overall tone contains more negative cues than positive cues.",
        }
    return {
        "label": "Neutral",
        "confidence": round(confidence, 2),
        "summary": "Tone is mixed with no dominant positive/negative direction.",
    }


def assess_source_credibility(source_name: str) -> dict:
    cleaned = (source_name or "").strip().lower()
    if not cleaned:
        return {
            "score": None,
            "tier": "Not provided",
            "explanation": "Optional: enter a publisher or source name to estimate credibility context.",
        }

    for key, (score, tier, explanation) in SOURCE_CREDIBILITY.items():
        if cleaned == key or key in cleaned:
            return {"score": score, "tier": tier, "explanation": explanation}

    if "blog" in cleaned or "forum" in cleaned:
        return {
            "score": 58,
            "tier": "Low",
            "explanation": "Independent blogs/forums may have limited editorial oversight. Verify claims using primary sources.",
        }

    return {
        "score": 72,
        "tier": "Medium",
        "explanation": "Source is not in the preset list. Treat as medium credibility and validate with multiple trusted outlets.",
    }


def get_risk_profile(prediction: int, fake_probability: float) -> tuple[str, str]:
    if prediction == 0 and fake_probability >= 85:
        return "High Risk", "Substantial misinformation risk detected."
    if prediction == 0 and fake_probability >= 65:
        return "Elevated Risk", "Signals indicate notable credibility concerns."
    if prediction == 1 and fake_probability <= 25:
        return "Low Risk", "The content appears structurally consistent with credible reporting."
    return "Moderate Risk", "The prediction is meaningful, but the content still warrants source verification."


def get_confidence_note(confidence: float) -> str:
    if confidence >= 90:
        return "High model certainty based on strongly separated class probabilities."
    if confidence >= 75:
        return "Solid confidence with a clear decision boundary between classes."
    return "Moderate confidence; external fact-checking is recommended for final validation."


def compute_trust_score(result: dict) -> float:
    if result.get("prediction") == 1:
        return float(result.get("real_probability", 0.0))
    return float(100.0 - result.get("fake_probability", 0.0))


def confidence_level_label(confidence: float) -> str:
    if confidence >= 90:
        return "High"
    if confidence >= 75:
        return "Medium"
    return "Moderate"


def build_reason_signals(text: str, result: dict) -> list[str]:
    cleaned_words = [word.strip(".,!?;:()[]{}\"'").lower() for word in text.split()]
    word_count = len([word for word in cleaned_words if word])
    detected_terms = sorted({word for word in cleaned_words if word in SUSPICIOUS_TERMS})

    uppercase_ratio = (
        sum(1 for char in text if char.isupper()) / max(sum(1 for char in text if char.isalpha()), 1)
    )
    punctuation_intensity = text.count("!") + text.count("?")

    reasons = [
        f"The model assigned {result['confidence']:.2f}% confidence with a {result['probability_margin']:.2f} point margin between the two classes.",
        (
            f"The submitted text contains {word_count} words, which provides a "
            f"{'substantial' if word_count >= 35 else 'limited'} context window for classification."
        ),
    ]

    if detected_terms:
        reasons.append(
            "Detected attention-oriented language cues: "
            + ", ".join(detected_terms[:5])
            + ". These cues often correlate with lower content credibility."
        )
    elif uppercase_ratio > 0.18 or punctuation_intensity >= 3:
        reasons.append(
            "Stylistic emphasis (capitalization and punctuation intensity) is elevated, which can influence perceived credibility."
        )
    else:
        reasons.append(
            "The language structure appears relatively neutral, so the prediction is driven more by semantic context than sensational phrasing."
        )

    reasons.append(
        "This explainability panel is advisory only; the final classification is derived directly from DistilBERT logits without post-processing manipulation."
    )
    return reasons
