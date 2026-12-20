"""Explainable AI helpers: token-level attribution and explanation panels.

compute_xai_insights runs a backward pass on the embedding layer to score
how much each token moved the predicted class logit. That gradient is only
used to explain the prediction; the model weights are never updated here.
"""

import html
import re

import torch

from veritas.classifier import model, tokenizer
from veritas.inference import SUSPICIOUS_TERMS


def aggregate_word_importance(input_ids: torch.Tensor, saliency_scores: torch.Tensor) -> list[dict]:
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    merged_words = []
    current_word = ""
    current_scores = []

    for token, score in zip(tokens, saliency_scores.tolist()):
        if token in tokenizer.all_special_tokens:
            continue

        clean_token = token.replace("▁", "").replace("Ġ", "")
        if token.startswith("##"):
            current_word += clean_token.replace("##", "")
            current_scores.append(float(score))
            continue

        if current_word:
            normalized = re.sub(r"[^A-Za-z0-9'-]", "", current_word).strip("-'")
            if normalized:
                merged_words.append((normalized, max(current_scores)))

        current_word = clean_token.replace("##", "")
        current_scores = [float(score)]

    if current_word:
        normalized = re.sub(r"[^A-Za-z0-9'-]", "", current_word).strip("-'")
        if normalized:
            merged_words.append((normalized, max(current_scores)))

    deduplicated = {}
    for word, score in merged_words:
        lower_word = word.lower()
        if len(lower_word) <= 2:
            continue
        deduplicated[lower_word] = max(deduplicated.get(lower_word, 0.0), score)

    if not deduplicated:
        return []

    max_score = max(deduplicated.values()) or 1.0
    ranked_words = sorted(deduplicated.items(), key=lambda item: item[1], reverse=True)[:8]

    return [
        {"word": word, "score": round((score / max_score) * 100, 2)}
        for word, score in ranked_words
    ]


def compute_xai_insights(text: str, result: dict) -> dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64,
    )

    model.zero_grad(set_to_none=True)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    embeddings = model.distilbert.embeddings(input_ids)
    embeddings = embeddings.detach().requires_grad_(True)
    embeddings.retain_grad()

    outputs = model(inputs_embeds=embeddings, attention_mask=attention_mask)
    predicted_class = int(torch.argmax(outputs.logits, dim=1).item())
    target_logit = outputs.logits[0, predicted_class]
    target_logit.backward()

    token_scores = embeddings.grad.norm(dim=2).squeeze(0).detach().cpu()
    influential_words = aggregate_word_importance(input_ids.squeeze(0).detach().cpu(), token_scores)

    suspicious_words = sorted(
        {
            item["word"]
            for item in influential_words
            if item["word"].lower() in SUSPICIOUS_TERMS
        }
    )

    if not suspicious_words:
        suspicious_words = sorted(
            {
                word.strip(".,!?;:()[]{}\"'").lower()
                for word in text.split()
                if word.strip(".,!?;:()[]{}\"'").lower() in SUSPICIOUS_TERMS
            }
        )[:8]

    return {
        "influential_words": influential_words,
        "suspicious_words": suspicious_words,
        "explanation": build_prediction_explanation(result, influential_words, suspicious_words),
        "highlighted_text": build_highlighted_text(text, influential_words, suspicious_words),
    }


def build_prediction_explanation(
    result: dict, influential_words: list[dict], suspicious_words: list[str]
) -> dict:
    top_terms = [item["word"] for item in influential_words[:5]]
    influential_text = ", ".join(top_terms) if top_terms else "contextual language patterns"

    if result["prediction"] != 0:
        title = "Why the model predicted Real News"
        details = (
            f"The real-news class received the stronger probability signal "
            f"({result['real_probability']:.2f}% vs {result['fake_probability']:.2f}%). "
            f"The most influential terms included {influential_text}, suggesting a more structured reporting pattern."
        )
        if suspicious_words:
            details += (
                " A few attention-oriented terms were detected, but they were not strong enough to overturn the dominant real-news signal."
            )
        else:
            details += " The text does not rely heavily on suspicious trigger words among the highest-impact terms."
        return {"title": title, "details": details}

    title = "Why the model predicted Fake News"
    details = (
        f"The fake-news class received the stronger probability signal "
        f"({result['fake_probability']:.2f}% vs {result['real_probability']:.2f}%). "
        f"The most influential terms included {influential_text}."
    )
    if suspicious_words:
        details += (
            " The text also contains suspicious lexical cues such as "
            + ", ".join(suspicious_words[:5])
            + ", which reinforce misinformation-style patterns."
        )
    else:
        details += " The strongest evidence came from semantic context rather than explicit suspicious keywords."
    return {"title": title, "details": details}


def build_highlighted_text(
    original_text: str, influential_words: list[dict], suspicious_words: list[str]
) -> str:
    influential_set = {item["word"].lower() for item in influential_words[:8]}
    suspicious_set = {word.lower() for word in suspicious_words}

    parts = re.findall(r"\s+|[A-Za-z0-9'-]+|[^\w\s]", original_text)
    highlighted = []

    for part in parts:
        if part.isspace():
            highlighted.append(part.replace("\n", "<br>"))
            continue

        normalized = re.sub(r"[^A-Za-z0-9'-]", "", part).lower()
        safe_part = html.escape(part)

        if normalized and normalized in suspicious_set:
            highlighted.append(f"<span class='highlight-token suspicious-token'>{safe_part}</span>")
        elif normalized and normalized in influential_set:
            highlighted.append(f"<span class='highlight-token influence-token'>{safe_part}</span>")
        else:
            highlighted.append(safe_part)

    return "".join(highlighted)


def build_influential_word_chips(words: list[dict]) -> str:
    if not words:
        return "<span class='chip-muted'>No high-impact tokens were available for display.</span>"

    chips = []
    for item in words:
        chips.append(
            f"<span class='word-chip'>{html.escape(item['word'])}<span class='chip-score'>{item['score']:.0f}%</span></span>"
        )
    return "".join(chips)


def build_suspicious_word_chips(words: list[str]) -> str:
    if not words:
        return "<span class='chip-muted'>No suspicious keywords were detected in the submitted text.</span>"

    chips = []
    for word in words:
        chips.append(f"<span class='word-chip suspicious-chip'>{html.escape(word)}</span>")
    return "".join(chips)
