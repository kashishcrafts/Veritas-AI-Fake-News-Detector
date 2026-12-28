"""Explain a score by leaving words out and scoring the text again.

This measures the model directly. If removing a word moves the score, the word
mattered. It needs one model run per word, which is why it is capped.
"""

MAX_WORDS = 110


def word_influence(classifier, text):
    """Return (score, [(word, influence)]). Positive influence pushed the score towards real."""
    words = classifier.words_read(text)[:MAX_WORDS]
    if not words:
        return None, []
    variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    scores = classifier.probability_real(variants, prepared=True)
    base = float(scores[0])
    return base, [(word, base - float(score)) for word, score in zip(words, scores[1:], strict=True)]
