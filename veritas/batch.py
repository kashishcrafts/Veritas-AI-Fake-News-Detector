"""Score a whole table of articles."""

import pandas as pd

MAX_ROWS = 500


def text_columns(table):
    """Text columns, longest average text first."""
    sizes = {
        name: table[name].dropna().astype(str).str.len().mean()
        for name in table.columns
        if not pd.api.types.is_numeric_dtype(table[name]) and table[name].notna().any()
    }
    return sorted(sizes, key=sizes.get, reverse=True)


def score_table(classifier, table, column):
    texts = table[column].fillna("").astype(str)
    usable = texts.str.split().str.len() >= 20
    result = table.copy()
    result["resembles"] = "too short"
    result["score_real"] = float("nan")
    if usable.any():
        scores = classifier.probability_real(texts[usable].tolist())
        result.loc[usable, "score_real"] = scores.round(4)
        result.loc[usable, "resembles"] = ["real" if s >= 0.5 else "fake" for s in scores]
    return result


def safe_csv(table):
    """CSV text whose cells cannot run as formulas when the file is opened in Excel."""
    def neutral(value):
        return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r") else value

    return table.map(neutral).to_csv(index=False)
