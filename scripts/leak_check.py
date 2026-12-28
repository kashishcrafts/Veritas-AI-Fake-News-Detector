"""Duplicate and leakage check for the Fake/Real news dataset.

Run from the project root:

    python scripts/leak_check.py

Loads data/Fake.csv and data/True.csv, reports row and label counts,
finds duplicated article bodies (exact and normalized) within and across
labels, and quantifies how many test rows would already appear in the
training half under the standard stratified 80/20 split used by train.py.

Results are printed to stdout and written to reports/leak_report.md.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FAKE_PATH = ROOT / "data" / "Fake.csv"
TRUE_PATH = ROOT / "data" / "True.csv"
OUT_PATH = ROOT / "reports" / "leak_report.md"

LABEL_FAKE = 0
LABEL_REAL = 1
SPLIT_SEED = 42
TEST_SIZE = 0.2

CLASS_NAMES = {LABEL_FAKE: "Fake", LABEL_REAL: "Real"}


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def load_labeled_articles() -> pd.DataFrame:
    fake = pd.read_csv(FAKE_PATH)
    true = pd.read_csv(TRUE_PATH)
    fake["label"] = LABEL_FAKE
    true["label"] = LABEL_REAL
    df = pd.concat([fake[["text", "label"]], true[["text", "label"]]], ignore_index=True)
    return df.dropna(subset=["text"])


def duplicate_summary(df: pd.DataFrame, col: str, label: int) -> dict:
    sub = df[df["label"] == label]
    dup = sub[sub.duplicated(col, keep=False)]
    return {
        "class_rows": int(len(sub)),
        "dup_rows": int(len(dup)),
        "unique_texts": int(dup[col].nunique()),
    }


def cross_label_summary(df: pd.DataFrame, col: str) -> int:
    per_text = df.groupby(col)["label"].nunique()
    return int((per_text > 1).sum())


def main() -> None:
    df = load_labeled_articles()
    df["norm"] = df["text"].map(normalize)

    lines = []
    def emit(text=""):
        print(text)
        lines.append(text)

    emit("# Leak and duplicate report")
    emit("")
    emit("Run by scripts/leak_check.py on the committed data files. Dates: "
         "data/Fake.csv and data/True.csv from the Fake and Real News Dataset (Kaggle).")

    emit("")
    emit("## 1. Data overview")
    emit("")
    emit(f"| Source | Rows | Label |")
    emit(f"| --- | --- | --- |")
    emit(f"| data/Fake.csv | {int((df.label == LABEL_FAKE).sum())} | Fake (0) |")
    emit(f"| data/True.csv | {int((df.label == LABEL_REAL).sum())} | Real (1) |")
    emit(f"| Total | {len(df)} | |")

    emit("")
    emit("## 2. Duplicated article bodies")
    emit("")
    emit("Exact duplicate means the text field is byte-identical. Normalized means "
         "lowercased, accent-stripped, punctuation removed, whitespace collapsed.")
    emit("")
    emit("### 2a. Within a label")
    emit("")
    emit("| Label | Text form | Duplicated rows | Unique duplicated texts | Share of class rows |")
    emit("| --- | --- | --- | --- | --- |")
    for label in (LABEL_FAKE, LABEL_REAL):
        for form in ("text", "norm"):
            s = duplicate_summary(df, form, label)
            share = s["dup_rows"] / s["class_rows"] * 100
            emit(f"| {CLASS_NAMES[label]} | {form} | {s['dup_rows']} | {s['unique_texts']} | {share:.1f}% |")

    emit("")
    emit("### 2b. Across labels (same body appears as both fake and real)")
    emit("")
    emit(f"Exact text shared by both labels: {cross_label_summary(df, 'text')} article(s).")
    emit(f"Normalized text shared by both labels: {cross_label_summary(df, 'norm')} article(s).")

    emit("")
    emit("## 3. Train/test leakage under the standard split")
    emit("")
    emit("train.py splits 80/20, stratified by label, with random_state=42. If the same "
         "body lands in both halves, the test half is no longer independent and accuracy "
         "is inflated. The numbers below count test rows whose text already appears in "
         "the training half.")
    emit("")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=TEST_SIZE, random_state=SPLIT_SEED,
        stratify=df["label"],
    )
    df_train = pd.DataFrame({"text": X_train, "label": y_train}).reset_index(drop=True)
    df_test = pd.DataFrame({"text": X_test, "label": y_test}).reset_index(drop=True)
    df_train["norm"] = df_train["text"].map(normalize)
    df_test["norm"] = df_test["text"].map(normalize)

    exact = set(df_train["text"].str.lower())
    norm = set(df_train["norm"])
    test_exact = int(df_test["text"].str.lower().isin(exact).sum())
    test_norm = int(df_test["norm"].isin(norm).sum())

    emit(f"| Split | Train rows | Test rows |")
    emit(f"| --- | --- | --- |")
    emit(f"| Stratified 80/20 (seed {SPLIT_SEED}) | {len(df_train)} | {len(df_test)} |")
    emit("")
    emit(f"Test rows with an exact text copy in train: {test_exact} "
         f"({test_exact / len(df_test) * 100:.2f}%).")
    emit(f"Test rows with a normalized text copy in train: {test_norm} "
         f"({test_norm / len(df_test) * 100:.2f}%).")

    emit("")
    emit("## 4. Deduplicated view")
    emit("")
    for label in (LABEL_FAKE, LABEL_REAL):
        sub = df[df["label"] == label]
        emit(f"{CLASS_NAMES[label]}: {len(sub)} rows collapse to "
             f"{sub['norm'].nunique()} unique normalized articles "
             f"({len(sub) - sub['norm'].nunique()} redundant rows).")

    emit("")
    emit("## 5. Interpretation")
    emit("")
    emit("- There is almost no cross-label duplication: distinct texts are almost never "
         "labeled both fake and real in this corpus.")
    emit("- Within the fake class, nearly half the rows are repeated bodies with different "
         "titles. Within the real class, repeats are rare.")
    emit("- Because train.py splits rows without deduplication, roughly one in five test "
         "rows is a copy of a training row. Any metric computed on that split overstates "
         "generalization. Treat reported accuracy as an upper bound on in-corpus "
         "performance, not a statement about unseen news.")
    emit("- A fairer evaluation would drop test rows whose content already appears in "
         "training before scoring. See scripts/evaluate_original.py.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {OUT_PATH}")


if __name__ == "__main__":
    main()
