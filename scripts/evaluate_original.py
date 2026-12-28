"""Small reproducible evaluation: TF-IDF + logistic regression baseline and the saved DistilBERT model.

Run from the project root:

    python scripts/evaluate_original.py [--sample 2000] [--seed 42]

What this does:

- Reproduces the stratified 80/20 split from train.py (random_state=42).
- Trains a TF-IDF + logistic regression baseline on the full training half and
  scores the full test half. Saves figures/baseline_confusion_matrix.png.
- Loads saved_model/ (the fine-tuned DistilBERT that train.py writes, not in git) and scores a
  stratified sample of the test half (default 2000 rows so it finishes on CPU
  in reasonable time). Saves figures/confusion_matrix.png.
- Reports metrics on the full sample and on the non-leaked subset (rows whose
  normalized text does not already appear in training). The non-leaked subset
  is the honest generalization number.
- Writes metric tables to reports/results.md and reports/results.csv.
"""

import argparse
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from tqdm import tqdm
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"

LABEL_FAKE = 0
LABEL_REAL = 1
CLASS_NAMES = ["Fake", "Real"]
MAX_SEQ_LENGTH = 128
TRANSFORMER_BATCH = 32


def load_labeled_articles() -> pd.DataFrame:
    fake = pd.read_csv(ROOT / "data" / "Fake.csv")
    true = pd.read_csv(ROOT / "data" / "True.csv")
    fake["label"] = LABEL_FAKE
    true["label"] = LABEL_REAL
    df = pd.concat([fake[["text", "label"]], true[["text", "label"]]], ignore_index=True)
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    df["text"] = df["text"].str.lower()
    return df


def normalize(text: str) -> str:
    import re
    import unicodedata
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def run_baseline(train_texts, train_labels, test_texts, test_labels):
    pipe = make_pipeline(
        TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=2,
        ),
        LogisticRegression(max_iter=1000, C=1.0),
    )
    pipe.fit(train_texts, train_labels)
    preds = pipe.predict(test_texts)
    return preds


def run_transformer(texts, tokenizer, model):
    preds = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), TRANSFORMER_BATCH), desc="transformer eval"):
            batch = texts[i:i + TRANSFORMER_BATCH]
            enc = tokenizer(
                batch, truncation=True, padding=True, max_length=MAX_SEQ_LENGTH,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            preds.extend(torch.argmax(logits, dim=1).tolist())
    return np.asarray(preds)


def metrics_table(y_true, y_pred, labels=(LABEL_FAKE, LABEL_REAL)):
    report = classification_report(y_true, y_pred, labels=list(labels),
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    row = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    for name, label in zip(CLASS_NAMES, labels):
        cell = report[name]
        row[f"precision_{name.lower()}"] = cell["precision"]
        row[f"recall_{name.lower()}"] = cell["recall"]
        row[f"f1_{name.lower()}"] = cell["f1-score"]
    row["macro_f1"] = report["macro avg"]["f1-score"]
    row["weighted_f1"] = report["weighted avg"]["f1-score"]
    return row


def plot_confusion_matrix(cm, path, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            total = cm[i].sum() or 1
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / total * 100:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible evaluation for Veritas AI.")
    parser.add_argument("--sample", type=int, default=2000,
                        help="Stratified sample of test rows for the transformer eval.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    df = load_labeled_articles()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=args.seed,
        stratify=df["label"],
    )
    train_norms = set(X_train.map(normalize))
    test_norms = pd.Series(list(X_test.map(normalize)))

    print(f"Split: {len(X_train)} train / {len(X_test)} test (stratified 80/20, seed {args.seed})")

    # Sample the test half for the transformer eval.
    sample_size = min(args.sample, len(X_test))
    sub_texts, _, sub_labels, _ = train_test_split(
        X_test, y_test, train_size=sample_size, random_state=args.seed,
        stratify=y_test,
    )
    # Drop the original frame indices so boolean masks align positionally.
    sub_texts = list(sub_texts)
    sub_labels = sub_labels.reset_index(drop=True)
    sub_norms = pd.Series([normalize(t) for t in sub_texts])
    non_leaked = ~sub_norms.isin(train_norms)
    print(f"Transformer sample: {len(sub_texts)} rows, "
         f"{int(non_leaked.sum())} non-leaked (normalized text not in train)")

    rows = []

    # Baseline on full test set.
    print("Training TF-IDF + logistic regression baseline ...")
    t0 = time.time()
    base_full_pred = run_baseline(X_train, y_train, X_test, y_test)
    print(f"Baseline full-test done in {time.time() - t0:.1f}s")
    rows.append(("TF-IDF + Logistic Regression", "full test (80/20 holdout)",
                 metrics_table(y_test, base_full_pred)))
    plot_confusion_matrix(
        confusion_matrix(y_test, base_full_pred, labels=[LABEL_FAKE, LABEL_REAL]),
        FIG_DIR / "baseline_confusion_matrix.png",
        "TF-IDF + logistic regression, full test set",
    )

    # Baseline on the sampled subset and on the non-leaked subset.
    base_sub_pred = run_baseline(X_train, y_train, sub_texts, sub_labels)
    rows.append(("TF-IDF + Logistic Regression", "sampled test subset",
                 metrics_table(sub_labels, base_sub_pred)))
    rows.append(("TF-IDF + Logistic Regression", "sampled test subset, non-leaked only",
                 metrics_table(sub_labels[non_leaked], base_sub_pred[non_leaked])))

    # Transformer on the sampled subset.
    print("Loading saved DistilBERT model ...")
    tokenizer = DistilBertTokenizer.from_pretrained(ROOT / "saved_model")
    model = DistilBertForSequenceClassification.from_pretrained(ROOT / "saved_model")
    print(f"Running transformer on {len(sub_texts)} rows ...")
    t0 = time.time()
    tf_sub_pred = run_transformer(list(sub_texts), tokenizer, model)
    print(f"Transformer eval done in {time.time() - t0:.1f}s")
    rows.append(("DistilBERT (saved model)", "sampled test subset",
                 metrics_table(sub_labels, tf_sub_pred)))
    rows.append(("DistilBERT (saved model)", "sampled test subset, non-leaked only",
                 metrics_table(sub_labels[non_leaked], tf_sub_pred[non_leaked])))

    plot_confusion_matrix(
        confusion_matrix(sub_labels, tf_sub_pred, labels=[LABEL_FAKE, LABEL_REAL]),
        FIG_DIR / "confusion_matrix.png",
        "DistilBERT (saved model), sampled test subset",
    )

    # Compose markdown report.
    lines = []
    def emit(text=""):
        print(text)
        lines.append(text)

    emit("# Evaluation results")
    emit("")
    emit("Generated by scripts/evaluate_original.py. The split, sample, and model are all "
         "reproducible from data/ and the saved_model/ that train.py writes.")
    emit("")
    emit("## Setup")
    emit("")
    emit(f"- Data: data/Fake.csv (23,481 rows) and data/True.csv (21,417 rows), "
         f"44,898 total.")
    emit(f"- Split: stratified 80/20, seed {args.seed}: {len(X_train)} train / {len(X_test)} test.")
    emit(f"- Baseline: TF-IDF (words and word pairs, 50k features) + logistic regression trained on "
         f"the full training half.")
    emit(f"- Transformer: DistilBERT from saved_model/, evaluated on a stratified "
         f"sample of {len(sub_texts)} test rows (CPU).")
    emit(f"- Non-leaked subset: {int(non_leaked.sum())} of the sampled rows whose normalized "
         f"text does not appear in training. This is the least optimistic view.")
    emit("")
    emit("## Results")
    emit("")
    emit("| Model | Test set | N | Accuracy | P fake | R fake | F1 fake | P real | R real | F1 real | Macro F1 |")
    emit("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for model_name, eval_name, m in rows:
        emit(f"| {model_name} | {eval_name} | {m['n']} | {m['accuracy'] * 100:.2f}% | "
             f"{m['precision_fake'] * 100:.2f}% | {m['recall_fake'] * 100:.2f}% | "
             f"{m['f1_fake'] * 100:.2f}% | {m['precision_real'] * 100:.2f}% | "
             f"{m['recall_real'] * 100:.2f}% | {m['f1_real'] * 100:.2f}% | "
             f"{m['macro_f1'] * 100:.2f}% |")
    emit("")
    emit("## Caveats")
    emit("")
    emit("- The original README figure of 99.97% accuracy was recorded by the author on "
         "the same 80/20 split. The leak check (reports/leak_report.md) shows about 21% "
         "of test rows are copies of training rows, so that number is in-distribution and "
         "likely inflated. It is not reproduced here as fresh evidence.")
    emit("- The transformer numbers use the saved model, which may have seen "
         "articles similar to the sampled test rows during its original training run. "
         "The non-leaked rows mitigate this.")
    emit("- The baseline is a standard, fast, leak-aware reference point. On this corpus "
         "a bag-of-words model already separates the classes almost perfectly, which is "
         "a property of the dataset, not proof of a great model.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.joinpath("results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    records = []
    for model_name, eval_name, m in rows:
        rec = {"model": model_name, "test_set": eval_name}
        rec.update(m)
        records.append(rec)
    pd.DataFrame(records).to_csv(REPORT_DIR / "results.csv", index=False)

    print(f"\nReport written to {REPORT_DIR / 'results.md'}")
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
