"""Training script for the DistilBERT fake news classifier.

Run from the project root:

    python train.py

The script loads data/Fake.csv and data/True.csv, splits them into training
and test sets, fine-tunes DistilBERT for two epochs, evaluates on the
held-out split, and saves the model and tokenizer to saved_model/.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    Trainer,
    TrainingArguments,
)

torch.manual_seed(42)

MAX_SEQ_LENGTH = 128
LABEL_FAKE = 0
LABEL_REAL = 1


class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.reset_index(drop=True)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def load_labeled_articles():
    fake = pd.read_csv("data/Fake.csv")
    true = pd.read_csv("data/True.csv")

    fake["label"] = LABEL_FAKE
    true["label"] = LABEL_REAL

    df = pd.concat([fake, true], ignore_index=True)
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].str.lower()
    return df


def build_datasets(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    train_encodings = tokenizer(
        list(X_train),
        truncation=True,
        padding=True,
        max_length=MAX_SEQ_LENGTH,
    )
    test_encodings = tokenizer(
        list(X_test),
        truncation=True,
        padding=True,
        max_length=MAX_SEQ_LENGTH,
    )

    return (
        NewsDataset(train_encodings, y_train),
        NewsDataset(test_encodings, y_test),
        tokenizer,
    )


def main():
    df = load_labeled_articles()
    print("Total rows:", len(df))

    train_dataset, test_dataset, tokenizer = build_datasets(df)
    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
    )

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    results = trainer.evaluate()

    print("\n========== FINAL RESULTS ==========")
    print(f"Accuracy  : {results['eval_accuracy']:.4f}")
    print(f"Precision : {results['eval_precision']:.4f}")
    print(f"Recall    : {results['eval_recall']:.4f}")
    print(f"F1 Score  : {results['eval_f1']:.4f}")

    model.save_pretrained("saved_model")
    tokenizer.save_pretrained("saved_model")
    print("\nModel saved successfully!")


if __name__ == "__main__":
    main()
