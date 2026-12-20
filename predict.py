"""CLI prediction with the saved model.

Run from the project root:

    python predict.py

This is a minimal interactive wrapper around the same classifier the
Streamlit app uses.
"""

import torch

from veritas.classifier import model, tokenizer


def main():
    text = input("Enter news text: ")
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    print("Raw logits:", outputs.logits)
    probs = torch.softmax(outputs.logits, dim=1)
    print("Probabilities:", probs)

    prediction = torch.argmax(outputs.logits, dim=1).item()
    print("Prediction class:", prediction)
    if prediction == 1:
        print("REAL NEWS")
    else:
        print("FAKE NEWS")


if __name__ == "__main__":
    main()
