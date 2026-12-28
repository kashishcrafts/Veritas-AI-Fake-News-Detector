"""Continue training the original model on text without its Reuters shortcut.

    pip install -r requirements-train.txt
    python scripts/train_robust.py

Needs saved_model/ from train.py. It takes 700 steps of 16 articles, balanced
between classes, at 128 tokens (about 35 minutes on 2 CPU cores), then writes
the 8-bit ONNX files that the app loads.
"""

import sys
from pathlib import Path

import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer
from transformers import DistilBertForSequenceClassification, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit import load_isot  # noqa: E402

from veritas.textprep import clean  # noqa: E402

STEPS, BATCH, TOKENS, RATE = 700, 16, 128, 3e-5
SOURCE = ROOT / "saved_model"


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(model, name):
    model.eval()
    ids = torch.randint(1000, 20000, (2, 16))
    full = ROOT / "saved_model" / f"{name}.onnx"
    axes = {"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"}, "logits": {0: "batch"}}
    torch.onnx.export(Logits(model), (ids, torch.ones_like(ids)), str(full), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes=axes, opset_version=17, dynamo=False)
    quantize_dynamic(str(full), str(ROOT / "model" / f"{name}.int8.onnx"), weight_type=QuantType.QInt8)


def main():
    torch.manual_seed(42)
    (ROOT / "model").mkdir(exist_ok=True)
    model = DistilBertForSequenceClassification.from_pretrained(SOURCE, attn_implementation="eager")
    export(model, "original")

    train, _ = load_isot()
    train = train.sample(frac=1, random_state=42)
    train = pd.concat([train[train["label"] == label].head(STEPS * BATCH // 2) for label in (0, 1)]).sample(frac=1, random_state=1)
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    tokenizer.enable_truncation(TOKENS)
    tokenizer.enable_padding(length=TOKENS)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, 50, STEPS)
    for step in range(STEPS):
        rows = train.iloc[step * BATCH:(step + 1) * BATCH]
        encoded = tokenizer.encode_batch(rows["text"].map(clean).tolist())
        loss = model(
            input_ids=torch.tensor([e.ids for e in encoded]),
            attention_mask=torch.tensor([e.attention_mask for e in encoded]),
            labels=torch.tensor(rows["label"].to_numpy()),
        ).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        if step % 25 == 24:
            print(f"step {step + 1} of {STEPS}, loss {loss.item():.4f}", flush=True)
    export(model, "robust")
    print("Wrote model/original.int8.onnx and model/robust.int8.onnx")


if __name__ == "__main__":
    main()
