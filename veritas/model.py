"""Load and run the two classifiers.

Both are the same DistilBERT, stored as 8-bit ONNX files so the app needs
neither PyTorch nor a GPU. "original" was trained on the raw articles. "robust"
was trained further on text that went through textprep.clean().
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from veritas.textprep import clean

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
MAX_TOKENS = 128


class Classifier:
    def __init__(self, name, prepare):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(MODEL_DIR / f"{name}.int8.onnx"), options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        self.prepare = prepare

    def probability_real(self, texts, prepared=False, batch=32):
        """Probability that each text resembles the real articles, between 0 and 1."""
        if not prepared:
            texts = [self.prepare(text) for text in texts]
        out = np.empty(len(texts))
        order = np.argsort([len(text) for text in texts])  # similar lengths together, so less padding
        for start in range(0, len(texts), batch):
            rows = order[start:start + batch]
            encoded = self.tokenizer.encode_batch([texts[i] for i in rows])
            logits = self.session.run(None, {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            })[0]
            scores = np.exp(logits - logits.max(axis=1, keepdims=True))
            out[rows] = scores[:, 1] / scores.sum(axis=1)
        return out

    def words_read(self, text):
        """The part of the prepared text that fits in the model, as whole words."""
        prepared = self.prepare(text)
        return prepared[: max((end for _, end in self.tokenizer.encode(prepared).offsets), default=0)].split()


@lru_cache(maxsize=2)
def load(name="robust"):
    return Classifier(name, clean if name == "robust" else str.lower)
