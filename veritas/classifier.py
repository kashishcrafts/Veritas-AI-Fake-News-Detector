"""Loads the fine-tuned DistilBERT classifier once at import time.

Modules that need the model import tokenizer and model from here. Keeping
the load in one place guarantees the weights are read from disk exactly
once per process, which matters because Streamlit reruns do not re-execute
module imports.
"""

import os

from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

# The weights are too large for the repo. A hosted copy sets VERITAS_MODEL to a
# Hugging Face model id; a local checkout uses the folder train.py writes.
MODEL_DIR = os.getenv("VERITAS_MODEL", "saved_model")


def load_model():
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()
