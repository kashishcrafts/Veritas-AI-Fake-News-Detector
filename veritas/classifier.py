"""Loads the fine-tuned DistilBERT classifier once at import time.

Modules that need the model import tokenizer and model from here. Keeping
the load in one place guarantees the weights are read from disk exactly
once per process, which matters because Streamlit reruns do not re-execute
module imports.
"""

from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

MODEL_DIR = "saved_model"


def load_model():
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()
