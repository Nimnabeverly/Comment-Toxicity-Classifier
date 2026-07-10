"""
utils.py
Shared preprocessing helpers for the Comment Toxicity Classifier.
"""

import re
import pickle

MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 150

LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/HTML/special characters, collapse whitespace."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)      # URLs
    text = re.sub(r"<.*?>", " ", text)                       # HTML tags
    text = re.sub(r"[^a-z0-9\s']", " ", text)                 # non-alphanumeric
    text = re.sub(r"\s+", " ", text).strip()                  # extra whitespace
    return text


def save_tokenizer(tokenizer, path="tokenizer.pkl"):
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)


def load_tokenizer(path="tokenizer.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
