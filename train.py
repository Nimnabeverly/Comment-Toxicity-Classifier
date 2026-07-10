"""
train.py
Trains a multi-label toxicity classifier on the Jigsaw Toxic Comment dataset.

Before running:
1. Download train.csv from the Kaggle "Jigsaw Toxic Comment Classification
   Challenge" and place it in a `data/` folder next to this script.
2. pip install -r requirements.txt

Run:
    python train.py
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models

from utils import clean_text, save_tokenizer, MAX_VOCAB_SIZE, MAX_SEQUENCE_LENGTH, LABEL_COLUMNS

DATA_PATH = "data/train.csv"
MODEL_OUT = "toxicity_model.h5"
TOKENIZER_OUT = "tokenizer.pkl"
EMBEDDING_DIM = 128
EPOCHS = 8
BATCH_SIZE = 128


def load_data(path: str):
    df = pd.read_csv(path)
    df["comment_text"] = df["comment_text"].apply(clean_text)
    X = df["comment_text"].values
    y = df[LABEL_COLUMNS].values.astype("float32")
    return X, y


def build_model(vocab_size: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Embedding(vocab_size, EMBEDDING_DIM, input_length=MAX_SEQUENCE_LENGTH),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(LABEL_COLUMNS), activation="sigmoid"),
    ])
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def main():
    print("Loading data...")
    X, y = load_data(DATA_PATH)

    print("Fitting tokenizer...")
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(X)
    sequences = tokenizer.texts_to_sequences(X)
    X_padded = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")

    X_train, X_val, y_train, y_val = train_test_split(
        X_padded, y, test_size=0.1, random_state=42
    )

    vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
    print(f"Vocab size: {vocab_size}")

    model = build_model(vocab_size)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
    ]

    print("Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    print("Saving model and tokenizer...")
    model.save(MODEL_OUT)
    save_tokenizer(tokenizer, TOKENIZER_OUT)

    val_loss, val_acc, val_auc = model.evaluate(X_val, y_val)
    print(f"Final validation -> loss: {val_loss:.4f}, accuracy: {val_acc:.4f}, auc: {val_auc:.4f}")
    print(f"Saved model to {MODEL_OUT} and tokenizer to {TOKENIZER_OUT}")


if __name__ == "__main__":
    main()
