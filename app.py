"""
app.py
Gradio web demo for the Comment Toxicity Classifier.

Run after training (train.py must have produced toxicity_model.h5 and tokenizer.pkl):
    python app.py
"""

import gradio as gr
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils import clean_text, load_tokenizer, MAX_SEQUENCE_LENGTH, LABEL_COLUMNS

MODEL_PATH = "toxicity_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"

print("Loading model and tokenizer...")
model = tf.keras.models.load_model(MODEL_PATH)
tokenizer = load_tokenizer(TOKENIZER_PATH)


def predict_toxicity(text: str):
    if not text or not text.strip():
        return {label: 0.0 for label in LABEL_COLUMNS}

    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")
    preds = model.predict(padded, verbose=0)[0]

    return {label: float(score) for label, score in zip(LABEL_COLUMNS, preds)}


demo = gr.Interface(
    fn=predict_toxicity,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Type a comment here...",
        label="Comment",
    ),
    outputs=gr.Label(num_top_classes=6, label="Toxicity Scores"),
    title="Comment Toxicity Classifier",
    description=(
        "Enter a comment to check it for toxic, severe toxic, obscene, "
        "threat, insult, and identity hate content. Scores range from 0 (not present) to 1 (present)."
    ),
    examples=[
        ["You are amazing, thanks for the help!"],
        ["This is the worst idea I have ever seen."],
    ],
)

if __name__ == "__main__":
    demo.launch()
