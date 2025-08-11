import os
import pickle
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
import streamlit as st

import tensorflow as tf
# Try to import Keras pad_sequences from TensorFlow; if unavailable, use a local implementation
try:
    from tensorflow.keras.preprocessing.sequence import pad_sequences as _tf_pad_sequences  # type: ignore
    PAD_SEQUENCES = _tf_pad_sequences
except Exception:
    def PAD_SEQUENCES(sequences, maxlen, value=0):
        # Minimal replacement for keras.preprocessing.sequence.pad_sequences with defaults
        # padding='pre', truncating='pre'
        arr = np.full((len(sequences), maxlen), value, dtype=np.int32)
        for i, seq in enumerate(sequences):
            if not seq:
                continue
            if len(seq) >= maxlen:
                arr[i] = np.asarray(seq[-maxlen:], dtype=np.int32)
            else:
                arr[i, -len(seq):] = np.asarray(seq, dtype=np.int32)
        return arr

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re


# -----------------------------
# App configuration
# -----------------------------
st.set_page_config(page_title="Twitter Sentiment Analysis - LSTM", page_icon="📊", layout="centered")


# -----------------------------
# Constants (must match training)
# -----------------------------
MAX_SEQUENCE_LENGTH: int = 100
INDEX_TO_LABEL = {0: "Negative", 1: "Positive", 2: "Neutral"}


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
MODEL_PATH = ROOT_DIR / "models" / "model_tf_saved.keras"
TOKENIZER_PATH = ROOT_DIR / "models" / "tokenizer2.pkl"


# -----------------------------
# NLTK resources
# -----------------------------
@st.cache_data(show_spinner=False)
def get_stopwords() -> set:
    try:
        _ = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))


STEMMER = PorterStemmer()
STOP_WORDS = get_stopwords()


# -----------------------------
# Preprocessing (replicated from notebook)
# -----------------------------
def clean_text(text: str) -> str:
    text = text.lower()

    # Remove links/URLs
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)

    # Remove emojis and non-ASCII characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove numbers
    text = re.sub(r"\d+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Contractions dictionary (same as training)
    contractions = {
        "won't": "would not",
        "im": "i am",
        "can't": "can not",
        "don't": "do not",
        "shouldn't": "should not",
        "needn't": "need not",
        "hasn't": "has not",
        "haven't": "have not",
        "weren't": "were not",
        "mightn't": "might not",
        "didn't": "did not",
        "n't": " not",
        "'re": " are",
        "'s": " is",
        "'d": " would",
        "'ll": " will",
        "'t": " not",
        "'ve": " have",
        "'m": " am",
    }

    for pattern, replacement in contractions.items():
        text = re.sub(pattern, replacement, text)

    # Remove 'unk' tokens
    text = re.sub(r"\bunk\b", " ", text)

    return text


def preprocess_text(text: str) -> str:
    words = text.split()
    processed_words = [STEMMER.stem(word) for word in words if word not in STOP_WORDS]
    return " ".join(processed_words)


def prepare_sequences(tokenizer, texts: List[str]) -> np.ndarray:
    cleaned = [preprocess_text(clean_text(t)) for t in texts]
    seqs = tokenizer.texts_to_sequences(cleaned)
    padded = PAD_SEQUENCES(seqs, maxlen=MAX_SEQUENCE_LENGTH)
    return padded


# -----------------------------
# Model and tokenizer loading
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer() -> Tuple[tf.keras.Model, object]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer file not found at {TOKENIZER_PATH}")

    # Standard TF 2.x loader (works with TF 2.15)
    try:
        model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    except Exception as e1:
        # Fallback 1: try standalone Keras 3 legacy loader if available
        try:
            os.environ.setdefault("KERAS_BACKEND", "tensorflow")
            import keras  # type: ignore
            try:
                from keras.saving.legacy import load_model as legacy_load_model  # type: ignore
            except Exception:
                from keras.saving import legacy as keras_legacy  # type: ignore
                legacy_load_model = keras_legacy.load_model  # type: ignore
            model = legacy_load_model(str(MODEL_PATH))
        except Exception:
            # Fallback 2: reconstruct the architecture and load weights only
            try:
                model = tf.keras.Sequential([
                    tf.keras.layers.Embedding(input_dim=10000, output_dim=100, input_length=MAX_SEQUENCE_LENGTH),
                    tf.keras.layers.LSTM(64, return_sequences=True),
                    tf.keras.layers.LSTM(32),
                    tf.keras.layers.Dropout(0.2),
                    tf.keras.layers.Dense(3, activation="softmax"),
                ])
                # Build the model to create weights
                model.build(input_shape=(None, MAX_SEQUENCE_LENGTH))
                model.load_weights(str(MODEL_PATH))
            except Exception as e3:
                raise RuntimeError(
                    "Failed to load model. Tried TensorFlow loader, Keras legacy loader, and weights-only fallback. "
                    "As a last resort, please re-save the model in this environment: \n"
                    "python -c \"import tensorflow as tf; m=tf.keras.models.load_model('model.h5', compile=False); m.save('model_tf_saved.keras')\"\n"
                    "Then update MODEL_PATH in app.py to 'model_tf_saved.keras'."
                ) from e3
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict_sentiment(model: tf.keras.Model, tokenizer, texts: List[str]):
    inputs = prepare_sequences(tokenizer, texts)
    probs = model.predict(inputs, verbose=0)
    classes = probs.argmax(axis=1)
    return classes, probs


# -----------------------------
# UI
# -----------------------------
st.title("Twitter Sentiment Analysis - LSTM")
st.caption("Inference app powered by an LSTM model (Negative / Positive / Neutral)")

with st.sidebar:
    st.subheader("Model Files")
    st.write(f"Model: `{MODEL_PATH.name}`")
    st.write(f"Tokenizer: `{TOKENIZER_PATH.name}`")
    st.subheader("Preprocessing")
    st.write("- Lowercasing, URL & emoji removal")
    st.write("- Punctuation & number removal")
    st.write("- Contractions replacement")
    st.write("- Stopword removal + Porter stemming")
    st.subheader("Sequence Settings")
    st.write(f"Max length: `{MAX_SEQUENCE_LENGTH}`")


try:
    model, tokenizer = load_model_and_tokenizer()
except Exception as e:
    st.error(f"Failed to load model/tokenizer: {e}")
    st.stop()


tab_single, tab_batch = st.tabs(["Single Text", "Batch (CSV)"])

with tab_single:
    user_text = st.text_area("Enter a tweet/text", height=120, placeholder="Type a tweet to analyze…")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        show_processed = st.checkbox("Show preprocessed text", value=False)
    with col_b:
        run_predict = st.button("Analyze Sentiment", type="primary")

    if run_predict:
        if not user_text.strip():
            st.warning("Please enter some text.")
        else:
            cleaned = preprocess_text(clean_text(user_text))
            classes, probs = predict_sentiment(model, tokenizer, [user_text])

            pred_idx = int(classes[0])
            pred_label = INDEX_TO_LABEL.get(pred_idx, str(pred_idx))
            pred_probs = probs[0]

            st.markdown(f"**Prediction:** {pred_label}")

            # Probability chart
            prob_df = pd.DataFrame(
                {
                    "Sentiment": [INDEX_TO_LABEL[i] for i in range(len(pred_probs))],
                    "Probability": pred_probs,
                }
            )
            st.bar_chart(prob_df.set_index("Sentiment"))

            if show_processed:
                st.caption("Preprocessed text")
                st.code(cleaned)


with tab_batch:
    st.write("Upload a CSV with a `Text` column. We'll return predictions and probabilities.")
    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception:
            try:
                uploaded.seek(0)
                df = pd.read_csv(uploaded, encoding="latin-1")
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
                df = None

        if df is not None:
            if "Text" not in df.columns:
                st.error("CSV must contain a 'Text' column.")
            else:
                texts = df["Text"].astype(str).tolist()
                classes, probs = predict_sentiment(model, tokenizer, texts)

                df_out = df.copy()
                df_out["prediction_idx"] = classes
                df_out["prediction_label"] = [INDEX_TO_LABEL.get(int(i), str(i)) for i in classes]

                # Add probabilities per class
                for i, label in INDEX_TO_LABEL.items():
                    df_out[f"prob_{label}"] = probs[:, i]

                st.dataframe(df_out.head(50))

                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download results as CSV",
                    data=csv_bytes,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                )


