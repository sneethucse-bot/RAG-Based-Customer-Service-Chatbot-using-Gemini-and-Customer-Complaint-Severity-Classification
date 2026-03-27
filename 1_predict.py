import streamlit as st
import numpy as np
import os
import pandas as pd
from src.models import load_ml_model, load_lstm_model, load_vectorizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(page_title="Customer Complaint Prediction", layout="wide")
st.title("📝 Customer Complaint Priority Prediction")

# ------------------------------
# Label Mapping
# ------------------------------
label_map = {
    0: "Low",
    1: "Medium",
    2: "High"
}

# ------------------------------
# Load Models
# ------------------------------
@st.cache_resource
def load_resources():
    best_model = load_ml_model("best_model.pkl")
    rf_model = load_ml_model("rf_model.pkl")

    try:
        vectorizer = load_vectorizer("tfidf_vectorizer.pkl")
    except:
        vectorizer = load_vectorizer("vectorizer.pkl")

    lstm_model, lstm_tokenizer = None, None
    if os.path.exists(os.path.join("models", "lstm_tokenizer.pkl")):
        lstm_model, lstm_tokenizer = load_lstm_model("lstm_model.h5", "lstm_tokenizer.pkl")

    return best_model, rf_model, vectorizer, lstm_model, lstm_tokenizer

best_model, rf_model, vectorizer, lstm_model, lstm_tokenizer = load_resources()

# ------------------------------
# User Input
# ------------------------------
user_input = st.text_area("Enter customer complaint text here:")

# ------------------------------
# Helper: Color by Priority
# ------------------------------
def get_color(label):
    if label == "High":
        return "red"
    elif label == "Medium":
        return "orange"
    else:
        return "green"

# ------------------------------
# Helper: Get Model Name
# ------------------------------
def get_model_name(model, default_name):
    """Return a readable model name based on its class"""
    return type(model).__name__ if model else default_name

# ------------------------------
# Predict Button
# ------------------------------
if st.button("Predict"):
    if not user_input.strip():
        st.warning("⚠️ Please enter some text!")
    else:
        try:
            X_input_vec = vectorizer.transform([user_input])

            # --------------------------
            # RandomForest
            # --------------------------
            rf_pred = rf_model.predict(X_input_vec)[0]
            rf_label = label_map.get(rf_pred, str(rf_pred))
            rf_conf = np.max(rf_model.predict_proba(X_input_vec)[0]) if hasattr(rf_model, "predict_proba") else None

            # --------------------------
            # Best ML Model
            # --------------------------
            best_pred = best_model.predict(X_input_vec)[0]
            best_label = label_map.get(best_pred, str(best_pred))
            best_conf = np.max(best_model.predict_proba(X_input_vec)[0]) if hasattr(best_model, "predict_proba") else None

            # --------------------------
            # LSTM Model
            # --------------------------
            lstm_label, lstm_conf = None, None
            if lstm_model and lstm_tokenizer:
                seq = lstm_tokenizer.texts_to_sequences([user_input])
                seq_pad = pad_sequences(seq, maxlen=lstm_model.input_shape[1])
                probs = lstm_model.predict(seq_pad, verbose=0)
                lstm_class = np.argmax(probs, axis=1)[0]
                lstm_label = label_map.get(lstm_class, str(lstm_class))
                lstm_conf = np.max(probs)

            # --------------------------
            # Prepare All Models Info
            # --------------------------
            models_info = [
                {
                    "Model": get_model_name(best_model, "Best ML Model"),
                    "Prediction": best_label,
                    "Confidence": best_conf
                },
                {
                    "Model": get_model_name(rf_model, "RandomForest"),
                    "Prediction": rf_label,
                    "Confidence": rf_conf
                }
            ]

            if lstm_label:
                models_info.append({
                    "Model": "LSTM",
                    "Prediction": lstm_label,
                    "Confidence": lstm_conf
                })

            # --------------------------
            # Determine Overall Best Model
            # --------------------------
            best_model_info = max(models_info, key=lambda x: x["Confidence"] if x["Confidence"] is not None else 0)

            # --------------------------
            # Display Best Model
            # --------------------------
            st.markdown(
                f"<h2 style='color:{get_color(best_model_info['Prediction'])};'>🏆 Best Model: {best_model_info['Model']} → {best_model_info['Prediction']}</h2>",
                unsafe_allow_html=True
            )
            st.write(f"Confidence: {best_model_info['Confidence']:.2f}")

            # --------------------------
            # Display Table of All Predictions
            # --------------------------
            df = pd.DataFrame(models_info)
            df["Confidence"] = df["Confidence"].apply(lambda x: f"{x:.2f}" if x is not None else "-")
            st.table(df)

        except Exception as e:
            st.error(f"❌ Error: {e}")