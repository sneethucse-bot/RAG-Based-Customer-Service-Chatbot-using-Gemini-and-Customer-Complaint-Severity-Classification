# 2_Comparison.py
import os
import sys
import pickle
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add src folder to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from preprocessing import clean_text
from models import load_ml_model, load_ml_models, load_vectorizer, load_lstm_model

st.set_page_config(page_title="📊 Model Comparison", layout="wide")
st.title("📊 Model Comparison Dashboard")

# ---------------- Paths ---------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../data/complaints.csv")
MODEL_DIR = os.path.join(BASE_DIR, "../models")

# ---------------- Load test data ---------------- #
if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found at: {DATA_PATH}")
    st.stop()

test_df = pd.read_csv(DATA_PATH)

if 'message' not in test_df.columns or 'label' not in test_df.columns:
    st.error("Dataset must contain 'message' and 'label' columns")
    st.stop()

X_test = test_df['message'].astype(str)
y_test = test_df['label'].astype(int)

cleaned_X_test = X_test.apply(clean_text)

# ---------------- Load vectorizer ---------------- #
try:
    vectorizer = load_vectorizer(os.path.join(MODEL_DIR, "vectorizer.pkl"))
except FileNotFoundError:
    st.error("Vectorizer not found! Please run train_models.py first.")
    st.stop()

X_test_vect = vectorizer.transform(cleaned_X_test)

# ---------------- Load ML models ---------------- #
ml_model_files = {
    "RandomForest": "RandomForest.pkl",
    "LogisticRegression": "LogisticRegression.pkl",
    "SVM": "SVM.pkl",
    "XGBoost": "XGBoost.pkl"
}

ml_models = {}
for name, file in ml_model_files.items():
    try:
        ml_models[name] = load_ml_model(file)
    except FileNotFoundError:
        st.error(f"{name} model not found! Please run train_models.py first.")
        st.stop()

# ---------------- Load LSTM model ---------------- #
try:
    lstm_model, lstm_tokenizer = load_lstm_model()
    lstm_exists = True
except FileNotFoundError:
    st.warning("LSTM model or tokenizer not found. Skipping LSTM.")
    lstm_exists = False

# ---------------- Evaluate ML models ---------------- #
results = []

for name, model in ml_models.items():
    y_pred = model.predict(X_test_vect)
    acc = (y_pred == y_test).mean()
    results.append({"Model": name, "Accuracy": acc})

# ---------------- Evaluate LSTM ---------------- #
if lstm_exists:
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    seq_pad = pad_sequences(lstm_tokenizer.texts_to_sequences(cleaned_X_test), maxlen=50)
    y_pred_lstm = np.argmax(lstm_model.predict(seq_pad), axis=1)
    acc = (y_pred_lstm == y_test).mean()
    results.append({"Model": "LSTM", "Accuracy": acc})

# ---------------- Display Results ---------------- #
df_results = pd.DataFrame(results)
st.subheader("📈 Accuracy Comparison")
st.dataframe(df_results.sort_values(by="Accuracy", ascending=False))

# ---------------- Plot Bar Chart ---------------- #
plt.figure(figsize=(8,5))
plt.bar(df_results['Model'], df_results['Accuracy'], color='skyblue')
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.title("Model Accuracy Comparison")
st.pyplot(plt)