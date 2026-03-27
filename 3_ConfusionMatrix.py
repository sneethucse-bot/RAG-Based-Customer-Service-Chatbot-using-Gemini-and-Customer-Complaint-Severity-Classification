import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from preprocessing import clean_text
from models import load_ml_models, load_lstm, load_vectorizer
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.title("🔍 Confusion Matrix")

ml_models = load_ml_models()
vectorizer = load_vectorizer()
lstm_model, lstm_tokenizer = load_lstm()

# Load test data
test_df = pd.read_csv(os.path.join(os.path.dirname(__file__), "../data/complaints.csv"))
X_test = test_df['message'].astype(str)
y_test = test_df['label'].astype(int)

cleaned_X_test = X_test.apply(clean_text)
X_test_vect = vectorizer.transform(cleaned_X_test)

models_list = list(ml_models.keys())
if lstm_model:
    models_list.append("LSTM")

selected_model = st.selectbox("Select Model", models_list)

if selected_model == "LSTM" and lstm_model:
    seq_pad = pad_sequences(lstm_tokenizer.texts_to_sequences(cleaned_X_test), maxlen=50)
    y_pred = np.argmax(lstm_model.predict(seq_pad), axis=1)
else:
    y_pred = ml_models[selected_model].predict(X_test_vect)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Low","Medium","High"], yticklabels=["Low","Medium","High"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(plt)