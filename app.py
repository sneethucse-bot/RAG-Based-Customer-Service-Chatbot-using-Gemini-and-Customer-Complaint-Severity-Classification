# app.py
import streamlit as st

st.set_page_config(
    page_title="Customer Complaint Priority Classifier",
    page_icon="📢",
    layout="wide"
)

st.title("📢 Customer Complaint Priority Classification")
st.write(
    """
Welcome to the **Customer Complaint Priority Classifier** app!

Use the sidebar to navigate between pages:
1. **Predict** – Predict the priority of a single complaint.
2. **Comparison** – Compare ML and LSTM models on test data.
3. **Confusion Matrix** – Visualize confusion matrices for each model.
"""
)
st.info("Select a page from the sidebar to get started!")