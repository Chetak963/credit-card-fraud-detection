import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("💳 Credit Card Fraud Detection App")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    # DROP target column if present
    if "Class" in data.columns:
        data = data.drop("Class", axis=1)

    # Scale Amount
    if "Amount" in data.columns:
        data["Amount"] = scaler.transform(data[["Amount"]])

    predictions = model.predict(data)
    probabilities = model.predict_proba(data)[:, 1]

    data["Fraud_Prediction"] = predictions
    data["Fraud_Probability"] = probabilities

    st.write(data.head())

    fraud_count = data["Fraud_Prediction"].sum()
    st.write(f"🚨 Fraud Transactions Detected: {fraud_count}")