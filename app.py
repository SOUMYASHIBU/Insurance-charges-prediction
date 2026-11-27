import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Insurance Charges Predictor", page_icon="🏥", layout="centered")
st.title("Health Insurance Charges Predictor")
st.caption("Multiple Linear Regression | Model inference")

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "linear_regression_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")
    return model, scaler, feature_columns

try:
    model, scaler, feature_columns = load_artifacts()
except FileNotFoundError as exc:
    st.error(f"Missing model artifact: {exc.filename}. Run the notebook's save-artifacts cell first and place all three .pkl files beside app.py.")
    st.stop()

expected_features = [
    "age", "claim_amount", "past_consultations", "num_of_steps",
    "hospital_expenditure", "number_of_past_hospitalizations",
    "annual_salary", "children", "sex", "smoker"
]
if list(feature_columns) != expected_features:
    st.error("The saved feature order does not match the features expected by this application. Check the training notebook.")
    st.stop()

st.subheader("Enter customer information")
with st.form("customer_form"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=0, max_value=120, value=40, step=1)
        claim_amount = st.number_input("Claim amount", min_value=0.0, value=30000.0, step=1000.0)
        past_consultations = st.number_input("Past consultations", min_value=0, value=15, step=1)
        num_of_steps = st.number_input("Number of steps", min_value=0, value=900000, step=1000)
        hospital_expenditure = st.number_input("Hospital expenditure", min_value=0.0, value=8000000.0, step=100000.0)
    with c2:
        past_hospitalizations = st.number_input("Past hospitalizations", min_value=0, value=1, step=1)
        annual_salary = st.number_input("Annual salary", min_value=0.0, value=150000000.0, step=100000.0)
        children = st.number_input("Number of children", min_value=0, value=2, step=1)
        sex_label = st.selectbox("Sex", ["Female", "Male"])
        smoker_label = st.selectbox("Smoking status", ["No", "Yes"])

    submitted = st.form_submit_button("Predict insurance charges", type="primary", use_container_width=True)

if submitted:
    # Match the LabelEncoder mappings used in the notebook.
    sex_encoded = 0 if sex_label == "Female" else 1
    smoker_encoded = 0 if smoker_label == "No" else 1

    input_data = pd.DataFrame([{
        "age": age,
        "claim_amount": claim_amount,
        "past_consultations": past_consultations,
        "num_of_steps": num_of_steps,
        "hospital_expenditure": hospital_expenditure,
        "number_of_past_hospitalizations": past_hospitalizations,
        "annual_salary": annual_salary,
        "children": children,
        "sex": sex_encoded,
        "smoker": smoker_encoded,
    }], columns=feature_columns)

    # Apply the SAME scaler fitted on X_train. Never fit a new scaler here.
    scaled_input = scaler.transform(input_data)
    prediction = float(model.predict(scaled_input)[0])

    st.success("Prediction completed")
    st.metric("Estimated insurance charges", f"{prediction:,.2f}")
    st.caption("This is a machine-learning estimate based on the supplied data, not an insurance quote or financial decision.")
