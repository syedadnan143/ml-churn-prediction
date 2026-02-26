import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Telco Churn Prediction", layout="centered")

# -----------------------------
# LOAD MODEL ASSETS
# -----------------------------
model = joblib.load("../models/churn_model.pkl")
scaler = joblib.load("../models/scaler.pkl")
model_columns = joblib.load("../models/model_columns.pkl")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# -----------------------------
# UI HEADER
# -----------------------------
st.title("📉 Telco Customer Churn Prediction")
st.write("Predict churn probability and understand feature impact using Explainable AI.")

st.markdown("---")

# -----------------------------
# USER INPUT SECTION
# -----------------------------
st.subheader("Customer Information")

tenure = st.slider("Tenure (Months)", 0, 72, 12)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    max_value=10000.0,
    value=1000.0
)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

paperless_billing = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

st.markdown("---")

# -----------------------------
# BUILD INPUT DATA
# -----------------------------
input_data = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Contract": contract,
    "InternetService": internet_service,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
}

input_df = pd.DataFrame([input_data])

# One-hot encode
input_df = pd.get_dummies(input_df)

# Add missing columns
for col in model_columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Ensure correct order
input_df = input_df[model_columns]

# Scale input
input_scaled = scaler.transform(input_df)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Churn"):

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    st.write("Churn Probability:")
    st.progress(float(probability))
    st.write(f"Probability Score: {probability:.2f}")

    if probability > 0.75:
        st.error("🔴 High Risk of Churn")
    elif probability > 0.40:
        st.warning("🟠 Medium Risk of Churn")
    else:
        st.success("🟢 Low Risk of Churn")

    st.markdown("---")

    # -----------------------------
    # SHAP EXPLAINABILITY
    # -----------------------------
    st.subheader("🔍 Why This Prediction? (Feature Impact)")

    shap_values = explainer(input_df)

    # For binary classification, class 1 = churn
    shap_explanation = shap.Explanation(
        values=shap_values.values[0][:, 1],
        base_values=explainer.expected_value[1],
        data=input_df.iloc[0],
        feature_names=input_df.columns
    )

    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_explanation, show=False)
    st.pyplot(fig)

    st.caption("Model: Random Forest Classifier with SHAP Explainability")