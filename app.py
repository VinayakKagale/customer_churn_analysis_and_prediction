import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD MODEL & ENCODERS
# =========================

model = joblib.load("churn_model.pkl")
encoders = joblib.load("encoders.pkl")

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# =========================
# TITLE
# =========================

st.title("📊 Customer Churn Prediction Dashboard")

st.write("Enter customer details to predict customer churn")

# =========================
# INPUTS
# =========================

# Gender
gender = st.selectbox(
    "Gender",
    encoders['Gender'].classes_
)

# Age Group
age_group = st.selectbox(
    "Age Group",
    [
        "Young(<25)",
        "Adult(25-40)",
        "Middle(40-65)",
        "Senior(>65)"
    ]
)

# Convert Age Group → Age
if age_group == "Young(<25)":
    age = 22

elif age_group == "Adult(25-40)":
    age = 32

elif age_group == "Middle(40-65)":
    age = 50

else:
    age = 70

# Tenure Group
tenure_group = st.selectbox(
    "Tenure Group",
    [
        "0-12 Months",
        "1-2 Years",
        "2-3 Years",
        "3-4 Years",
        "4-5 Years",
        "5+ Years"
    ]
)

# Convert Tenure Group → Numeric Tenure
if tenure_group == "0-12 Months":
    tenure = 6

elif tenure_group == "1-2 Years":
    tenure = 18

elif tenure_group == "2-3 Years":
    tenure = 30

elif tenure_group == "3-4 Years":
    tenure = 42

elif tenure_group == "4-5 Years":
    tenure = 54

else:
    tenure = 72

# Monthly Charges
monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=50.0
)

# Contract
contract = st.selectbox(
    "Contract",
    encoders['Contract'].classes_
)

# Payment Method
payment = st.selectbox(
    "Payment Method",
    encoders['PaymentMethod'].classes_
)

# Total Charges
total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

# =========================
# PREDICTION BUTTON
# =========================

if st.button("Predict Churn"):

    # Encode categorical variables
    gender_encoded = encoders['Gender'].transform([gender])[0]

    contract_encoded = encoders['Contract'].transform([contract])[0]

    payment_encoded = encoders['PaymentMethod'].transform([payment])[0]

    # Create input dataframe
    input_data = pd.DataFrame({
        'Age': [age],
        'Gender': [gender_encoded],
        'Tenure': [tenure],
        'MonthlyCharges': [monthly],
        'Contract': [contract_encoded],
        'PaymentMethod': [payment_encoded],
        'TotalCharges': [total]
    })

    # Match training columns
    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Prediction
    prediction = model.predict(input_data)[0]

    # Probability
    probability = model.predict_proba(input_data)[0][1]

    # =========================
    # OUTPUT
    # =========================

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")

    else:
        st.success("✅ Customer is likely to Stay")

    st.write(f"### Churn Probability: {probability:.2f}")

    # Risk level
    if probability > 0.7:
        st.warning("🔴 High Risk Customer")

    elif probability > 0.4:
        st.info("🟠 Medium Risk Customer")

    else:
        st.success("🟢 Low Risk Customer")