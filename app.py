import streamlit as st
import numpy as np
import pandas as pd

# --------------------------------
# Joblib Diagnostic Check
# --------------------------------

try:
    import joblib
    print("JOBLIB IMPORT SUCCESS")
    print("Joblib version:", joblib.__version__)
except Exception as e:
    print("JOBLIB IMPORT ERROR:", repr(e))

from tensorflow.keras.models import load_model

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Credit Card Default Risk Prediction",
    page_icon="💳",
    layout="wide"
)

# --------------------------------
# Load Saved Model and Preprocessing Objects
# --------------------------------

@st.cache_resource
def load_artifacts():
    model = load_model("ann_model.keras")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, feature_columns

model, scaler, feature_columns = load_artifacts()

# --------------------------------
# Application Title
# --------------------------------

st.title("💳 Credit Card Default Risk Prediction")

st.write(
    "Predict whether a credit card customer is likely "
    "to default on their next payment using an Artificial Neural Network (ANN)."
)

st.divider()

# --------------------------------
# User Input
# --------------------------------

st.subheader("Enter Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    limit_bal = st.number_input(
        "Credit Limit",
        min_value=0,
        value=50000,
        step=1000
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    sex = st.selectbox("Gender", [1, 2])

    education = st.selectbox(
        "Education",
        [0, 1, 2, 3, 4, 5, 6]
    )

with col2:
    marriage = st.selectbox(
        "Marriage",
        [0, 1, 2, 3]
    )

    pay_0 = st.selectbox("PAY_0", list(range(-2, 9)))
    pay_2 = st.selectbox("PAY_2", list(range(-2, 9)))
    pay_3 = st.selectbox("PAY_3", list(range(-2, 9)))

with col3:
    pay_4 = st.selectbox("PAY_4", list(range(-2, 9)))
    pay_5 = st.selectbox("PAY_5", list(range(-2, 9)))
    pay_6 = st.selectbox("PAY_6", list(range(-2, 9)))

st.divider()

# --------------------------------
# Payment and Bill Details
# --------------------------------

st.subheader("Payment and Bill Details")

col4, col5 = st.columns(2)

with col4:
    bill_amt1 = st.number_input("Bill Amount 1", value=5000)
    bill_amt2 = st.number_input("Bill Amount 2", value=5000)
    bill_amt3 = st.number_input("Bill Amount 3", value=5000)
    bill_amt4 = st.number_input("Bill Amount 4", value=5000)
    bill_amt5 = st.number_input("Bill Amount 5", value=5000)
    bill_amt6 = st.number_input("Bill Amount 6", value=5000)

with col5:
    pay_amt1 = st.number_input("Payment Amount 1", value=2000)
    pay_amt2 = st.number_input("Payment Amount 2", value=2000)
    pay_amt3 = st.number_input("Payment Amount 3", value=2000)
    pay_amt4 = st.number_input("Payment Amount 4", value=2000)
    pay_amt5 = st.number_input("Payment Amount 5", value=2000)
    pay_amt6 = st.number_input("Payment Amount 6", value=2000)

# --------------------------------
# Prediction
# --------------------------------

if st.button("Predict Default Risk", type="primary"):

    input_data = {
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        "PAY_0": pay_0,
        "PAY_2": pay_2,
        "PAY_3": pay_3,
        "PAY_4": pay_4,
        "PAY_5": pay_5,
        "PAY_6": pay_6,
        "BILL_AMT1": bill_amt1,
        "BILL_AMT2": bill_amt2,
        "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4,
        "BILL_AMT5": bill_amt5,
        "BILL_AMT6": bill_amt6,
        "PAY_AMT1": pay_amt1,
        "PAY_AMT2": pay_amt2,
        "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4,
        "PAY_AMT5": pay_amt5,
        "PAY_AMT6": pay_amt6
    }

    input_df = pd.DataFrame([input_data])

    # One-hot encode categorical columns
    input_df = pd.get_dummies(
        input_df,
        columns=["EDUCATION", "MARRIAGE"],
        dtype=int
    )

    # Match training feature columns and order
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale input data
    input_scaled = scaler.transform(input_df)

    # ANN prediction
    prediction = model.predict(input_scaled, verbose=0)

    probability = float(np.asarray(prediction).reshape(-1)[0])

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Default Probability",
        f"{probability * 100:.2f}%"
    )

    if probability >= 0.5:
        st.error("⚠️ High Risk: Customer is likely to default.")
        st.write("Prediction: **Default (1)**")
    else:
        st.success("✅ Low Risk: Customer is unlikely to default.")
        st.write("Prediction: **No Default (0)**")

    st.caption(
        "This prediction is based on the trained ANN model "
        "and is intended for educational purposes."
    )
