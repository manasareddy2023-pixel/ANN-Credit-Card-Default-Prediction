import streamlit as st
import numpy as np
import pandas as pd
import joblib

# --------------------------------
# TensorFlow Diagnostic Check
# --------------------------------

try:
    import tensorflow as tf

    print("TENSORFLOW IMPORT SUCCESS")
    print("TensorFlow version:", tf.__version__)

    load_model = tf.keras.models.load_model

except Exception as e:
    print("TENSORFLOW IMPORT ERROR:", repr(e))
    raise

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Credit Card Default Risk Prediction",
    page_icon="💳",
    layout="wide"
)

# --------------------------------
# Load Saved Model and Files
# --------------------------------

@st.cache_resource
def load_artifacts():

    model = load_model("ann_model.keras")

    scaler = joblib.load("scaler.pkl")

    feature_columns = joblib.load("feature_columns.pkl")

    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_artifacts()

except Exception as e:
    st.error("Error loading model files.")
    st.exception(e)
    st.stop()


# --------------------------------
# Application Title
# --------------------------------

st.title("💳 Credit Card Default Risk Prediction")

st.write(
    "This application predicts whether a customer is likely "
    "to default on their credit card payment using an ANN model."
)

st.divider()


# --------------------------------
# Customer Information
# --------------------------------

st.subheader("Enter Customer Details")

col1, col2, col3 = st.columns(3)

with col1:

    LIMIT_BAL = st.number_input(
        "Credit Limit",
        min_value=0,
        value=50000
    )

    AGE = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    SEX = st.selectbox(
        "Gender",
        [1, 2],
        format_func=lambda x: "Male" if x == 1 else "Female"
    )

    EDUCATION = st.selectbox(
        "Education",
        [1, 2, 3, 4, 5, 6, 0],
        format_func=lambda x: {
            1: "Graduate School",
            2: "University",
            3: "High School",
            4: "Others",
            5: "Unknown",
            6: "Unknown",
            0: "Unknown"
        }[x]
    )

    MARRIAGE = st.selectbox(
        "Marriage",
        [1, 2, 3, 0],
        format_func=lambda x: {
            1: "Married",
            2: "Single",
            3: "Other",
            0: "Unknown"
        }[x]
    )


with col2:

    PAY_0 = st.selectbox("Payment Status September", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    PAY_2 = st.selectbox("Payment Status August", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    PAY_3 = st.selectbox("Payment Status July", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    PAY_4 = st.selectbox("Payment Status June", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    PAY_5 = st.selectbox("Payment Status May", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    PAY_6 = st.selectbox("Payment Status April", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])


with col3:

    BILL_AMT1 = st.number_input("Bill Amount September", value=10000)

    BILL_AMT2 = st.number_input("Bill Amount August", value=10000)

    BILL_AMT3 = st.number_input("Bill Amount July", value=10000)

    BILL_AMT4 = st.number_input("Bill Amount June", value=10000)

    BILL_AMT5 = st.number_input("Bill Amount May", value=10000)

    BILL_AMT6 = st.number_input("Bill Amount April", value=10000)


# --------------------------------
# Payment Amounts
# --------------------------------

st.subheader("Previous Payment Amounts")

pay_col1, pay_col2, pay_col3 = st.columns(3)

with pay_col1:

    PAY_AMT1 = st.number_input("Payment Amount September", value=2000)

    PAY_AMT2 = st.number_input("Payment Amount August", value=2000)


with pay_col2:

    PAY_AMT3 = st.number_input("Payment Amount July", value=2000)

    PAY_AMT4 = st.number_input("Payment Amount June", value=2000)


with pay_col3:

    PAY_AMT5 = st.number_input("Payment Amount May", value=2000)

    PAY_AMT6 = st.number_input("Payment Amount April", value=2000)


# --------------------------------
# Prediction
# --------------------------------

st.divider()

if st.button("Predict Default Risk", type="primary"):

    input_data = pd.DataFrame({

        "LIMIT_BAL": [LIMIT_BAL],
        "SEX": [SEX],
        "AGE": [AGE],
        "PAY_0": [PAY_0],
        "PAY_2": [PAY_2],
        "PAY_3": [PAY_3],
        "PAY_4": [PAY_4],
        "PAY_5": [PAY_5],
        "PAY_6": [PAY_6],
        "BILL_AMT1": [BILL_AMT1],
        "BILL_AMT2": [BILL_AMT2],
        "BILL_AMT3": [BILL_AMT3],
        "BILL_AMT4": [BILL_AMT4],
        "BILL_AMT5": [BILL_AMT5],
        "BILL_AMT6": [BILL_AMT6],
        "PAY_AMT1": [PAY_AMT1],
        "PAY_AMT2": [PAY_AMT2],
        "PAY_AMT3": [PAY_AMT3],
        "PAY_AMT4": [PAY_AMT4],
        "PAY_AMT5": [PAY_AMT5],
        "PAY_AMT6": [PAY_AMT6],
        "EDUCATION": [EDUCATION],
        "MARRIAGE": [MARRIAGE]

    })

    # --------------------------------
    # One-Hot Encoding
    # --------------------------------

    input_data["EDUCATION"] = input_data["EDUCATION"].replace({
        1: "Graduate school",
        2: "University",
        3: "High School",
        4: "Others",
        5: "Unknown",
        6: "Unknown",
        0: "Unknown"
    })

    input_data["MARRIAGE"] = input_data["MARRIAGE"].replace({
        1: "Married",
        2: "Single",
        3: "Other",
        0: "Unknown"
    })

    input_data = pd.get_dummies(
        input_data,
        columns=["EDUCATION", "MARRIAGE"]
    )

    # --------------------------------
    # Match Training Columns
    # --------------------------------

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # --------------------------------
    # Feature Scaling
    # --------------------------------

    input_scaled = scaler.transform(input_data)

    # --------------------------------
    # ANN Prediction
    # --------------------------------

    prediction_probability = model.predict(
        input_scaled,
        verbose=0
    )[0][0]

    prediction = 1 if prediction_probability >= 0.5 else 0

    # --------------------------------
    # Display Result
    # --------------------------------

    st.subheader("Prediction Result")

    st.metric(
        "Default Probability",
        f"{prediction_probability * 100:.2f}%"
    )

    if prediction == 1:

        st.error(
            "⚠️ High Risk: Customer is likely to default."
        )

    else:

        st.success(
            "✅ Low Risk: Customer is unlikely to default."
        )