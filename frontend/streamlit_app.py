import streamlit as st
import requests

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction System")
st.write("Enter the patient's details below.")

# ==========================================
# User Inputs
# ==========================================

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=45
)

cp = st.selectbox(
    "Chest Pain Type",
    [0, 1, 2, 3]
)

trestbps = st.number_input(
    "Resting Blood Pressure",
    min_value=50,
    max_value=250,
    value=120
)

chol = st.number_input(
    "Cholesterol",
    min_value=100,
    max_value=600,
    value=200
)

thalach = st.number_input(
    "Maximum Heart Rate",
    min_value=50,
    max_value=250,
    value=150
)

oldpeak = st.number_input(
    "ST Depression (Oldpeak)",
    min_value=0.0,
    max_value=10.0,
    value=1.0,
    step=0.1
)

# ==========================================
# Prediction Button
# ==========================================

if st.button("Predict Heart Disease"):

    payload = {
        "age": int(age),
        "cp": int(cp),
        "trestbps": int(trestbps),
        "chol": int(chol),
        "thalach": int(thalach),
        "oldpeak": float(oldpeak)
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )

        if response.status_code == 200:

            result = response.json()

            st.success(result["result"])

            if result["prediction"] == 1:
                st.error("⚠️ Heart Disease Detected")
            else:
                st.success("✅ No Heart Disease")

        else:
            st.error("API Error")
            st.code(response.text)

    except Exception as e:
        st.error(f"Connection Error: {e}")