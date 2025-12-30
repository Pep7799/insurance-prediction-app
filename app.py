import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Insurance Claim Predictor",
    page_icon="💊",
    layout="wide"
)

# -----------------------------
# Subtle CSS (NO white cards)
# -----------------------------
st.markdown("""
<style>
    .title {
        font-size: 44px;
        font-weight: 700;
        color: #0f172a;
    }
    .subtitle {
        font-size: 16px;
        color: #475569;
        margin-bottom: 20px;
    }
    .section {
        margin-top: 30px;
    }
    .prediction {
        font-size: 48px;
        font-weight: 800;
        color: #0f766e;
        margin-top: 10px;
    }
    .hint {
        font-size: 14px;
        color: #64748b;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load models
# -----------------------------
scaler = joblib.load("scaler.pkl")
le_gender = joblib.load("label_encoders_gender.pkl")
le_diabetic = joblib.load("label_encoders_diabetic.pkl")
le_smoker = joblib.load("label_encoders_smoker.pkl")
model = joblib.load("best_model.pkl")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.title("🧾 Patient Information")

age = st.sidebar.slider("Age", 0, 100, 30)
bmi = st.sidebar.slider("BMI", 10.0, 60.0, 25.0)
bloodpressure = st.sidebar.slider("Blood Pressure", 60, 200, 120)
children = st.sidebar.selectbox("Number of Children", list(range(0, 9)))

st.sidebar.divider()

gender = st.sidebar.selectbox("Gender", le_gender.classes_)
diabetic = st.sidebar.selectbox("Diabetic Status", le_diabetic.classes_)
smoker = st.sidebar.selectbox("Smoker", le_smoker.classes_)

predict_btn = st.sidebar.button("💰 Predict Insurance Cost", use_container_width=True)

# -----------------------------
# Main Page
# -----------------------------
st.markdown('<div class="title">Health Insurance Claim Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predict expected insurance payment using health and lifestyle indicators.</div>',
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Input Summary (clean, no box)
# -----------------------------
st.markdown("### 📌 Input Summary")

summary_df = pd.DataFrame({
    "Age": [age],
    "BMI": [bmi],
    "Blood Pressure": [bloodpressure],
    "Children": [children],
    "Gender": [gender],
    "Diabetic": [diabetic],
    "Smoker": [smoker]
})

st.dataframe(summary_df, use_container_width=True, hide_index=True)

# -----------------------------
# Prediction
# -----------------------------
if predict_btn:
    input_data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "bmi": [bmi],
        "bloodpressure": [bloodpressure],
        "diabetic": [diabetic],
        "children": [children],
        "smoker": [smoker]
    })

    # Encode categoricals
    input_data["gender"] = le_gender.transform(input_data["gender"])
    input_data["diabetic"] = le_diabetic.transform(input_data["diabetic"])
    input_data["smoker"] = le_smoker.transform(input_data["smoker"])

    # Scale numericals
    num_cols = ["age", "bmi", "bloodpressure", "children"]
    input_data[num_cols] = scaler.transform(input_data[num_cols])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.markdown("### 💰 Estimated Insurance Payment")
    st.markdown(
        f'<div class="prediction">${prediction:,.2f}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="hint">This is an estimate based on historical insurance data.</div>',
        unsafe_allow_html=True
    )
