import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model

# ────────────────────────────────────────────────
# Page config
# ────────────────────────────────────────────────
st.set_page_config(page_title="Triage Priority Predictor", layout="centered")

st.title("🩺 Patient Triage Priority Predictor")
st.markdown("""
This app predicts triage priority (**green**, **yellow**, **orange**, **red**) based on patient features.  
Enter the values below and click **Predict**.
""")

@st.cache_resource
def load_artifacts():
    model = load_model("triage_model_improved_v2.keras") 
    preprocessor = joblib.load("preprocessor_v2.joblib")
    label_encoder = joblib.load("label_encoder_v2.joblib")
    return model, preprocessor, label_encoder

model, preprocessor, label_encoder = load_artifacts()

st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=50.0, step=1.0)
    gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
    chest_pain_type = st.selectbox("Chest Pain Type", options=[1,2,3,4], format_func=str)  # adjust options if named
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=50.0, max_value=250.0, value=120.0)
    cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=50.0, max_value=600.0, value=200.0)

with col2:
    max_heart_rate = st.number_input("Max Heart Rate", min_value=50.0, max_value=250.0, value=150.0)
    exercise_angina = st.selectbox("Exercise Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    plasma_glucose = st.number_input("Plasma Glucose", min_value=0.0, max_value=300.0, value=100.0)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=25.0)
    insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=1000.0, value=100.0)

col3, col4 = st.columns(2)

with col3:
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    hypertension = st.selectbox("Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col4:
    heart_disease = st.selectbox("Heart Disease", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    residence_type = st.selectbox("Residence Type", options=["Urban", "Rural"])
    smoking_status = st.selectbox("Smoking Status", options=["never smoked", "formerly smoked", "smokes", "Unknown"])

input_data = pd.DataFrame([{
    'age': age,
    'gender': gender,
    'chest pain type': chest_pain_type,
    'blood pressure': blood_pressure,
    'cholesterol': cholesterol,
    'max heart rate': max_heart_rate,
    'exercise angina': exercise_angina,
    'plasma glucose': plasma_glucose,
    'skin_thickness': skin_thickness,
    'insulin': insulin,
    'bmi': bmi,
    'diabetes_pedigree': diabetes_pedigree,
    'hypertension': hypertension,
    'heart_disease': heart_disease,
    'Residence_type': residence_type,
    'smoking_status': smoking_status,
}])

# ────────────────────────────────────────────────
# Predict button
# ────────────────────────────────────────────────
if st.button("Predict Triage Priority", type="primary"):
    input_preprocessed = preprocessor.transform(input_data)
    
    # Get prediction
    probs = model.predict(input_preprocessed)[0]
    pred_class_idx = np.argmax(probs)
    predicted_class = label_encoder.inverse_transform([pred_class_idx])[0]
    
    # Confidence
    confidence = probs[pred_class_idx] * 100
    
    # Color-coded result
    colors = {
        "green": "green",
        "yellow": "orange",
        "orange": "#FF6B00",  
        "red": "red"
    }
    color = colors.get(predicted_class.lower(), "gray")
    
    st.markdown(f"### Predicted Triage: **{predicted_class.upper()}**")
    st.markdown(f"<h2 style='color:{color};'>Priority Level: {predicted_class.upper()}</h2>", unsafe_allow_html=True)
    st.progress(float(confidence / 100))
    st.caption(f"Confidence: {confidence:.1f}%")
    
    # Show probabilities for all classes
    st.subheader("Prediction Probabilities")
    prob_df = pd.DataFrame({
        "Class": label_encoder.classes_,
        "Probability": probs * 100
    }).sort_values("Probability", ascending=False)
    st.bar_chart(prob_df.set_index("Class")["Probability"])

    if predicted_class == "red":
        st.error("**Immediate attention required!** Life-threatening condition likely.")
    elif predicted_class == "orange":
        st.warning("**Very urgent** — see doctor soon.")
    elif predicted_class == "yellow":
        st.info("**Moderate priority** — timely care needed.")
    else:
        st.success("**Low priority** — non-urgent.")

st.markdown("---")
st.caption("Model trained on mixed heart/diabetes features | Built with Streamlit & TensorFlow")