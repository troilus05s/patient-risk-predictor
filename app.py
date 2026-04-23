# =============================================================================
# app.py  —  Streamlit UI for Patient Disease Risk Predictor
# Run with:  streamlit run app.py
# =============================================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.prediction import predict_patient, _engineer_single_patient
from src.model_training import load_model
from src.visualization import plot_shap_waterfall

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Patient Disease Risk Predictor",
    page_icon="🏥",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load model once (cached across sessions)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model()

# ---------------------------------------------------------------------------
# Sidebar — patient input form
# ---------------------------------------------------------------------------
st.sidebar.title("🏥 Patient Details")
st.sidebar.markdown("Enter the patient's clinical parameters below.")

with st.sidebar.form("patient_form"):
    pregnancies     = st.number_input("Pregnancies",             min_value=0,   max_value=20,   value=1,    step=1)
    glucose         = st.slider(      "Glucose (mg/dL)",         min_value=50,  max_value=250,  value=120)
    blood_pressure  = st.slider(      "Blood Pressure (mm Hg)",  min_value=30,  max_value=140,  value=70)
    skin_thickness  = st.slider(      "Skin Thickness (mm)",     min_value=0,   max_value=100,  value=20)
    insulin         = st.slider(      "Insulin (mu U/ml)",       min_value=0,   max_value=900,  value=80)
    bmi             = st.slider(      "BMI (kg/m²)",             min_value=10.0,max_value=70.0, value=25.0, step=0.1)
    pedigree        = st.slider(      "Diabetes Pedigree",       min_value=0.0, max_value=2.5,  value=0.5,  step=0.01)
    age             = st.slider(      "Age (years)",             min_value=10,  max_value=100,  value=30)

    # Sample patient quick-fill
    st.markdown("---")
    use_sample = st.checkbox("Use sample high-risk patient")
    submitted = st.form_submit_button("🔍 Predict Risk", use_container_width=True)

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("🏥 Patient Disease Risk Predictor")
st.markdown(
    "This tool uses a machine learning model (PIMA Diabetes Dataset) "
    "to estimate a patient's diabetes risk level based on clinical parameters."
)
st.markdown("---")

# Override with sample patient if checkbox ticked
if use_sample:
    pregnancies, glucose, blood_pressure = 6, 148, 72
    skin_thickness, insulin, bmi         = 35, 80, 33.6
    pedigree, age                        = 0.627, 50

# ---------------------------------------------------------------------------
# Risk level colour map
# ---------------------------------------------------------------------------
RISK_COLOR = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
RISK_EMOJI = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}

if submitted or use_sample:
    with st.spinner("Running prediction ..."):
        result = predict_patient(
            pregnancies=pregnancies,
            glucose=glucose,
            blood_pressure=blood_pressure,
            skin_thickness=skin_thickness,
            insulin=insulin,
            bmi=bmi,
            diabetes_pedigree=pedigree,
            age=age,
        )

    risk   = result["risk_level"]
    prob   = result["probability"]
    color  = RISK_COLOR[risk]
    emoji  = RISK_EMOJI[risk]

    # ── Result banner ──────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 1.5, 1])

    with col1:
        st.metric("Risk Level", f"{emoji} {risk}")

    with col2:
        st.metric("Probability Score", f"{prob:.1%}")
        st.progress(float(prob))

    with col3:
        st.metric("Threshold Used",
                  "< 35% Low | 35–65% Medium | > 65% High")

    st.info(result["interpretation"])
    st.markdown("---")

    # ── Input summary ──────────────────────────────────────────────────────
    st.subheader("📋 Input Summary")
    input_df = pd.DataFrame([{
        "Pregnancies": pregnancies, "Glucose": glucose,
        "Blood Pressure": blood_pressure, "Skin Thickness": skin_thickness,
        "Insulin": insulin, "BMI": bmi,
        "Diabetes Pedigree": pedigree, "Age": age,
    }])
    st.dataframe(input_df, use_container_width=True)

    # ── SHAP explanation ───────────────────────────────────────────────────
    st.subheader("🔍 Why this prediction? (SHAP Explanation)")
    st.markdown(
        "The waterfall plot below shows which features pushed the risk score "
        "**up** (red) or **down** (blue) for this specific patient."
    )

    try:
        pipeline = get_model()
        raw_df   = pd.DataFrame([{
            "Pregnancies": pregnancies, "Glucose": glucose,
            "BloodPressure": blood_pressure, "SkinThickness": skin_thickness,
            "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree, "Age": age,
        }])
        patient_features = _engineer_single_patient(raw_df)
        feature_names    = list(patient_features.columns)

        fig = plot_shap_waterfall(pipeline, patient_features, feature_names)
        st.pyplot(fig, use_container_width=True)

    except Exception as e:
        st.warning(
            f"SHAP plot unavailable (model may be Logistic Regression "
            f"which uses a different SHAP explainer). Error: {e}"
        )

    # ── Probability gauge ──────────────────────────────────────────────────
    st.subheader("📊 Risk Probability Gauge")
    fig_g, ax = plt.subplots(figsize=(8, 1.2))
    ax.barh(["Risk"], [prob],        color=color,   height=0.5)
    ax.barh(["Risk"], [1 - prob],   color="#ecf0f1", height=0.5, left=prob)
    ax.axvline(0.35, color="#f39c12", lw=1.5, ls="--", label="Medium threshold (35%)")
    ax.axvline(0.65, color="#e74c3c", lw=1.5, ls="--", label="High threshold (65%)")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Predicted Probability: {prob:.1%}", fontsize=11)
    fig_g.tight_layout()
    st.pyplot(fig_g, use_container_width=True)

else:
    st.markdown(
        "👈 **Fill in the patient details in the sidebar and click Predict Risk** "
        "to see the diabetes risk assessment."
    )
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/"
        "Stylised_atom_with_three_Bohr_model_orbits_and_stylised_nucleus.svg/"
        "240px-Stylised_atom_with_three_Bohr_model_orbits_and_stylised_nucleus.svg.png",
        width=80,
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "⚠️ Disclaimer: This tool is for educational purposes only. "
    "It is not a substitute for clinical diagnosis or professional medical advice. "
    "| Dataset: PIMA Indians Diabetes (UCI ML Repository)"
)
