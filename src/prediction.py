# =============================================================================
# prediction.py
# Exposes predict_patient() — the clean external API for making
# a risk prediction on a single new patient.
# Called by app.py (Streamlit UI) and usable standalone in a script.
# =============================================================================

import pandas as pd

from src.config import RISK_THRESHOLDS
from src.model_training import load_model


# ---------------------------------------------------------------------------
# Internal: feature engineering (mirrors data_preprocessing.py)
# Applied to a single-row DataFrame so the Pipeline sees the same features
# as during training.
# ---------------------------------------------------------------------------
def _engineer_single_patient(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replicate the feature engineering step for inference.
    Must stay in sync with engineer_features() in data_preprocessing.py.
    """
    df = df.copy()
    df["glucose_bmi_ratio"]    = df["Glucose"] / (df["BMI"] + 1e-6)
    df["age_glucose_product"]  = df["Age"] * df["Glucose"]
    df["insulin_resistance"]   = df["Glucose"] * df["Insulin"]
    df["lifestyle_score"]      = (
        0.5 * df["BMI"]
        + 0.3 * df["BloodPressure"]
        + 0.2 * df["Pregnancies"]
    )
    return df


# ---------------------------------------------------------------------------
# Internal: map probability to risk label
# ---------------------------------------------------------------------------
def _probability_to_risk(prob: float) -> str:
    """Convert a [0,1] probability into a human-readable risk level."""
    for label, (low, high) in RISK_THRESHOLDS.items():
        if low <= prob < high:
            return label
    return "High"   # fallback for prob == 1.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def predict_patient(
    pregnancies:      float,
    glucose:          float,
    blood_pressure:   float,
    skin_thickness:   float,
    insulin:          float,
    bmi:              float,
    diabetes_pedigree: float,
    age:              float,
    model_path: str = None,
) -> dict:
    """
    Predict diabetes risk for a single patient.

    Parameters
    ----------
    pregnancies       : Number of pregnancies
    glucose           : Plasma glucose concentration (mg/dL)
    blood_pressure    : Diastolic blood pressure (mm Hg)
    skin_thickness    : Triceps skin fold thickness (mm)
    insulin           : 2-Hour serum insulin (mu U/ml)
    bmi               : Body mass index (kg/m²)
    diabetes_pedigree : Diabetes pedigree function (genetic risk proxy)
    age               : Age in years
    model_path        : Optional override for model file path

    Returns
    -------
    dict with keys:
        risk_level   : "Low" | "Medium" | "High"
        probability  : float  [0.0, 1.0]
        interpretation : str  (plain-English explanation)
    """
    # --- 1. Load model (cached after first call in Streamlit) ---
    kwargs = {"path": model_path} if model_path else {}
    pipeline = load_model(**kwargs)

    # --- 2. Build raw feature DataFrame ---
    raw_input = pd.DataFrame([{
        "Pregnancies":               pregnancies,
        "Glucose":                   glucose,
        "BloodPressure":             blood_pressure,
        "SkinThickness":             skin_thickness,
        "Insulin":                   insulin,
        "BMI":                       bmi,
        "DiabetesPedigreeFunction":  diabetes_pedigree,
        "Age":                       age,
    }])

    # --- 3. Engineer features (same as training) ---
    patient_features = _engineer_single_patient(raw_input)

    # --- 4. Predict ---
    probability = float(pipeline.predict_proba(patient_features)[0, 1])
    risk_level  = _probability_to_risk(probability)

    # --- 5. Human-readable interpretation ---
    interpretations = {
        "Low": (
            f"The model estimates a {probability:.1%} probability of diabetes. "
            "This falls in the Low risk range. Maintain a healthy lifestyle "
            "and routine check-ups."
        ),
        "Medium": (
            f"The model estimates a {probability:.1%} probability of diabetes. "
            "This is a Medium risk result. Consider lifestyle modifications "
            "(diet, exercise) and consult a healthcare provider."
        ),
        "High": (
            f"The model estimates a {probability:.1%} probability of diabetes. "
            "This is a High risk result. It is strongly recommended to consult "
            "a doctor for clinical evaluation and diagnostic tests."
        ),
    }

    result = {
        "risk_level":      risk_level,
        "probability":     round(probability, 4),
        "interpretation":  interpretations[risk_level],
    }

    return result


# ---------------------------------------------------------------------------
# CLI demo — python -m src.prediction
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Sample patient (matches a high-risk profile in the PIMA dataset)
    result = predict_patient(
        pregnancies=6,
        glucose=148,
        blood_pressure=72,
        skin_thickness=35,
        insulin=0,
        bmi=33.6,
        diabetes_pedigree=0.627,
        age=50,
    )
    print("\n── Prediction Result ──")
    print(f"  Risk Level  : {result['risk_level']}")
    print(f"  Probability : {result['probability']:.4f}")
    print(f"  Note        : {result['interpretation']}")
