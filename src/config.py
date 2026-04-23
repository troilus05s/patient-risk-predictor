# =============================================================================
# config.py  (updated)
# Central configuration for the Patient Disease Risk Predictor.
# Changes: removed use_label_encoder (deprecated), added GridSearch grids,
# added CLASSIFICATION_THRESHOLD for improved recall.
# =============================================================================

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RAW_DATA_PATH   = os.path.join(DATA_DIR,   "diabetes.csv")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

# ---------------------------------------------------------------------------
# Dataset column names
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Outcome"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

ZERO_AS_NULL_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# ---------------------------------------------------------------------------
# Risk thresholds  (probability → label shown in UI)
# ---------------------------------------------------------------------------
RISK_THRESHOLDS = {
    "Low":    (0.00, 0.35),
    "Medium": (0.35, 0.65),
    "High":   (0.65, 1.01),
}

# Classification threshold for predict()
# Default sklearn is 0.50 — lowering to 0.40 improves recall
# (catches more diabetics at cost of slightly more false positives)
CLASSIFICATION_THRESHOLD = 0.40

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE    = 0.20
RANDOM_STATE = 42
CV_FOLDS     = 5

# ---------------------------------------------------------------------------
# Base model hyperparameters
# ---------------------------------------------------------------------------
LOGISTIC_REGRESSION_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 8,
    "min_samples_split": 5,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

XGBOOST_PARAMS = {
    # use_label_encoder removed — deprecated in newer XGBoost
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 1.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
}

# ---------------------------------------------------------------------------
# GridSearchCV parameter grids
# Used by model_training.py when USE_GRID_SEARCH = True
# ---------------------------------------------------------------------------
LR_PARAM_GRID = {
    "model__C":            [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
    "model__solver":       ["lbfgs", "liblinear"],
    "model__class_weight": ["balanced", None],
}

RF_PARAM_GRID = {
    "model__n_estimators":      [100, 200, 300],
    "model__max_depth":         [4, 6, 8, None],
    "model__min_samples_split": [2, 5, 10],
}

XGB_PARAM_GRID = {
    "model__n_estimators":     [100, 200],
    "model__max_depth":        [3, 5, 7],
    "model__learning_rate":    [0.01, 0.05, 0.1],
    "model__scale_pos_weight": [1.0, 1.5, 1.8, 2.0],
}
