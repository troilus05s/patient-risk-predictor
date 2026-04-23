# =============================================================================
# model_training.py  (updated)
# Changes:
#   - Added USE_GRID_SEARCH flag (set True to run hyperparameter tuning)
#   - Added custom threshold prediction (0.40 instead of 0.50)
#   - Removed deprecated use_label_encoder from XGBoost
# =============================================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from xgboost import XGBClassifier

from src.config import (
    MODEL_SAVE_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    CV_FOLDS,
    CLASSIFICATION_THRESHOLD,
    LOGISTIC_REGRESSION_PARAMS,
    RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS,
    LR_PARAM_GRID,
    RF_PARAM_GRID,
    XGB_PARAM_GRID,
)

# Set to True to run GridSearchCV (slower — ~5 min — but better metrics)
USE_GRID_SEARCH = False


# ---------------------------------------------------------------------------
# 1. Build pipelines
# ---------------------------------------------------------------------------
def build_pipelines() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LogisticRegression(**LOGISTIC_REGRESSION_PARAMS)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestClassifier(**RANDOM_FOREST_PARAMS)),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  XGBClassifier(**XGBOOST_PARAMS)),
        ]),
    }


# ---------------------------------------------------------------------------
# 2. GridSearchCV (optional — toggle USE_GRID_SEARCH above)
# ---------------------------------------------------------------------------
PARAM_GRIDS = {
    "Logistic Regression": LR_PARAM_GRID,
    "Random Forest":       RF_PARAM_GRID,
    "XGBoost":             XGB_PARAM_GRID,
}

def tune_pipelines(pipelines: dict, X_train, y_train) -> dict:
    """
    Run GridSearchCV on every pipeline using ROC-AUC as the scoring metric.
    Returns new dict of best-param pipelines.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    tuned = {}

    for name, pipeline in pipelines.items():
        print(f"\n[tune_pipelines] Tuning: {name} ...")
        grid = GridSearchCV(
            pipeline,
            param_grid=PARAM_GRIDS[name],
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
        grid.fit(X_train, y_train)
        print(f"  Best params : {grid.best_params_}")
        print(f"  Best ROC-AUC: {grid.best_score_:.4f}")
        tuned[name] = grid.best_estimator_

    return tuned


# ---------------------------------------------------------------------------
# 3. Cross-validate
# ---------------------------------------------------------------------------
def cross_validate_models(pipelines: dict, X_train, y_train) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc":   "roc_auc",
        "f1":        "f1",
        "accuracy":  "accuracy",
        "precision": "precision",
        "recall":    "recall",
    }

    results = []
    print(f"\n{'='*60}")
    print(f"  {CV_FOLDS}-Fold Cross-Validation Results")
    print(f"{'='*60}")

    for name, pipeline in pipelines.items():
        print(f"\n  Training: {name} ...")
        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=-1,
        )
        row = {"Model": name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = round(vals.mean(), 4)
            row[f"{metric}_std"]  = round(vals.std(),  4)

        results.append(row)
        print(f"  ROC-AUC : {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}")
        print(f"  F1      : {row['f1_mean']:.4f} ± {row['f1_std']:.4f}")
        print(f"  Recall  : {row['recall_mean']:.4f} ± {row['recall_std']:.4f}")
        print(f"  Accuracy: {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}")

    print(f"\n{'='*60}\n")
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 4. Select best model
# ---------------------------------------------------------------------------
def select_best_model(cv_results: pd.DataFrame, pipelines: dict) -> tuple:
    best_row  = cv_results.loc[cv_results["roc_auc_mean"].idxmax()]
    best_name = best_row["Model"]
    print(f"[select_best_model] Winner: '{best_name}' "
          f"(CV ROC-AUC = {best_row['roc_auc_mean']:.4f})")
    return best_name, pipelines[best_name]


# ---------------------------------------------------------------------------
# 5. Final fit
# ---------------------------------------------------------------------------
def fit_final_model(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    print("[fit_final_model] Fitting best model on full training data ...")
    pipeline.fit(X_train, y_train)
    print("[fit_final_model] Done.")
    return pipeline


# ---------------------------------------------------------------------------
# 6. Threshold-aware predict
#    Uses CLASSIFICATION_THRESHOLD instead of default 0.50
# ---------------------------------------------------------------------------
def predict_with_threshold(pipeline: Pipeline, X,
                            threshold: float = CLASSIFICATION_THRESHOLD):
    """
    Return class predictions using a custom probability threshold.
    Lower threshold (e.g. 0.40) → higher recall, lower precision.
    """
    probs = pipeline.predict_proba(X)[:, 1]
    return (probs >= threshold).astype(int), probs


# ---------------------------------------------------------------------------
# 7. Save / Load
# ---------------------------------------------------------------------------
def save_model(pipeline: Pipeline, path: str = MODEL_SAVE_PATH) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipeline, path)
    size_kb = os.path.getsize(path) / 1024
    print(f"[save_model] Saved → '{path}' ({size_kb:.1f} KB)")


def load_model(path: str = MODEL_SAVE_PATH) -> Pipeline:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved model at '{path}'. Run train.py first."
        )
    return joblib.load(path)


# ---------------------------------------------------------------------------
# 8. Orchestrator
# ---------------------------------------------------------------------------
def train_all(X_train, X_test, y_train, y_test) -> tuple:
    pipelines = build_pipelines()

    if USE_GRID_SEARCH:
        print("\n[train_all] Running GridSearchCV (this takes a few minutes) ...")
        pipelines = tune_pipelines(pipelines, X_train, y_train)
    else:
        print("\n[train_all] Skipping GridSearch (USE_GRID_SEARCH=False). "
              "Set it to True in model_training.py for better metrics.\n")

    cv_results = cross_validate_models(pipelines, X_train, y_train)
    best_name, best_pipeline = select_best_model(cv_results, pipelines)
    best_pipeline = fit_final_model(best_pipeline, X_train, y_train)
    save_model(best_pipeline)

    return best_pipeline, cv_results, best_name
