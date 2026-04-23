# =============================================================================
# evaluation.py  (updated)
# Change: compute_metrics now uses CLASSIFICATION_THRESHOLD (0.40)
# instead of sklearn's default 0.50, improving recall on diabetic class.
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.pipeline import Pipeline
from src.config import CLASSIFICATION_THRESHOLD


# ---------------------------------------------------------------------------
# 1. Core metrics
# ---------------------------------------------------------------------------
def compute_metrics(pipeline: Pipeline, X_test, y_test,
                    threshold: float = CLASSIFICATION_THRESHOLD) -> dict:
    """
    Compute all metrics using a custom classification threshold.
    threshold=0.40 means: predict Diabetic if probability >= 0.40
    (vs sklearn default of 0.50), which improves recall.
    """
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy":         round(accuracy_score(y_test, y_pred),              4),
        "precision":        round(precision_score(y_test, y_pred,
                                                  zero_division=0),            4),
        "recall":           round(recall_score(y_test, y_pred,
                                               zero_division=0),               4),
        "f1":               round(f1_score(y_test, y_pred,
                                           zero_division=0),                   4),
        "roc_auc":          round(roc_auc_score(y_test, y_prob),               4),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred":           y_pred,
        "y_prob":           y_prob,
        "threshold":        threshold,
    }
    return metrics


# ---------------------------------------------------------------------------
# 2. Pretty-print report
# ---------------------------------------------------------------------------
def print_evaluation_report(model_name: str, metrics: dict, y_test) -> None:
    cm = metrics["confusion_matrix"]
    tn, fp, fn, tp = cm.ravel()

    print(f"\n{'='*57}")
    print(f"  Evaluation Report — {model_name}")
    print(f"  (Classification threshold = {metrics['threshold']})")
    print(f"{'='*57}")
    print(f"  Accuracy   : {metrics['accuracy']:.4f}")
    print(f"  Precision  : {metrics['precision']:.4f}")
    print(f"  Recall     : {metrics['recall']:.4f}  ← most important metric")
    print(f"  F1 Score   : {metrics['f1']:.4f}")
    print(f"  ROC-AUC    : {metrics['roc_auc']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {'':15} Predicted No  Predicted Yes")
    print(f"  {'Actual No':15} {tn:^13} {fp:^13}")
    print(f"  {'Actual Yes':15} {fn:^13} {tp:^13}")
    print(f"\n  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  False Negatives (FN) = {fn} ← missed diabetics (minimise!)")
    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, metrics["y_pred"],
                                target_names=["No Diabetes", "Diabetes"]))
    print(f"{'='*57}\n")


# ---------------------------------------------------------------------------
# 3. Compare all models
# ---------------------------------------------------------------------------
def evaluate_all_models(pipelines: dict, X_test, y_test,
                        cv_results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, pipeline in pipelines.items():
        m = compute_metrics(pipeline, X_test, y_test)
        print_evaluation_report(name, m, y_test)
        rows.append({
            "Model":     name,
            "Threshold": m["threshold"],
            "Accuracy":  m["accuracy"],
            "Precision": m["precision"],
            "Recall":    m["recall"],
            "F1":        m["f1"],
            "ROC-AUC":   m["roc_auc"],
        })

    test_df  = pd.DataFrame(rows).set_index("Model")
    cv_sub   = cv_results.set_index("Model")[
        ["roc_auc_mean", "f1_mean", "recall_mean"]
    ].rename(columns={
        "roc_auc_mean": "CV AUC",
        "f1_mean":      "CV F1",
        "recall_mean":  "CV Recall",
    })
    combined = test_df.join(cv_sub)

    print("\n  ── Full Comparison Table ──")
    print(combined.to_string())
    print()
    return combined
