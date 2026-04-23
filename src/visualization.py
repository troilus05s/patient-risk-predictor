# =============================================================================
# visualization.py  (updated)
# Key fix: SHAP now auto-detects model type and uses the correct explainer:
#   - LogisticRegression  → shap.LinearExplainer
#   - RandomForest/XGB    → shap.TreeExplainer
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import shap

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "report")
os.makedirs(SAVE_DIR, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(SAVE_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[visualization] Saved → '{path}'")
    return path


# ---------------------------------------------------------------------------
# Internal: pick correct SHAP explainer based on model type
# ---------------------------------------------------------------------------
def _get_explainer(estimator, X_background):
    """
    Returns the right SHAP explainer for the given sklearn estimator.

    LogisticRegression  → LinearExplainer  (exact, fast)
    Tree-based models   → TreeExplainer    (exact, fast)
    Anything else       → KernelExplainer  (model-agnostic, slow fallback)
    """
    if isinstance(estimator, LogisticRegression):
        explainer = shap.LinearExplainer(
            estimator,
            X_background,
            feature_perturbation="interventional",
        )
        explainer_type = "LinearExplainer"

    elif hasattr(estimator, "feature_importances_"):
        # RandomForest, XGBoost, GradientBoosting, etc.
        explainer = shap.TreeExplainer(estimator)
        explainer_type = "TreeExplainer"

    else:
        # Generic fallback — works for any model, but slower
        explainer = shap.KernelExplainer(
            estimator.predict_proba,
            shap.sample(X_background, 100),
        )
        explainer_type = "KernelExplainer"

    print(f"[SHAP] Using {explainer_type} for {type(estimator).__name__}")
    return explainer


# ---------------------------------------------------------------------------
# 1. Correlation heatmap
# ---------------------------------------------------------------------------
def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 8))
    corr = df.select_dtypes(include=np.number).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, linewidths=0.5,
        ax=ax, square=True, cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=12)
    fig.tight_layout()
    _save(fig, "01_correlation_heatmap.png")
    return fig


# ---------------------------------------------------------------------------
# 2. Feature importance (tree models only)
# ---------------------------------------------------------------------------
def plot_feature_importance(pipeline: Pipeline, feature_names: list,
                            model_name: str = "Random Forest") -> plt.Figure:
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        print(f"[visualization] Skipping feature importance — "
              f"{model_name} has no feature_importances_ attribute.")
        return None

    fi_df = (
        pd.DataFrame({"Feature": feature_names,
                      "Importance": estimator.feature_importances_})
        .sort_values("Importance", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(fi_df["Feature"], fi_df["Importance"],
                   color=sns.color_palette("Blues_d", len(fi_df)))
    ax.set_xlabel("Mean Impurity Decrease (Importance)")
    ax.set_title(f"Feature Importance — {model_name}", fontsize=14, pad=12)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    fig.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    _save(fig, f"02_feature_importance_{slug}.png")
    return fig


# ---------------------------------------------------------------------------
# 3. ROC curve comparison
# ---------------------------------------------------------------------------
def plot_roc_curves(pipelines: dict, X_test, y_test) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    for (name, pipeline), color in zip(pipelines.items(), colors):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier (AUC = 0.500)")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve Comparison — All Models", fontsize=14, pad=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    fig.tight_layout()
    _save(fig, "03_roc_curves.png")
    return fig


# ---------------------------------------------------------------------------
# 4. SHAP summary plot (global) — works for ANY model type
# ---------------------------------------------------------------------------
def plot_shap_summary(pipeline: Pipeline, X_train,
                      feature_names: list) -> plt.Figure:
    """
    SHAP beeswarm plot showing global feature impact direction + magnitude.
    Auto-selects LinearExplainer for Logistic Regression,
    TreeExplainer for Random Forest / XGBoost.
    """
    scaler    = pipeline.named_steps["scaler"]
    estimator = pipeline.named_steps["model"]

    X_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=feature_names,
    )

    explainer   = _get_explainer(estimator, X_scaled)
    shap_values = explainer.shap_values(X_scaled)

    # Binary classifiers: shap_values may be a list [class0, class1]
    # For LinearExplainer on LR, it returns a single 2D array directly
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    fig, _ = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv, X_scaled, plot_type="dot",
                      show=False, max_display=12)
    plt.title("SHAP Summary — Global Feature Impact", fontsize=14, pad=12)
    fig = plt.gcf()
    fig.tight_layout()
    _save(fig, "04_shap_summary.png")
    return fig


# ---------------------------------------------------------------------------
# 5. SHAP waterfall — single patient explanation
# ---------------------------------------------------------------------------
def plot_shap_waterfall(pipeline: Pipeline, patient_df: pd.DataFrame,
                        feature_names: list) -> plt.Figure:
    """
    Explains WHY the model gave a specific patient their risk score.
    Works for Logistic Regression, Random Forest, and XGBoost.
    """
    scaler    = pipeline.named_steps["scaler"]
    estimator = pipeline.named_steps["model"]

    X_scaled = pd.DataFrame(
        scaler.transform(patient_df),
        columns=feature_names,
    )

    explainer   = _get_explainer(estimator, X_scaled)
    shap_values = explainer(X_scaled)

    # Handle different output shapes from different explainers
    if isinstance(shap_values.values, np.ndarray) and shap_values.values.ndim == 3:
        # Tree explainer binary: shape (n, features, 2) — take class 1
        import shap as _shap
        sv = _shap.Explanation(
            values=shap_values.values[0, :, 1],
            base_values=shap_values.base_values[0, 1],
            data=shap_values.data[0],
            feature_names=feature_names,
        )
    else:
        sv = shap_values[0]

    fig, _ = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(sv, show=False)
    plt.title("SHAP Waterfall — Individual Patient Explanation",
              fontsize=13, pad=10)
    fig = plt.gcf()
    fig.tight_layout()
    _save(fig, "05_shap_waterfall_patient.png")
    return fig


# ---------------------------------------------------------------------------
# 6. Confusion matrix heatmap
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> plt.Figure:
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    labels  = np.array([
        [f"{v}\n({p:.1%})" for v, p in zip(row_c, row_p)]
        for row_c, row_p in zip(cm, cm_norm)
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm, annot=labels, fmt="", cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        linewidths=0.5, ax=ax, vmin=0, vmax=1,
        cbar_kws={"label": "Row-normalised proportion"},
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=10)
    fig.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    _save(fig, f"06_confusion_matrix_{slug}.png")
    return fig


# ---------------------------------------------------------------------------
# 7. Generate all plots
# ---------------------------------------------------------------------------
def generate_all_plots(df_clean, fitted_pipelines: dict, best_pipeline: Pipeline,
                       best_name: str, X_train, X_test, y_test,
                       feature_names: list, metrics: dict) -> None:
    print("\n[visualization] Generating all plots ...\n")

    plot_correlation_heatmap(df_clean)

    for name in ["Random Forest", "XGBoost"]:
        if name in fitted_pipelines:
            plot_feature_importance(fitted_pipelines[name],
                                    feature_names, model_name=name)

    plot_roc_curves(fitted_pipelines, X_test, y_test)

    # SHAP summary — now works for all model types including Logistic Regression
    try:
        plot_shap_summary(best_pipeline, X_train, feature_names)
    except Exception as e:
        print(f"[visualization] SHAP summary skipped: {e}")

    plot_confusion_matrix(metrics["confusion_matrix"], best_name)

    print("\n[visualization] All plots saved to report/ folder.\n")
