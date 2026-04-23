# =============================================================================
# train.py
# One-command training script. Run from the project root:
#   python train.py
#
# What it does:
#   1. Load & preprocess the dataset
#   2. Cross-validate 3 models (Logistic Regression, RF, XGBoost)
#   3. Select best by ROC-AUC, refit on full training data
#   4. Save the pipeline to models/best_model.joblib
#   5. Evaluate on held-out test set and print metrics
#   6. Generate and save all visualisation plots to report/
# =============================================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import prepare_data
from src.model_training import build_pipelines, train_all
from src.evaluation import compute_metrics, print_evaluation_report, evaluate_all_models
from src.visualization import generate_all_plots


def main():
    print("\n" + "="*60)
    print("  Patient Disease Risk Predictor — Training Pipeline")
    print("="*60 + "\n")

    # 1. Data
    X_train, X_test, y_train, y_test, df_clean = prepare_data()
    feature_names = list(X_train.columns)

    # 2. Train all + save best
    best_pipeline, cv_results, best_name = train_all(
        X_train, X_test, y_train, y_test
    )

    # 3. Evaluate best model on test set
    metrics = compute_metrics(best_pipeline, X_test, y_test)
    print_evaluation_report(best_name, metrics, y_test)

    # 4. Also fit other models (for ROC curve + comparison plots)
    print("\n[train.py] Fitting all models on training data for comparison plots ...")
    all_pipelines = build_pipelines()
    for name, pipeline in all_pipelines.items():
        pipeline.fit(X_train, y_train)
    all_pipelines[best_name] = best_pipeline   # ensure best model is the saved one

    # 5. Full comparison table
    evaluate_all_models(all_pipelines, X_test, y_test, cv_results)

    # 6. Visualisations
    generate_all_plots(
        df_clean=df_clean,
        fitted_pipelines=all_pipelines,
        best_pipeline=best_pipeline,
        best_name=best_name,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        metrics=metrics,
    )

    print("\n" + "="*60)
    print("  ✅ Training complete!")
    print(f"  Best model  : {best_name}")
    print(f"  ROC-AUC     : {metrics['roc_auc']:.4f}")
    print(f"  F1 Score    : {metrics['f1']:.4f}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"  Model saved : models/best_model.joblib")
    print(f"  Plots saved : report/")
    print("="*60 + "\n")
    print("  Next step → run:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
