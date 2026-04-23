# =============================================================================
# data_preprocessing.py
# Handles all data loading, cleaning, feature engineering, and splitting.
# Returns clean DataFrames ready for pipeline ingestion.
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    ZERO_AS_NULL_COLUMNS,
    TEST_SIZE,
    RANDOM_STATE,
)


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw CSV into a DataFrame.
    Raises FileNotFoundError with a helpful message if the file is missing.
    """
    try:
        df = pd.read_csv(path)
        print(f"[load_data] Loaded {len(df):,} rows × {df.shape[1]} columns from '{path}'")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download 'diabetes.csv' from Kaggle (PIMA Indians Diabetes Dataset) "
            "and place it in the data/ folder."
        )


# ---------------------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace physiologically impossible zero-values with NaN,
    then impute with the column median (robust to outliers).

    The PIMA dataset encodes missing values as 0 in several columns
    (e.g. a glucose of 0 is impossible). We surface these as NaN
    before any model sees the data.
    """
    df = df.copy()

    # Replace zeros with NaN in the listed columns
    for col in ZERO_AS_NULL_COLUMNS:
        n_zeros = (df[col] == 0).sum()
        if n_zeros:
            print(f"[clean_data] '{col}': replacing {n_zeros} zero-values with NaN")
        df[col] = df[col].replace(0, np.nan)

    # Impute each NaN column with its own median
    for col in ZERO_AS_NULL_COLUMNS:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    print(f"[clean_data] Remaining nulls after imputation: {df.isnull().sum().sum()}")
    return df


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive new features that capture composite health signals.
    These are added on top of the original features — nothing is removed.

    New features:
      - lifestyle_score      : weighted combination of BMI, BP, and activity proxy
      - glucose_bmi_ratio    : interaction between glucose and BMI
      - age_glucose_product  : captures age-onset interaction
      - insulin_resistance   : glucose × insulin (proxy for IR)
    """
    df = df.copy()

    # Interaction: glucose and BMI often interact in diabetes risk
    df["glucose_bmi_ratio"] = df["Glucose"] / (df["BMI"] + 1e-6)

    # Age × glucose captures late-onset risk patterns
    df["age_glucose_product"] = df["Age"] * df["Glucose"]

    # Crude insulin-resistance proxy
    df["insulin_resistance"] = df["Glucose"] * df["Insulin"]

    # Composite lifestyle score (higher = worse)
    # BMI weight 0.5, BloodPressure weight 0.3, Pregnancies proxy 0.2
    df["lifestyle_score"] = (
        0.5 * df["BMI"]
        + 0.3 * df["BloodPressure"]
        + 0.2 * df["Pregnancies"]
    )

    print(f"[engineer_features] Added 4 derived features. "
          f"Total columns: {df.shape[1]}")
    return df


# ---------------------------------------------------------------------------
# 4. Split
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """
    Separate features from target and apply a stratified train/test split.

    Returns:
        X_train, X_test, y_train, y_test — as DataFrames / Series
    """
    # Collect all feature columns (original + engineered)
    engineered_cols = [
        "glucose_bmi_ratio",
        "age_glucose_product",
        "insulin_resistance",
        "lifestyle_score",
    ]
    all_features = FEATURE_COLUMNS + engineered_cols

    X = df[all_features]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,          # preserve class ratio in both splits
    )

    print(f"[split_data] Train: {len(X_train):,} rows | "
          f"Test: {len(X_test):,} rows | "
          f"Positive rate train: {y_train.mean():.2%} | "
          f"Positive rate test:  {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 5. Full pipeline (convenience wrapper)
# ---------------------------------------------------------------------------
def prepare_data(path: str = RAW_DATA_PATH):
    """
    End-to-end data preparation: load → clean → engineer → split.
    Call this from model_training.py.

    Returns:
        X_train, X_test, y_train, y_test, df_clean (for EDA / visualizations)
    """
    df_raw     = load_data(path)
    df_clean   = clean_data(df_raw)
    df_final   = engineer_features(df_clean)
    X_train, X_test, y_train, y_test = split_data(df_final)

    return X_train, X_test, y_train, y_test, df_final
