"""Data cleaning, discretization, and train/test splitting."""

import pandas as pd
from sklearn.model_selection import train_test_split

# Standard 13 input features from the UCI Heart Disease dataset.
ALL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]


def clean_data(df):
    """
    Handle missing values and prepare the dataset.
    """
    cleaned = df.copy()

    # Ensure target is binary (0 = no disease, 1 = disease present).
    cleaned["heart_disease"] = (cleaned["heart_disease"] > 0).astype(int)

    missing_before = cleaned.isna().sum().sum()
    if missing_before > 0:
        print(f"Dropping rows with missing values ({missing_before} missing cells total).")
        cleaned = cleaned.dropna().reset_index(drop=True)
    else:
        print("No missing values found.")

    return cleaned


def _bin_age(value):
    if value < 45:
        return "young"
    if value <= 55:
        return "middle"
    return "old"


def _bin_trestbps(value):
    if value < 120:
        return "low"
    if value <= 140:
        return "normal"
    return "high"


def _bin_chol(value):
    if value < 200:
        return "low"
    if value <= 240:
        return "normal"
    return "high"


def _bin_thalach(value):
    if value < 120:
        return "low"
    if value <= 160:
        return "normal"
    return "high"


def _bin_oldpeak(value):
    if value <= 0:
        return "low"
    if value <= 2:
        return "medium"
    return "high"


def discretize_features(df):
    """
    Discretize continuous variables so they can be used in a Bayesian Network.
    """
    discretized = df.copy()

    # Bin continuous features with readable labels.
    discretized["age"] = discretized["age"].apply(_bin_age)
    discretized["trestbps"] = discretized["trestbps"].apply(_bin_trestbps)
    discretized["chol"] = discretized["chol"].apply(_bin_chol)
    discretized["thalach"] = discretized["thalach"].apply(_bin_thalach)
    discretized["oldpeak"] = discretized["oldpeak"].apply(_bin_oldpeak)

    # Keep categorical variables as string categories (int-like values avoid "1.0" states).
    for col in CATEGORICAL_FEATURES:
        discretized[col] = discretized[col].astype(int).astype(str)

    # Target must also be string for consistent pgmpy state names.
    discretized["heart_disease"] = discretized["heart_disease"].astype(str)

    return discretized


def train_test_split_data(df, test_size=0.2, random_state=42):
    """
    Split data into train and test sets.
    Use stratification on the target variable.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["heart_disease"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
