"""Data loading for the UCI Heart Disease dataset."""

from ucimlrepo import fetch_ucirepo


def load_heart_disease_data():
    """
    Fetch the UCI Heart Disease dataset using ucimlrepo.
    Return a single pandas DataFrame containing features and binary target.
    """
    heart_disease = fetch_ucirepo(id=45)
    X = heart_disease.data.features
    y = heart_disease.data.targets

    # Combine features and target into one DataFrame.
    df = X.copy()
    df["num"] = y.values.ravel()

    # Rename target and convert to binary classification label.
    df = df.rename(columns={"num": "heart_disease"})
    df["heart_disease"] = (df["heart_disease"] > 0).astype(int)

    # Print basic dataset information for the report.
    print("=== Dataset Information ===")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nClass distribution (heart_disease):")
    print(df["heart_disease"].value_counts().sort_index())

    return df
