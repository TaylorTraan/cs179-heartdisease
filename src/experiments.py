"""Experiment runners for training size, network structure, and feature selection."""

import pandas as pd

from src.evaluation import train_and_evaluate
from src.models import (
    ALL_FEATURES,
    REDUCED_FEATURES,
    create_baseline_model,
    create_feature_subset_model,
    create_manual_dependency_model,
    create_reduced_feature_model,
)
from src.preprocessing import train_test_split_data

OUTPUT_DIR = "outputs/tables"

# Feature sets for Experiment 3.
FEATURE_SETS = {
    "all_features": ALL_FEATURES,
    "key_medical": ["age", "cp", "trestbps", "chol", "thalach", "exang", "oldpeak"],
    "reduced_risk_factor": ["age", "sex", "trestbps", "chol"],
}


def _stratified_subsample(train_df, fraction, random_state=42):
    """Sample a fraction of the training set while preserving class balance."""
    if fraction >= 1.0:
        return train_df.reset_index(drop=True)

    # Sample within each class separately to preserve the target column
    # (groupby().apply() can drop the grouping column in pandas 3.x).
    parts = []
    for _, group in train_df.groupby("heart_disease"):
        parts.append(group.sample(frac=fraction, random_state=random_state))
    return pd.concat(parts, ignore_index=True)


def experiment_training_size(df):
    """
    Train the baseline Bayesian Network using 20%, 40%, 60%, 80%, and 100%
    of the training data. Evaluate on the same test set.
    """
    train_df, test_df = train_test_split_data(df, test_size=0.2, random_state=42)
    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    results = []

    for frac in fractions:
        train_subset = _stratified_subsample(train_df, frac, random_state=42)
        model = create_baseline_model()

        outcome = train_and_evaluate(model, train_subset, test_df)

        results.append({
            "training_pct": int(frac * 100),
            "accuracy": outcome["accuracy"],
            "precision": outcome["precision"],
            "recall": outcome["recall"],
            "f1": outcome["f1"],
            "train_time_s": outcome["train_time_s"],
            "predict_time_s": outcome["predict_time_s"],
            "failed_inferences": outcome["failed_inferences"],
        })

        print(
            f"  Training size {int(frac * 100)}%: "
            f"acc={outcome['accuracy']:.3f}, f1={outcome['f1']:.3f}, "
            f"failed={outcome['failed_inferences']}"
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUTPUT_DIR}/training_size_results.csv", index=False)
    return results_df


def experiment_network_structures(df):
    """
    Compare baseline, manual dependency, and reduced feature Bayesian Networks.
    """
    train_df, test_df = train_test_split_data(df, test_size=0.2, random_state=42)

    configs = [
        ("baseline", create_baseline_model, ALL_FEATURES),
        ("manual_dependency", create_manual_dependency_model, ALL_FEATURES),
        ("reduced", create_reduced_feature_model, REDUCED_FEATURES),
    ]

    results = []
    for model_name, factory, features in configs:
        model = factory()
        cols = list(model.nodes())
        train_subset = train_df[cols]
        test_subset = test_df[cols]

        outcome = train_and_evaluate(model, train_subset, test_subset)

        results.append({
            "experiment": "network_structure",
            "model_name": model_name,
            "features": ",".join(features),
            "accuracy": outcome["accuracy"],
            "precision": outcome["precision"],
            "recall": outcome["recall"],
            "f1": outcome["f1"],
            "train_time_s": outcome["train_time_s"],
            "predict_time_s": outcome["predict_time_s"],
            "failed_inferences": outcome["failed_inferences"],
        })

        print(
            f"  {model_name}: acc={outcome['accuracy']:.3f}, f1={outcome['f1']:.3f}, "
            f"failed={outcome['failed_inferences']}"
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUTPUT_DIR}/network_structure_results.csv", index=False)
    return results_df


def experiment_feature_selection(df):
    """
    Compare all features against smaller feature subsets.
    """
    train_df, test_df = train_test_split_data(df, test_size=0.2, random_state=42)
    results = []

    for feature_set_name, features in FEATURE_SETS.items():
        model = create_feature_subset_model(features)
        cols = list(model.nodes())
        train_subset = train_df[cols]
        test_subset = test_df[cols]

        outcome = train_and_evaluate(model, train_subset, test_subset)

        results.append({
            "experiment": "feature_selection",
            "feature_set_name": feature_set_name,
            "features": ",".join(features),
            "accuracy": outcome["accuracy"],
            "precision": outcome["precision"],
            "recall": outcome["recall"],
            "f1": outcome["f1"],
            "train_time_s": outcome["train_time_s"],
            "predict_time_s": outcome["predict_time_s"],
            "failed_inferences": outcome["failed_inferences"],
        })

        print(
            f"  {feature_set_name}: acc={outcome['accuracy']:.3f}, f1={outcome['f1']:.3f}, "
            f"failed={outcome['failed_inferences']}"
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUTPUT_DIR}/feature_selection_results.csv", index=False)
    return results_df
