"""Prediction and evaluation utilities for Bayesian Network models."""

import time

from pgmpy.inference import VariableElimination
from src.models import fit_model
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def predict_with_model(model, test_df, target_col="heart_disease", fallback_class=0):
    """
    Predict binary heart disease labels for each row of test_df.

    If inference fails (unseen states, invalid evidence, pgmpy errors),
    use fallback_class and increment failed inference counter.
    """
    infer = VariableElimination(model)
    model_nodes = set(model.nodes())
    predictions = []
    failed_count = 0

    for _, row in test_df.iterrows():
        # Build evidence from observed features only (exclude target).
        evidence = {}
        for col in model_nodes:
            if col != target_col and col in row.index:
                evidence[col] = str(row[col])

        try:
            # pgmpy 1.1+ returns a DiscreteFactor directly for single-variable queries.
            dist = infer.query(variables=[target_col], evidence=evidence)
            prob_disease = float(dist.get_value(**{target_col: "1"}))
            pred = 1 if prob_disease >= 0.5 else 0
            predictions.append(pred)
        except Exception:
            # Documented fallback: predict fallback_class when inference fails.
            predictions.append(fallback_class)
            failed_count += 1

    return predictions, failed_count


def evaluate_predictions(y_true, y_pred):
    """
    Return accuracy, precision, recall, F1, and confusion matrix.
    """
    y_true_int = [int(v) for v in y_true]
    y_pred_int = [int(v) for v in y_pred]

    return {
        "accuracy": accuracy_score(y_true_int, y_pred_int),
        "precision": precision_score(y_true_int, y_pred_int, zero_division=0),
        "recall": recall_score(y_true_int, y_pred_int, zero_division=0),
        "f1": f1_score(y_true_int, y_pred_int, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true_int, y_pred_int),
    }


def train_and_evaluate(model, train_df, test_df, target_col="heart_disease"):
    """
    Fit a model, predict on test set, and return metrics with timing info.
    """
    model_cols = list(model.nodes())
    train_subset = train_df[model_cols].copy()
    test_subset = test_df[model_cols].copy()

    train_start = time.perf_counter()
    fit_model(model, train_subset)
    train_time = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    predictions, failed_count = predict_with_model(model, test_subset, target_col=target_col)
    predict_time = time.perf_counter() - predict_start

    y_true = test_subset[target_col].astype(int)
    metrics = evaluate_predictions(y_true, predictions)

    return {
        **metrics,
        "train_time_s": train_time,
        "predict_time_s": predict_time,
        "failed_inferences": failed_count,
        "predictions": predictions,
        "y_true": list(y_true),
    }
