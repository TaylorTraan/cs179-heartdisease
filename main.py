"""Main entry point: load data, run experiments, generate plots and summary."""

import os

import pandas as pd

from src.data import load_heart_disease_data
from src.experiments import (
    experiment_feature_selection,
    experiment_network_structures,
    experiment_training_size,
)
from src.evaluation import train_and_evaluate
from src.models import (
    create_baseline_model,
    create_manual_dependency_model,
    create_reduced_feature_model,
    rebuild_best_model,
)
from src.plots import (
    plot_confusion_matrix,
    plot_feature_selection_results,
    plot_network_structure,
    plot_network_structure_results,
    plot_training_size_results,
)
from src.preprocessing import clean_data, discretize_features, train_test_split_data


def ensure_output_dirs():
    """Create output directories if they do not exist."""
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)
    os.makedirs("report_notes", exist_ok=True)


def select_best_model(struct_df, feat_df):
    """Select best model by F1 across network structure and feature selection experiments."""
    combined = pd.concat([struct_df, feat_df], ignore_index=True)
    best_idx = combined["f1"].idxmax()
    return combined.loc[best_idx]


def write_results_summary(
    rows_before,
    rows_after,
    train_size,
    test_size,
    best_row,
    best_metrics,
    train_size_df,
    struct_df,
    feat_df,
):
    """Write human-readable summary to report_notes/results_summary.md."""
    cm = best_metrics["confusion_matrix"]
    fp = int(cm[0, 1])
    fn = int(cm[1, 0])

    best_name = best_row.get("model_name") or best_row.get("feature_set_name")
    experiment = best_row["experiment"]

    # Determine which experiment category performed best.
    struct_best_f1 = struct_df["f1"].max()
    feat_best_f1 = feat_df["f1"].max()
    if struct_best_f1 >= feat_best_f1:
        structure_winner = struct_df.loc[struct_df["f1"].idxmax(), "model_name"]
        experiment_note = (
            f"Network structure experiment produced the best model ({structure_winner}, "
            f"F1={struct_best_f1:.3f})."
        )
    else:
        feature_winner = feat_df.loc[feat_df["f1"].idxmax(), "feature_set_name"]
        experiment_note = (
            f"Feature selection experiment produced the best model ({feature_winner}, "
            f"F1={feat_best_f1:.3f})."
        )

    # Check if more training data generally helped.
    train_f1 = train_size_df.sort_values("training_pct")["f1"].tolist()
    if train_f1[-1] >= train_f1[0]:
        training_note = "More training data generally improved or maintained F1 score."
    else:
        training_note = "F1 did not consistently increase with more training data."

    summary = f"""# Heart Disease Bayesian Network — Results Summary

## Dataset

- Rows before cleaning: {rows_before}
- Rows after cleaning: {rows_after}
- Train set size: {train_size}
- Test set size: {test_size}
- Train/test split: 80/20 stratified (random_state=42)

## Best Model

- Experiment: {experiment}
- Model name: {best_name}
- Features: {best_row['features']}
- Accuracy: {best_metrics['accuracy']:.4f}
- Precision: {best_metrics['precision']:.4f}
- Recall: {best_metrics['recall']:.4f}
- F1 score: {best_metrics['f1']:.4f}
- False positives: {fp}
- False negatives: {fn}
- Failed inferences: {best_metrics['failed_inferences']}

## Experiment Highlights

- {experiment_note}
- {training_note}

## Training Size Results (F1 by %)

"""
    for _, row in train_size_df.iterrows():
        summary += f"- {int(row['training_pct'])}%: F1={row['f1']:.3f}\n"

    summary += "\n## Network Structure Results (F1)\n\n"
    for _, row in struct_df.iterrows():
        summary += f"- {row['model_name']}: F1={row['f1']:.3f}\n"

    summary += "\n## Feature Selection Results (F1)\n\n"
    for _, row in feat_df.iterrows():
        summary += f"- {row['feature_set_name']}: F1={row['f1']:.3f}\n"

    with open("report_notes/results_summary.md", "w") as f:
        f.write(summary)


def main():
    ensure_output_dirs()

    print("Loading dataset...")
    df_raw = load_heart_disease_data()
    rows_before = len(df_raw)

    print("\nCleaning data...")
    df_clean = clean_data(df_raw)
    rows_after = len(df_clean)

    print("\nDiscretizing features...")
    df = discretize_features(df_clean)

    print("\n=== Experiment 1: Training Data Size ===")
    train_size_df = experiment_training_size(df)

    print("\n=== Experiment 2: Network Structures ===")
    struct_df = experiment_network_structures(df)

    print("\n=== Experiment 3: Feature Selection ===")
    feat_df = experiment_feature_selection(df)

    print("\nGenerating plots...")
    plot_network_structure(create_baseline_model(), "outputs/figures/baseline_network.png")
    plot_network_structure(create_manual_dependency_model(), "outputs/figures/manual_network.png")
    plot_network_structure(create_reduced_feature_model(), "outputs/figures/reduced_network.png")
    plot_training_size_results(train_size_df)
    plot_network_structure_results(struct_df)
    plot_feature_selection_results(feat_df)

    print("\nSelecting best model and generating confusion matrix...")
    best_row = select_best_model(struct_df, feat_df)
    best_model = rebuild_best_model(best_row)

    train_df, test_df = train_test_split_data(df, test_size=0.2, random_state=42)
    model_cols = list(best_model.nodes())
    best_metrics = train_and_evaluate(
        best_model,
        train_df[model_cols],
        test_df[model_cols],
    )

    plot_confusion_matrix(
        best_metrics["confusion_matrix"],
        "outputs/figures/best_model_confusion_matrix.png",
    )

    write_results_summary(
        rows_before=rows_before,
        rows_after=rows_after,
        train_size=len(train_df),
        test_size=len(test_df),
        best_row=best_row,
        best_metrics=best_metrics,
        train_size_df=train_size_df,
        struct_df=struct_df,
        feat_df=feat_df,
    )

    best_name = best_row.get("model_name") or best_row.get("feature_set_name")
    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)
    print(f"Best model: {best_name} ({best_row['experiment']})")
    print(f"  Accuracy:  {best_metrics['accuracy']:.4f}")
    print(f"  Precision: {best_metrics['precision']:.4f}")
    print(f"  Recall:    {best_metrics['recall']:.4f}")
    print(f"  F1:        {best_metrics['f1']:.4f}")
    print(f"  Failed inferences: {best_metrics['failed_inferences']}")
    print("\nAll outputs saved to outputs/ and report_notes/")
    print("=" * 50)


if __name__ == "__main__":
    main()
