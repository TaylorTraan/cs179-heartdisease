"""Plotting functions for experiment results and network structures."""

import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns

FIGURES_DIR = "outputs/figures"


def plot_network_structure(model, filename):
    """
    Use networkx and matplotlib to save a directed graph of the Bayesian Network.
    """
    G = nx.DiGraph()
    G.add_edges_from(model.edges())

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color="lightblue",
        node_size=2000,
        font_size=9,
        font_weight="bold",
        arrows=True,
        arrowsize=20,
        edge_color="gray",
    )
    plt.title("Bayesian Network Structure")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_size_results(results_df):
    """
    Line graph with training percentage on x-axis and metric score on y-axis.
    Include accuracy, precision, recall, and F1.
    """
    plt.figure(figsize=(8, 5))
    metrics = ["accuracy", "precision", "recall", "f1"]

    for metric in metrics:
        plt.plot(
            results_df["training_pct"],
            results_df[metric],
            marker="o",
            label=metric.capitalize(),
        )

    plt.xlabel("Training Data (%)")
    plt.ylabel("Score")
    plt.title("Training Data Size vs Performance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/training_size_performance.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_network_structure_results(results_df):
    """
    Bar chart comparing accuracy, precision, recall, and F1 by model structure.
    """
    metrics = ["accuracy", "precision", "recall", "f1"]
    model_names = results_df["model_name"].tolist()
    x = range(len(model_names))
    width = 0.2

    plt.figure(figsize=(10, 6))
    for i, metric in enumerate(metrics):
        offset = (i - 1.5) * width
        plt.bar(
            [xi + offset for xi in x],
            results_df[metric],
            width=width,
            label=metric.capitalize(),
        )

    plt.xlabel("Model Structure")
    plt.ylabel("Score")
    plt.title("Network Structure Comparison")
    plt.xticks(x, model_names)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/network_structure_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_selection_results(results_df):
    """
    Bar chart comparing accuracy, precision, recall, and F1 by feature set.
    """
    metrics = ["accuracy", "precision", "recall", "f1"]
    feature_sets = results_df["feature_set_name"].tolist()
    x = range(len(feature_sets))
    width = 0.2

    plt.figure(figsize=(10, 6))
    for i, metric in enumerate(metrics):
        offset = (i - 1.5) * width
        plt.bar(
            [xi + offset for xi in x],
            results_df[metric],
            width=width,
            label=metric.capitalize(),
        )

    plt.xlabel("Feature Set")
    plt.ylabel("Score")
    plt.title("Feature Selection Comparison")
    plt.xticks(x, feature_sets, rotation=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/feature_selection_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm, filename):
    """
    Save a confusion matrix heatmap for the best-performing model.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease (0)", "Disease (1)"],
        yticklabels=["No Disease (0)", "Disease (1)"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix — Best Model")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
