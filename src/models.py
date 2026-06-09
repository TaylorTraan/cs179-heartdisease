"""Bayesian Network model definitions and fitting."""

try:
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:
    from pgmpy.models import BayesianNetwork as BN

from pgmpy.parameter_estimator import DiscreteBayesianEstimator, DiscreteMLE

# All 13 standard input features.
ALL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

# Features used in the reduced network structure (Model C).
REDUCED_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "thalach", "exang", "oldpeak", "ca", "thal",
]


def create_baseline_model():
    """
    Model A: all features directly point to heart_disease.

    Note: 13 parents create a large CPD for heart_disease with only ~300 rows,
    which can produce sparse estimates. BayesianEstimator smoothing helps.
    """
    edges = [(feature, "heart_disease") for feature in ALL_FEATURES]
    return BN(edges)


def create_manual_dependency_model():
    """
    Model B: manually designed structure with dependencies between medical variables.
    """
    edges = [
        ("age", "trestbps"),
        ("age", "chol"),
        ("age", "thalach"),
        ("sex", "chol"),
        ("sex", "heart_disease"),
        ("cp", "heart_disease"),
        ("trestbps", "heart_disease"),
        ("chol", "heart_disease"),
        ("fbs", "heart_disease"),
        ("restecg", "heart_disease"),
        ("thalach", "heart_disease"),
        ("exang", "heart_disease"),
        ("oldpeak", "slope"),
        ("slope", "heart_disease"),
        ("ca", "heart_disease"),
        ("thal", "heart_disease"),
    ]
    return BN(edges)


def create_reduced_feature_model():
    """
    Model C: reduced model using only selected important features.
    """
    edges = [(feature, "heart_disease") for feature in REDUCED_FEATURES]
    return BN(edges)


def create_feature_subset_model(features):
    """
    Create a simple Bayesian Network where each selected feature points to heart_disease.
    """
    edges = [(feature, "heart_disease") for feature in features]
    return BN(edges)


def fit_model(model, train_df):
    """
    Fit Bayesian Network CPDs from training data.
    Use BayesianEstimator if possible, otherwise fallback to MaximumLikelihoodEstimator.
    """
    # Only use columns that exist in the model graph.
    model_cols = list(model.nodes())
    train_subset = train_df[model_cols].copy()

    # Prefer Bayesian smoothing for sparse CPDs (especially baseline model).
    try:
        estimator = DiscreteBayesianEstimator(
            prior_type="BDeu",
            equivalent_sample_size=5,
        )
        model.fit(train_subset, estimator=estimator)
    except Exception:
        model.fit(train_subset, estimator=DiscreteMLE())

    return model


def rebuild_best_model(best_row):
    """
    Rebuild the best-performing model from experiment metadata stored in results CSVs.
    """
    experiment = best_row["experiment"]
    model_name = best_row.get("model_name", "")

    if experiment == "network_structure":
        if model_name == "baseline":
            return create_baseline_model()
        if model_name == "manual_dependency":
            return create_manual_dependency_model()
        if model_name == "reduced":
            return create_reduced_feature_model()
        raise ValueError(f"Unknown network structure model: {model_name}")

    if experiment == "feature_selection":
        feature_list = best_row["features"].split(",")
        return create_feature_subset_model(feature_list)

    raise ValueError(f"Unknown experiment type: {experiment}")
