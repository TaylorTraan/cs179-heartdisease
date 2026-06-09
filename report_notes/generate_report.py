"""Generate the CS179 report as a Google Docs-compatible .docx file."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "outputs" / "figures"
OUTPUT = Path(__file__).resolve().parent / "CS179_Heart_Disease_Report.docx"


def add_heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def add_para(doc, text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(11)
    return p


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)
    doc.add_paragraph()


def add_figure(doc, image_path, caption):
    if image_path.exists():
        doc.add_picture(str(image_path), width=Inches(5.5))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            run.italic = True
            run.font.size = Pt(10)
    else:
        add_para(doc, f"[Missing figure: {image_path.name}]")
    doc.add_paragraph()


def build_report():
    doc = Document()

    # Title
    title = doc.add_heading("Heart Disease Prediction Using a Bayesian Network", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph("CS179 Machine Learning Project")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # --- Introduction ---
    add_heading(doc, "1. Introduction", level=1)
    add_para(
        doc,
        "This project applies a discrete Bayesian Network classifier to the UCI Heart Disease "
        "dataset to predict whether a patient has heart disease. Each patient is represented by "
        "13 clinical features (age, sex, chest pain type, blood pressure, cholesterol, and others), "
        "and the goal is to classify them as having heart disease (1) or not (0)."
    )
    add_para(
        doc,
        "Bayesian Networks model variables and conditional dependencies as a directed acyclic graph. "
        "After the graph structure is defined, conditional probability distributions (CPDs) are learned "
        "from data. At prediction time, Variable Elimination infers P(heart_disease | observed features) "
        "for each test patient. I chose this technique because it combines probabilistic reasoning with "
        "interpretable structure, and it allows direct comparison of different graph designs and feature sets."
    )
    add_para(
        doc,
        "I ran three experiments: (1) varying training set size, (2) comparing three network structures, "
        "and (3) comparing three feature subsets. The main question is whether graph design and feature "
        "selection improve classification performance on this small medical dataset."
    )

    # --- Resources ---
    add_heading(doc, "2. Resources and Implementation", level=1)

    add_heading(doc, "2.1 Dataset", level=2)
    add_para(
        doc,
        "Dataset: UCI Heart Disease Dataset (Cleveland/processed version), ID 45. "
        "Source: https://archive.ics.uci.edu/dataset/45/heart+disease"
    )
    add_para(
        doc,
        "Loaded using the ucimlrepo Python package. The dataset contains 303 instances with 13 input "
        "features and a target variable num (original severity 0–4). I converted num to a binary "
        "heart_disease label: 0 = no disease, 1 = disease present (num > 0). After dropping rows "
        "with missing values in ca or thal, 297 patients remained."
    )

    add_heading(doc, "2.2 Software and Libraries", level=2)
    add_para(doc, "Python 3 with the following libraries:")
    libs = [
        "ucimlrepo — fetch UCI dataset",
        "pandas, numpy — data handling",
        "scikit-learn — train/test split and metrics",
        "pgmpy — Bayesian Network structure, parameter learning, and inference",
        "matplotlib, seaborn, networkx — plots and network diagrams",
    ]
    for lib in libs:
        doc.add_paragraph(lib, style="List Bullet")

    add_heading(doc, "2.3 Code Authorship", level=2)
    add_para(
        doc,
        "All project code was written for this assignment. No external ML pipeline or notebook was "
        "copied directly. The implementation follows standard pgmpy and scikit-learn APIs as documented "
        "in their official references. The three network structures (baseline star graph, manual "
        "medical-dependency graph, and reduced-feature graph) were specified as part of the project "
        "design. The project is organized into modules: data loading, preprocessing, model definitions, "
        "evaluation, experiments, and plotting, orchestrated by main.py."
    )

    add_heading(doc, "2.4 Preprocessing", level=2)
    add_para(
        doc,
        "Continuous features (age, trestbps, chol, thalach, oldpeak) were discretized into low/normal/high "
        "(or young/middle/old for age) bins so all variables are categorical, as required by pgmpy discrete "
        "Bayesian Networks. Data were split 80/20 (train/test) with stratification on heart_disease "
        "(random_state=42). Train: 237 patients. Test: 60 patients."
    )

    # --- Evaluation ---
    add_heading(doc, "3. Evaluation Methodology", level=1)
    add_para(
        doc,
        "Each model was trained on the training set and evaluated on the same held-out test set of "
        "60 patients. I report the following metrics:"
    )
    metrics = [
        "Accuracy — fraction of correct predictions",
        "Precision — of predicted disease cases, fraction that were truly disease (zero_division=0)",
        "Recall — of actual disease cases, fraction correctly identified (zero_division=0)",
        "F1 score — harmonic mean of precision and recall; used to select the best model",
        "Confusion matrix — counts of true/false positives and negatives",
        "Training time (seconds) — time to fit CPDs",
        "Prediction time (seconds) — time for Variable Elimination on all test rows",
        "Failed inferences — count of test rows where pgmpy inference failed (fallback: predict class 0)",
    ]
    for m in metrics:
        doc.add_paragraph(m, style="List Bullet")

    add_para(
        doc,
        "Models were fit using Bayesian parameter estimation (BDeu prior, equivalent_sample_size=5) "
        "with fallback to maximum likelihood. Predictions use a 0.5 probability threshold on "
        "P(heart_disease=1 | evidence)."
    )

    # --- Experiments (bulk) ---
    add_heading(doc, "4. Experiments and Results", level=1)

    # Experiment 1
    add_heading(doc, "4.1 Experiment 1: Training Data Size", level=2)
    add_para(
        doc,
        "I trained the baseline Bayesian Network (all 13 features pointing to heart_disease) using "
        "20%, 40%, 60%, 80%, and 100% of the training set. Stratified subsampling preserved class "
        "balance. The same 60-patient test set was used for all runs."
    )
    add_table(
        doc,
        ["Training %", "Accuracy", "Precision", "Recall", "F1", "Train (s)", "Predict (s)"],
        [
            ["20", "0.483", "0.475", "1.000", "0.644", "12.8", "0.026"],
            ["40", "0.483", "0.475", "1.000", "0.644", "11.7", "0.024"],
            ["60", "0.500", "0.483", "1.000", "0.651", "10.5", "0.024"],
            ["80", "0.500", "0.483", "1.000", "0.651", "10.7", "0.025"],
            ["100", "0.517", "0.491", "1.000", "0.659", "11.1", "0.024"],
        ],
    )
    add_para(
        doc,
        "Findings: F1 improved modestly from 0.644 (20% training) to 0.659 (100% training). Recall "
        "remained 1.0 at every training size—the model always identified every actual disease case, "
        "but at the cost of many false positives (low precision). Accuracy and precision improved "
        "slightly with more data, with diminishing returns after about 60% of the training set."
    )
    add_figure(
        doc,
        FIGURES / "training_size_performance.png",
        "Figure 1: Training data size vs. classification performance (baseline model).",
    )

    # Experiment 2
    add_heading(doc, "4.2 Experiment 2: Network Structure Comparison", level=2)
    add_para(doc, "Three structures were compared on the same 80/20 split:")
    structures = [
        "Baseline — all 13 features connect directly to heart_disease (star topology)",
        "Manual dependency — medically motivated edges (e.g., age → trestbps, oldpeak → slope → heart_disease)",
        "Reduced — 10 selected features, each pointing to heart_disease",
    ]
    for s in structures:
        doc.add_paragraph(s, style="List Bullet")

    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "Train (s)", "Predict (s)"],
        [
            ["baseline", "0.517", "0.491", "1.000", "0.659", "12.2", "0.024"],
            ["manual_dependency", "0.583", "0.528", "1.000", "0.691", "0.66", "0.017"],
            ["reduced", "0.533", "0.500", "0.964", "0.659", "0.33", "0.015"],
        ],
    )
    add_para(
        doc,
        "Findings: The manual dependency structure achieved the best F1 (0.691) and highest accuracy "
        "(0.583). It also trained much faster than the baseline (0.66 s vs. 12.2 s) because the graph "
        "distributes dependencies across intermediate nodes rather than placing all 13 features as "
        "direct parents of heart_disease. The reduced 10-feature model matched baseline F1 but missed "
        "one disease case (recall 0.964)."
    )

    add_figure(
        doc,
        FIGURES / "baseline_network.png",
        "Figure 2: Baseline network structure (Model A).",
    )
    add_figure(
        doc,
        FIGURES / "manual_network.png",
        "Figure 3: Manual dependency network structure (Model B).",
    )
    add_figure(
        doc,
        FIGURES / "reduced_network.png",
        "Figure 4: Reduced-feature network structure (Model C).",
    )
    add_figure(
        doc,
        FIGURES / "network_structure_comparison.png",
        "Figure 5: Network structure comparison (accuracy, precision, recall, F1).",
    )

    # Experiment 3
    add_heading(doc, "4.3 Experiment 3: Feature Selection", level=2)
    add_para(
        doc,
        "Three feature subsets were tested, each using a simple star graph (each feature → heart_disease):"
    )
    features = [
        "all_features — all 13 UCI features",
        "key_medical — age, cp, trestbps, chol, thalach, exang, oldpeak (7 features)",
        "reduced_risk_factor — age, sex, trestbps, chol (4 features)",
    ]
    for f in features:
        doc.add_paragraph(f, style="List Bullet")

    add_table(
        doc,
        ["Feature Set", "Accuracy", "Precision", "Recall", "F1", "Train (s)", "Predict (s)"],
        [
            ["all_features", "0.517", "0.491", "1.000", "0.659", "10.6", "0.024"],
            ["key_medical", "0.567", "0.523", "0.821", "0.639", "0.023", "0.011"],
            ["reduced_risk_factor", "0.567", "0.531", "0.607", "0.567", "0.009", "0.010"],
        ],
    )
    add_para(
        doc,
        "Findings: Using all 13 features produced the best F1 (0.659) among feature-selection configs. "
        "The 7-feature key_medical set was competitive (F1 0.639) and trained almost instantly. The "
        "4-feature reduced_risk_factor set had the lowest F1 (0.567) and recall (0.607), indicating "
        "that too few variables cannot capture the disease patterns in this dataset. Feature reduction "
        "without a better graph structure did not outperform the full feature set."
    )
    add_figure(
        doc,
        FIGURES / "feature_selection_comparison.png",
        "Figure 6: Feature selection comparison.",
    )

    # Best model
    add_heading(doc, "4.4 Best Model and Confusion Matrix", level=2)
    add_para(
        doc,
        "The best overall model was selected by highest F1 across Experiments 2 and 3. The winner was "
        "the manual_dependency network structure."
    )
    add_table(
        doc,
        ["Metric", "Value"],
        [
            ["Model", "manual_dependency"],
            ["Accuracy", "0.583"],
            ["Precision", "0.528"],
            ["Recall", "1.000"],
            ["F1", "0.691"],
            ["True negatives", "10"],
            ["False positives", "25"],
            ["False negatives", "0"],
            ["True positives", "25"],
            ["Failed inferences", "0"],
        ],
    )
    add_para(
        doc,
        "The best model achieved perfect recall on the test set—it never missed a heart disease case. "
        "However, it produced 25 false positives out of 35 healthy patients, meaning precision was only "
        "0.528. This trade-off suggests the model is biased toward predicting disease, which may be "
        "acceptable in a screening setting but problematic when false alarms are costly."
    )
    add_figure(
        doc,
        FIGURES / "best_model_confusion_matrix.png",
        "Figure 7: Confusion matrix for the best model (manual_dependency).",
    )

    # --- Conclusion ---
    add_heading(doc, "5. Conclusion", level=1)
    add_para(
        doc,
        "This project demonstrated that discrete Bayesian Networks can be applied to heart disease "
        "classification on the UCI Cleveland dataset. Among the configurations tested, the manually "
        "designed dependency graph performed best (F1 = 0.691, accuracy = 0.583), outperforming both "
        "the naive baseline star graph and the reduced 10-feature model."
    )
    add_para(
        doc,
        "Key findings:"
    )
    conclusions = [
        "Network structure matters: encoding medical dependencies (age affecting blood pressure and "
        "cholesterol, oldpeak affecting slope) improved F1 by about 0.03 over the baseline and "
        "reduced training time dramatically.",
        "More training data helped modestly: F1 rose from 0.644 to 0.659 as training fraction "
        "increased from 20% to 100%, with recall staying at 1.0 throughout.",
        "Feature selection had mixed results: all 13 features were needed for best recall; reducing "
        "to 4 risk-factor variables dropped F1 to 0.567.",
        "All models tended toward high recall and lower precision, flagging many healthy patients "
        "as diseased. Future work could tune the decision threshold, try different discretization "
        "bins, or explore structure learning from data.",
    ]
    for c in conclusions:
        doc.add_paragraph(c, style="List Bullet")

    add_para(
        doc,
        "All experiments used reproducible settings (random_state=42, stratified 80/20 split). "
        "Results tables are saved in outputs/tables/ and figures in outputs/figures/. "
        "Code is submitted separately as required."
    )

    doc.save(OUTPUT)
    print(f"Report saved to {OUTPUT}")


if __name__ == "__main__":
    build_report()
