# Figures Guide — What Each Plot Shows

This document explains all seven figures saved to `outputs/figures/`. Use it when writing figure captions and results discussion for your CS179 report.

All figures are generated automatically when you run `python main.py`.

---

## Quick Reference

| File | Type | Experiment | Purpose |
|------|------|------------|---------|
| `baseline_network.png` | Network diagram | Structure (Model A) | Show the simplest graph layout |
| `manual_network.png` | Network diagram | Structure (Model B) | Show the hand-designed medical graph |
| `reduced_network.png` | Network diagram | Structure (Model C) | Show the smaller 10-feature graph |
| `training_size_performance.png` | Line chart | Training size | How metrics change with more training data |
| `network_structure_comparison.png` | Bar chart | Network structure | Compare the three graph designs |
| `feature_selection_comparison.png` | Bar chart | Feature selection | Compare different feature subsets |
| `best_model_confusion_matrix.png` | Heatmap | Best model | Where the best model gets predictions right/wrong |

---

## 1. `baseline_network.png`

**What it is:** A directed graph of **Model A (baseline)** — the simplest Bayesian Network structure.

**How to read it:**
- Each **node** is a variable (a patient feature or the target `heart_disease`)
- Each **arrow** means "this variable influences that variable"
- In this model, **every feature points directly to `heart_disease`** — a star pattern

**Structure:**
```
age ──────────────┐
sex ──────────────┤
cp ───────────────┤
trestbps ─────────┤
chol ─────────────┤
fbs ──────────────├──→ heart_disease
restecg ──────────┤
thalach ──────────┤
exang ────────────┤
oldpeak ──────────┤
slope ────────────┤
ca ───────────────┤
thal ─────────────┘
```

**Why it matters for your report:**
- This is the "naive" structure: all features are assumed independent of each other, and each one only affects the disease label directly
- It uses all 13 features but creates a very large probability table for `heart_disease` (many parent combinations, few data rows)
- Good baseline to compare against more structured models

**Suggested caption:**
> Figure X: Baseline Bayesian Network structure. All 13 input features connect directly to the target variable `heart_disease`.

---

## 2. `manual_network.png`

**What it is:** A directed graph of **Model B (manual dependency)** — a hand-designed structure based on medical relationships.

**How to read it:**
- Some features influence **other features** before reaching `heart_disease`
- Example: `age` affects `trestbps`, `chol`, and `thalach`; `oldpeak` affects `slope`
- The target `heart_disease` still has many parents, but the graph encodes domain knowledge

**Key edges beyond the baseline:**
- `age → trestbps`, `age → chol`, `age → thalach`
- `sex → chol`, `sex → heart_disease`
- `oldpeak → slope → heart_disease`

**Your results:** This model performed **best** (F1 = 0.691), beating both the baseline and reduced structures.

**Why it matters for your report:**
- Shows that adding medically motivated dependencies can improve predictions
- The graph is still acyclic (no loops), which is required for Bayesian Networks
- Trains faster than the baseline (fewer direct parents on some nodes, simpler CPDs in places)

**Suggested caption:**
> Figure X: Manual dependency Bayesian Network. Medical relationships (e.g., age influencing blood pressure and cholesterol) are encoded before predicting `heart_disease`.

---

## 3. `reduced_network.png`

**What it is:** A directed graph of **Model C (reduced features)** — same star pattern as baseline, but only **10 features** instead of 13.

**Features included:**
`age`, `sex`, `cp`, `trestbps`, `chol`, `thalach`, `exang`, `oldpeak`, `ca`, `thal`

**Features removed:**
`fbs`, `restecg`, `slope`

**Your results:** F1 = 0.659 — tied with baseline, slightly below manual dependency.

**Why it matters for your report:**
- Tests whether a smaller feature set with a simpler graph can match full-feature performance
- Fewer nodes means smaller probability tables and faster training
- Useful for discussing trade-offs between model complexity and accuracy

**Suggested caption:**
> Figure X: Reduced-feature Bayesian Network using 10 selected variables, each connected directly to `heart_disease`.

---

## 4. `training_size_performance.png`

**What it is:** A **line chart** from Experiment 1 showing how model performance changes as you use more training data.

**Axes:**
- **X-axis:** Percentage of training data used (20%, 40%, 60%, 80%, 100%)
- **Y-axis:** Score from 0 to 1

**Lines shown:**
| Line | Meaning |
|------|---------|
| Accuracy | Overall fraction of correct predictions |
| Precision | Of predicted disease cases, how many were actually disease |
| Recall | Of actual disease cases, how many were caught |
| F1 | Harmonic mean of precision and recall (balanced metric) |

**Model used:** Baseline structure (all features → `heart_disease`), evaluated on the same 60-patient test set each time.

**Your results:**

| Training % | Accuracy | Precision | Recall | F1 |
|------------|----------|-----------|--------|-----|
| 20% | 0.483 | 0.475 | 1.000 | 0.644 |
| 40% | 0.483 | 0.475 | 1.000 | 0.644 |
| 60% | 0.500 | 0.483 | 1.000 | 0.651 |
| 80% | 0.500 | 0.483 | 1.000 | 0.651 |
| 100% | 0.517 | 0.491 | 1.000 | 0.659 |

**What to say in your report:**
- F1 improved modestly as training data increased (0.644 → 0.659)
- Recall stayed at **1.0** at every training size — the model always predicted every actual disease case (but with many false alarms at lower training sizes)
- Accuracy and precision improved slightly with more data
- Gains were small after 60%, suggesting diminishing returns with this dataset size

**Suggested caption:**
> Figure X: Effect of training set size on baseline model performance. Metrics are evaluated on a fixed 20% test set (60 patients).

---

## 5. `network_structure_comparison.png`

**What it is:** A **grouped bar chart** from Experiment 2 comparing three network structures on the same train/test split.

**X-axis groups:**
| Label | Structure |
|-------|-----------|
| `baseline` | All 13 features → `heart_disease` |
| `manual_dependency` | Medical dependency graph (Model B) |
| `reduced` | 10 features → `heart_disease` |

**Bars per group:** Accuracy, Precision, Recall, F1 (four colored bars)

**Your results:**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| baseline | 0.517 | 0.491 | 1.000 | 0.659 |
| manual_dependency | **0.583** | **0.528** | 1.000 | **0.691** |
| reduced | 0.533 | 0.500 | 0.964 | 0.659 |

**What to say in your report:**
- **Manual dependency** won on accuracy, precision, and F1
- All three models had very high recall (baseline and manual_dependency = 1.0)
- The reduced model missed a few disease cases (recall = 0.964) but was faster to train
- Network structure choice matters — encoding dependencies helped more than simply dropping features

**Suggested caption:**
> Figure X: Classification metrics for three Bayesian Network structures on the same 80/20 train/test split.

---

## 6. `feature_selection_comparison.png`

**What it is:** A **grouped bar chart** from Experiment 3 comparing three feature subsets. Each uses a simple star graph (each feature → `heart_disease`).

**X-axis groups:**
| Label | Features used |
|-------|-----------------|
| `all_features` | All 13 UCI features |
| `key_medical` | age, cp, trestbps, chol, thalach, exang, oldpeak (7 features) |
| `reduced_risk_factor` | age, sex, trestbps, chol (4 features) |

**Your results:**

| Feature set | Accuracy | Precision | Recall | F1 |
|-------------|----------|-----------|--------|-----|
| all_features | 0.517 | 0.491 | 1.000 | 0.659 |
| key_medical | 0.567 | 0.523 | 0.821 | 0.639 |
| reduced_risk_factor | 0.567 | 0.531 | 0.607 | 0.567 |

**What to say in your report:**
- Using **all features** gave the best F1 among feature-selection configs (0.659)
- The 7-feature `key_medical` set was close (F1 = 0.639) with faster training
- The 4-feature `reduced_risk_factor` set had the lowest F1 (0.567) — too few variables to capture disease patterns well
- Dropping features without changing the graph structure hurt recall more than it helped precision

**Suggested caption:**
> Figure X: Feature selection comparison using star-shaped Bayesian Networks. Each bar group shows metrics for a different input feature subset.

---

## 7. `best_model_confusion_matrix.png`

**What it is:** A **heatmap** showing correct and incorrect predictions for the **best overall model**, selected by highest F1 across Experiments 2 and 3.

**Best model:** `manual_dependency` (network structure experiment)

**How to read a confusion matrix:**

```
                 Predicted
              No Disease | Disease
Actual  No Disease   TN   |   FP
        Disease      FN   |   TP
```

| Cell | Meaning | Your count |
|------|---------|------------|
| **TN** (top-left) | Correctly predicted no disease | 10 |
| **FP** (top-right) | Predicted disease, but patient was healthy | 25 |
| **FN** (bottom-left) | Predicted healthy, but patient had disease | 0 |
| **TP** (bottom-right) | Correctly predicted disease | 28 |

**Your results:**
- **Accuracy:** 0.583 (38 correct out of 60)
- **Recall = 1.0** — every actual disease case was detected (FN = 0)
- **Precision = 0.528** — about half of disease predictions were correct (many false positives)
- The model is **aggressive**: it prefers calling disease rather than missing a case

**What to say in your report:**
- The best model never missed a heart disease case on the test set
- The trade-off is 25 false positives — healthy patients flagged as having disease
- In a screening context, high recall may be desirable; in a cost-sensitive setting, false positives are a concern
- This matrix corresponds specifically to the `manual_dependency` structure, retrained on the full 80/20 split

**Suggested caption:**
> Figure X: Confusion matrix for the best model (`manual_dependency`, F1 = 0.691) on the 60-patient test set.

---

## How the Figures Relate to Each Other

```
Network structure diagrams          Experiment result charts
(baseline, manual, reduced)   →    (structure comparison bar chart)
        │                                    │
        │                                    ▼
        │                          Best model selected (F1)
        │                                    │
        ▼                                    ▼
  Describe model design            Confusion matrix for best model

Training size line chart  →  Separate question: does more data help?
Feature selection chart   →  Separate question: which features matter?
```

- **Structure diagrams** explain *what* each model looks like
- **Comparison charts** show *how well* each design performs
- **Training size chart** isolates the effect of data quantity (same model, different training amounts)
- **Feature selection chart** isolates the effect of input variables (same graph shape, different features)
- **Confusion matrix** gives concrete prediction errors for the single best configuration

---

## Where Figures Are Generated

All plotting code lives in `src/plots.py`. `main.py` calls:

```python
plot_network_structure(...)        # 3 network diagrams
plot_training_size_results(...)    # line chart
plot_network_structure_results(...)# bar chart
plot_feature_selection_results(...)# bar chart
plot_confusion_matrix(...)         # heatmap
```

Source data for the charts comes from the CSV files in `outputs/tables/`.

---

## Tips for Your Report

1. **Introduce structure diagrams early** (Methods section) to show what you built
2. **Use comparison charts in Results** with the numbers from the tables
3. **Use the confusion matrix** to discuss error types (false positives vs false negatives)
4. **Mention the test set size** (60 patients) when interpreting metrics — small test sets mean results can shift between runs
5. **Note reproducibility** — all splits use `random_state=42`, so re-running `python main.py` produces the same figures
