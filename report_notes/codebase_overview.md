# How the Codebase Works — End-to-End Overview

This document explains the Heart Disease Bayesian Network project in plain language, from running `python main.py` to getting your report outputs.

---

## The Big Picture

The project answers one question: **Can a Bayesian Network predict heart disease from patient data?**

It does this by:

1. Downloading the UCI Heart Disease dataset
2. Cleaning and preparing the data
3. Training several Bayesian Network models
4. Running three comparison experiments
5. Saving tables, plots, and a written summary for your report

Everything starts from **`main.py`** and flows through the modules in **`src/`**.

```
main.py
   │
   ├── data.py          → load UCI dataset
   ├── preprocessing.py → clean, discretize, split
   ├── experiments.py   → run 3 experiments
   │       └── evaluation.py → train, predict, score
   │       └── models.py     → define & fit networks
   ├── plots.py         → save figures
   └── report_notes/    → save summary markdown
```

---

## Step 1: Entry Point (`main.py`)

When you run:

```bash
python main.py
```

`main()` orchestrates the full pipeline:

| Order | Action |
|-------|--------|
| 1 | Create output folders (`outputs/figures`, `outputs/tables`, `report_notes`) |
| 2 | Load the dataset |
| 3 | Clean missing values |
| 4 | Discretize features into categories |
| 5 | Run Experiment 1 (training size) |
| 6 | Run Experiment 2 (network structures) |
| 7 | Run Experiment 3 (feature selection) |
| 8 | Generate all plots |
| 9 | Pick the best model by F1 score |
| 10 | Retrain best model and save confusion matrix |
| 11 | Write `results_summary.md` and print final stats |

You never need to call the other files manually — `main.py` wires everything together.

---

## Step 2: Loading Data (`src/data.py`)

**Function:** `load_heart_disease_data()`

**What it does:**

- Uses the `ucimlrepo` package to fetch **UCI dataset ID 45** (Heart Disease, Cleveland version)
- Separates **features** (`X`) and **target** (`y`)
- Merges them into one pandas DataFrame
- Renames the target column from `num` to `heart_disease`
- Converts the target to **binary**:
  - `0` = no heart disease
  - `1` = heart disease present (original values 1, 2, 3, or 4)
- Prints dataset size, missing values, and class balance

**Output:** A DataFrame with 303 rows and 14 columns (13 features + target).

---

## Step 3: Preprocessing (`src/preprocessing.py`)

Bayesian Networks require **discrete (categorical)** data, so raw numbers must be transformed.

### `clean_data(df)`

- Ensures `heart_disease` is binary
- Drops any rows with missing values (6 rows removed → 297 rows remain)

### `discretize_features(df)`

Converts continuous features into readable categories:

| Feature | Example bins |
|---------|----------------|
| `age` | young, middle, old |
| `trestbps` | low, normal, high |
| `chol` | low, normal, high |
| `thalach` | low, normal, high |
| `oldpeak` | low, medium, high |

Already-categorical features (`sex`, `cp`, `fbs`, etc.) are converted to strings. The target `heart_disease` becomes `"0"` or `"1"` as strings so pgmpy can use them consistently.

### `train_test_split_data(df)`

- Splits data **80% train / 20% test**
- Uses **stratification** on `heart_disease` so both classes stay balanced
- Uses `random_state=42` for reproducibility

---

## Step 4: Bayesian Network Models (`src/models.py`)

This file defines **what the network looks like** (the graph structure) and **how to learn its parameters** from data.

### Model structures

Three fixed structures for Experiment 2:

**Model A — Baseline (`create_baseline_model`)**
- All 13 features point directly to `heart_disease`
- Simple "star" topology

**Model B — Manual dependency (`create_manual_dependency_model`)**
- Hand-designed medical relationships (e.g. `age → trestbps`, `oldpeak → slope`)
- More realistic causal structure

**Model C — Reduced features (`create_reduced_feature_model`)**
- Only 10 selected features, each pointing to `heart_disease`

**Dynamic model (`create_feature_subset_model`)**
- Used in Experiment 3
- Takes any list of features and connects each one to `heart_disease`

### `fit_model(model, train_df)`

Once the graph structure exists, this function **learns the probabilities** (CPDs) from training data:

1. Subsets the DataFrame to only columns in the model
2. Tries **Bayesian estimation with BDeu smoothing** (helps with sparse data)
3. Falls back to **maximum likelihood** if that fails

Uses pgmpy's `DiscreteBayesianNetwork` (or `BayesianNetwork` on older pgmpy versions).

### `rebuild_best_model(best_row)`

After experiments finish, this rebuilds whichever model won (using metadata saved in the results CSVs) so the confusion matrix matches the reported best model.

---

## Step 5: Prediction & Evaluation (`src/evaluation.py`)

### `predict_with_model(model, test_df)`

For each test patient:

1. Build an **evidence dictionary** from their feature values (excluding the target)
2. Use **Variable Elimination** to compute `P(heart_disease | features)`
3. Predict **1** if probability of disease ≥ 0.5, else **0**
4. If inference fails (unseen state, pgmpy error), use **fallback prediction 0** and count the failure

### `evaluate_predictions(y_true, y_pred)`

Computes standard classification metrics:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix

Uses `zero_division=0` so empty classes don't crash the code.

### `train_and_evaluate(model, train_df, test_df)`

Convenience wrapper used by all experiments:

1. Fit the model (timed)
2. Predict on test set (timed)
3. Return all metrics + failed inference count

---

## Step 6: Experiments (`src/experiments.py`)

All three experiments use the same core loop: **split → train → predict → score → save CSV**.

### Experiment 1: Training Data Size

**Question:** Does more training data improve performance?

- Fixed 80/20 train/test split
- Trains the **baseline model** on 20%, 40%, 60%, 80%, and 100% of the training set
- Always evaluates on the **same test set**
- Saves: `outputs/tables/training_size_results.csv`

### Experiment 2: Network Structure

**Question:** Which graph structure works best?

Compares three models on the same train/test split:

| Model | Description |
|-------|-------------|
| `baseline` | All features → heart_disease |
| `manual_dependency` | Medical dependency graph |
| `reduced` | 10-feature star graph |

Saves: `outputs/tables/network_structure_results.csv`

Each row includes `experiment`, `model_name`, `features`, metrics, timing, and `failed_inferences` so the best model can be rebuilt later.

### Experiment 3: Feature Selection

**Question:** Do we need all 13 features?

Compares three feature sets (each with a simple star graph):

| Feature set | Features used |
|-------------|---------------|
| `all_features` | All 13 |
| `key_medical` | age, cp, trestbps, chol, thalach, exang, oldpeak |
| `reduced_risk_factor` | age, sex, trestbps, chol |

Saves: `outputs/tables/feature_selection_results.csv`

---

## Step 7: Plotting (`src/plots.py`)

Generates report-ready PNG figures in `outputs/figures/`:

| Plot | File |
|------|------|
| Baseline network diagram | `baseline_network.png` |
| Manual dependency diagram | `manual_network.png` |
| Reduced feature diagram | `reduced_network.png` |
| Training size line chart | `training_size_performance.png` |
| Structure comparison bar chart | `network_structure_comparison.png` |
| Feature selection bar chart | `feature_selection_comparison.png` |
| Best model confusion matrix | `best_model_confusion_matrix.png` |

Network diagrams use **networkx**; the confusion matrix uses **seaborn**.

---

## Step 8: Best Model Selection (`main.py`)

After experiments 2 and 3 finish:

1. Combine their results DataFrames
2. Pick the row with the **highest F1 score**
3. Call `rebuild_best_model()` to recreate that exact configuration
4. Retrain on a fresh 80/20 split (`random_state=42`)
5. Evaluate and save the confusion matrix

This ensures the confusion matrix always matches the model reported as "best."

Experiment 1 (training size) is **not** included in best-model selection — it varies data amount, not model type.

---

## Step 9: Final Summary (`main.py` → `report_notes/results_summary.md`)

`write_results_summary()` writes a markdown file with:

- Dataset sizes (before/after cleaning, train/test counts)
- Best model name, experiment type, and features
- Accuracy, precision, recall, F1
- False positives and false negatives
- Failed inference count
- Short notes on which experiment performed best

A condensed version is also printed to the terminal.

---

## File Map

```
heartdisease/
├── main.py                 # Start here — runs everything
├── requirements.txt        # Python dependencies
├── README.md               # Setup and run instructions
│
├── src/
│   ├── data.py             # Fetch UCI dataset
│   ├── preprocessing.py    # Clean, discretize, split
│   ├── models.py           # Network structures + fitting
│   ├── evaluation.py       # Predict + metrics
│   ├── experiments.py      # Three experiment runners
│   └── plots.py            # Figure generation
│
├── outputs/
│   ├── tables/             # CSV results (3 files)
│   └── figures/            # PNG plots (7 files)
│
└── report_notes/
    ├── results_summary.md  # Auto-generated after each run
    └── codebase_overview.md  # This document
```

---

## Data Flow (One Patient Through the System)

To make it concrete, here is what happens to a single patient row:

1. **Loaded** from UCI with 13 numeric/categorical features and a `num` label
2. **Converted** to binary `heart_disease` (0 or 1)
3. **Cleaned** — row dropped if any value is missing
4. **Discretized** — e.g. age `52` becomes `"middle"`, chol `233` becomes `"normal"`
5. **Split** — assigned to train or test set (80/20)
6. **Used in training** — contributes to probability tables in the Bayesian Network
7. **At test time** — features become evidence; the model infers disease probability
8. **Scored** — prediction compared to true label for accuracy/F1/etc.

---

## Key Design Choices

| Choice | Why |
|--------|-----|
| Binary target | Simplifies classification; standard for this dataset |
| Discretization | pgmpy discrete Bayesian Networks require categorical variables |
| Bayesian smoothing (BDeu) | Helps when the baseline model has 13 parents but only ~300 rows |
| Inference fallback | Prevents crashes if a test value was never seen in training |
| Stratified splits | Keeps class balance in train and test |
| `random_state=42` | Makes results reproducible for your report |
| Metadata in CSVs | Lets `main.py` rebuild the exact best model for the confusion matrix |

---

## What You Need for Your Report

After one run of `python main.py`, you have everything:

- **3 CSV tables** → paste into report tables or analyze further
- **7 PNG figures** → drop into report figures section
- **`results_summary.md`** → starting point for results discussion
- **Console output** → quick sanity check of best model stats

No manual steps required beyond running the script.
