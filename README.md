# Heart Disease Prediction Using a Bayesian Network

CS179 machine learning project that builds and evaluates Bayesian Network classifiers for heart disease prediction using the UCI Heart Disease Dataset.

## Project Goal

Use the UCI Cleveland Heart Disease dataset to train pgmpy Bayesian Networks, then compare performance across training data size, network structure, and feature selection. Results are saved as CSV tables, PNG figures, and a written summary for the final report.

## Dataset

- **Source:** [UCI Heart Disease Dataset (id=45)](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Instances:** 303 (Cleveland/processed version)
- **Features:** 13 input variables
- **Target:** `num` converted to binary `heart_disease` (0 = no disease, 1 = disease present)

## macOS Setup

### 1. Create the virtual environment

```bash
python3 -m venv .venv
```

### 2. Activate the virtual environment

```bash
source .venv/bin/activate
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

```bash
python main.py
```

## Results

After running `main.py`, outputs are saved automatically:

**Tables** (`outputs/tables/`):
- `training_size_results.csv`
- `network_structure_results.csv`
- `feature_selection_results.csv`

**Figures** (`outputs/figures/`):
- `baseline_network.png`
- `manual_network.png`
- `reduced_network.png`
- `training_size_performance.png`
- `network_structure_comparison.png`
- `feature_selection_comparison.png`
- `best_model_confusion_matrix.png`

**Summary** (`report_notes/`):
- `results_summary.md`

## Project Structure

```text
heartdisease/
├── .cursorrules
├── README.md
├── requirements.txt
├── main.py
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── experiments.py
│   ├── evaluation.py
│   └── plots.py
├── outputs/
│   ├── figures/
│   └── tables/
└── report_notes/
    └── results_summary.md
```
