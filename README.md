# Breast Cancer Wisconsin Diagnostic — ML Classification Project

**Module:** OCOM5200M Machine Learning (Assessment 2)
**Student ID:** 202031023
**Submission deadline:** 26 October 2026, 14:00 (London)

---

## Overview

This project compares two supervised classification techniques — **Logistic Regression** and an **RBF-kernel Support Vector Machine (SVM)** — on the [Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) from UCI. The goal is to classify breast tumours as **malignant** (positive class) or **benign** using 30 numeric predictors derived from digitized images of fine needle aspirates.

The analysis follows a reproducible, leakage-safe workflow: a single stratified 80/20 train–test split is shared by both techniques, hyperparameters are tuned via stratified 5-fold cross-validation on the training data only, and the held-out test set is used exactly once for final evaluation.

---

## Dataset

| Property | Value |
|---|---|
| Source | UCI ML Repository — ID 17 |
| Samples | 569 |
| Features | 30 (continuous, numeric) |
| Target | `Diagnosis` — Benign (0) / Malignant (1) |
| Class distribution | 357 benign (62.7%) · 212 malignant (37.3%) |

Feature names follow a three-group convention:

- `mean_*` — mean value of each cell nucleus measurement
- `se_*` — standard error
- `worst_*` — largest (worst) value across the sample

---

## Project structure

```
ml-breast-cancer/
├── 202031023.ipynb                   # Main notebook — all analysis and narrative
├── OCOM5200M_SA2_Submission_Validator.py  # Submission validator (provided by module)
├── validation_report.json            # Output of the validator
└── README.md                         # This file
```

---

## Methods

### Shared setup

- **Seed:** `PROJECT_SEED = 1023` (last 4 digits of student ID)
- **Split:** stratified 80/20 train–test (`random_state=PROJECT_SEED`)
- **Scaling:** `StandardScaler` fitted on training data only, applied inside each pipeline
- **Cross-validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=PROJECT_SEED)`
- **Tuning metric:** malignant recall (minimising false negatives is the clinical priority)

### Technique 1 — Logistic Regression

- Solver: `lbfgs`, `max_iter=1000`
- Tuned hyperparameter: `C` over `[0.001, 0.01, 0.1, 1, 10, 100, 1000]`
- **Selected:** `C=1` — mean CV malignant recall **0.9647**

### Technique 2 — RBF-kernel SVM

- Grid search over `C ∈ {0.1, 1, 10, 100}` × `gamma ∈ {0.001, 0.01, 0.1, 1}`
- **Selected:** `C=10`, `gamma=0.01` — mean CV malignant recall **0.9588**

---

## Results (held-out test set)

| Model | Malignant recall | Precision | F1-score | Balanced accuracy | Accuracy | False negatives |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9524 | 0.9756 | 0.9639 | 0.9692 | 0.9737 | 2 |
| RBF SVM | **0.9762** | 0.9762 | **0.9762** | **0.9812** | **0.9825** | **1** |

**Selected model: RBF SVM** — it missed one fewer malignant case than Logistic Regression without increasing false positives, better satisfying the clinical priority of minimising false negatives.

---

## How to run

### Prerequisites

Python 3.9+ is recommended. Install the required packages:

```bash
pip install jupyter pandas numpy scikit-learn seaborn matplotlib ucimlrepo
```

### Running the notebook

1. Clone or download the repository.
2. Open a terminal in the project directory and launch Jupyter:

```bash
jupyter notebook 202031023.ipynb
```

3. In the notebook menu, select **Kernel → Restart Kernel and Run All Cells**.  
   Every output must be visible before submission.

### Validating for submission

Run the provided validator script against the notebook:

```bash
python OCOM5200M_SA2_Submission_Validator.py 202031023.ipynb
```

A `validation_report.json` will be written. Resolve any reported errors before submitting.

---

## Notebook structure

| Section | Description |
|---|---|
| Submission details | Student ID, seed, and reproducibility declaration |
| 1a–b | Aims, objectives, and workflow plan |
| 2 | Dataset case study analysis (imbalance, leakage risks, correlated features) |
| 3 | Dataset description, EDA, outlier analysis, and class distribution visualizations |
| 4a–d | Logistic Regression: motivation, pipeline, hyperparameter tuning, CV performance |
| 5a–d | RBF SVM: motivation, pipeline, hyperparameter tuning, CV performance |
| 6a–c | Overfitting diagnostics, final test evaluation, model selection |
| 7a–b | Technical and stakeholder perspective on the selected model |
| 8a–c | Accomplishments, evidence-based reflection, and future work |
| References | All cited sources in Leeds Harvard style |
| AI acknowledgement | Generative AI tool declaration |

---

## Reproducibility notes

- All preprocessing (scaling, IQR bounds) is computed from training data only and applied to test data — no leakage.
- `PROJECT_SEED` is used for every stochastic step: the train–test split, all cross-validation folds, and `GridSearchCV`.
- The test set is used exactly once, in Section 6b, for final evaluation.
