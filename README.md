# stroke-risk-classifier

> Binary classification pipeline for ischemic stroke risk prediction using clinical and demographic features, with class imbalance handling via SMOTE and threshold-optimized inference.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [Feature Importance](#feature-importance)
- [Installation](#installation)
- [Usage](#usage)
- [Tech Stack](#tech-stack)

---

## Overview

Stroke is the second leading cause of death globally. Early identification of high-risk patients enables timely clinical intervention. This project builds a supervised binary classification model to predict stroke occurrence using patient health records, with particular focus on handling severe class imbalance (≈4.9% positive class).

**Key design decisions:**
- SMOTE applied exclusively on training data to prevent data leakage
- Stratified train/test split to preserve class distribution
- Custom probability threshold (0.3) tuned to maximize recall on the minority (stroke) class
- IQR-based outlier clipping for BMI; log1p transform for skewed glucose levels

---

## Dataset

**Source:** [Healthcare Dataset — Stroke Data](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) via Kaggle

| Property | Value |
|---|---|
| Rows | 5,110 |
| Features | 10 input + 1 target |
| Target | `stroke` (binary: 0 / 1) |
| Class distribution | ~95.1% No Stroke / ~4.9% Stroke |
| Missing values | `bmi` (201 nulls → imputed with median) |

**Features:**

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Patient age in years |
| `hypertension` | Binary | Presence of hypertension |
| `heart_disease` | Binary | Presence of heart disease |
| `avg_glucose_level` | Numeric | Average blood glucose level (mg/dL) |
| `bmi` | Numeric | Body mass index |
| `gender` | Categorical | Male / Female / Other |
| `ever_married` | Categorical | Marital status |
| `work_type` | Categorical | Employment category |
| `Residence_type` | Categorical | Urban / Rural |
| `smoking_status` | Categorical | Smoking history |

---

## Project Structure

```
stroke-risk-classifier/
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── notebooks/
│   └── heart-stroke-prediction.ipynb   # Full EDA + modelling pipeline
├── models/
│   └── model.pkl                        # Serialized RandomForest (pickle)
├── README.md
└── requirements.txt
```

---

## Methodology

### 1. Preprocessing
- Dropped non-informative `id` column
- Imputed `bmi` nulls with median
- Clipped BMI outliers via IQR fencing (Q1 − 1.5×IQR, Q3 + 1.5×IQR)
- Applied `log1p` transformation to `avg_glucose_level` (right-skewed, skewness reduced from ~1.8 → ~0.3)
- One-hot encoded all categorical features (`drop_first=True`); dropped near-zero variance columns (`work_type_Never_worked`, `gender_Other`)

### 2. Statistical Feature Analysis
- **Numeric vs target:** Independent samples t-test (Welch)
- **Categorical vs target:** Chi-square test of independence
- **Categorical vs numeric:** One-way ANOVA
- **Feature ranking:** Mutual Information scores + Random Forest importances

### 3. Class Imbalance Handling
- Applied **SMOTE** (Synthetic Minority Oversampling Technique) on training split only
- Post-SMOTE training distribution: balanced 50/50

### 4. Model Training
- Algorithm: `RandomForestClassifier` (scikit-learn)
- Hyperparameters: `n_estimators=200`, `class_weight='balanced'`, `random_state=42`
- Train/test split: 80/20, stratified by target

### 5. Threshold Optimization
- Default threshold (0.5) yields near-zero recall on stroke class
- Lowered decision threshold to **0.3** on predicted probabilities to improve minority class recall at the cost of precision

---

## Results

Evaluated on 1,022 held-out test samples (80/20 stratified split).

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| 0 — No Stroke | 0.96 | 0.87 | 0.92 | 972 |
| 1 — Stroke | 0.13 | 0.36 | **0.19** | 50 |
| **Accuracy** | | | **0.85** | 1022 |
| Macro Avg | 0.55 | 0.62 | 0.55 | 1022 |
| Weighted Avg | 0.92 | 0.85 | 0.88 | 1022 |

### Metric Interpretation

| Metric | Value | Note |
|---|---|---|
| Overall Accuracy | 85% | Inflated by majority class dominance |
| Stroke Recall | **36%** | Model correctly flags 18 of 50 true stroke cases |
| Stroke Precision | 13% | High false-positive rate — acceptable in clinical screening |
| Stroke F1-Score | 0.19 | Reflects minority class difficulty at this threshold |
| Weighted F1 | 0.88 | Driven by majority class performance |

> **Clinical framing:** In a screening context, recall (sensitivity) on the positive class is the primary metric. Missing a true stroke case (false negative) carries a higher clinical cost than a false alarm. The threshold of 0.3 was chosen to prioritize sensitivity over precision.

---

## Feature Importance

Top 10 features by Random Forest importance (200 trees, `class_weight='balanced'`):

| Rank | Feature | Importance |
|---|---|---|
| 1 | `age` | 0.3788 |
| 2 | `avg_glucose_level` | 0.2023 |
| 3 | `bmi` | 0.1780 |
| 4 | `ever_married_Yes` | 0.0367 |
| 5 | `hypertension` | 0.0325 |
| 6 | `Residence_type_Urban` | 0.0241 |
| 7 | `gender_Male` | 0.0237 |
| 8 | `heart_disease` | 0.0219 |
| 9 | `smoking_status_never smoked` | 0.0208 |
| 10 | `work_type_Private` | 0.0185 |

Age, glucose level, and BMI collectively account for ~76% of model decision weight — consistent with established clinical risk factors for stroke.

---

## Installation

```bash
git clone https://github.com/<your-username>/stroke-risk-classifier.git
cd stroke-risk-classifier
pip install -r requirements.txt
```

**requirements.txt**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
scipy
```

---

## Usage

Open and run the full pipeline notebook:

```bash
jupyter notebook notebooks/heart-stroke-prediction.ipynb
```

Or load the serialized model for inference:

```python
import pickle
import pandas as pd

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Pass preprocessed feature vector
probs = model.predict_proba(X_new)[:, 1]
predictions = (probs > 0.3).astype(int)
```

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Manipulation | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Statistical Testing | SciPy (t-test, chi-square, ANOVA) |
| ML Framework | scikit-learn |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Feature Selection | Mutual Information, RF Importances |
| Model Serialization | pickle |
| Environment | Kaggle Notebooks |

---

## License

This project is for educational and portfolio purposes. Dataset is publicly available on Kaggle under its respective license.
