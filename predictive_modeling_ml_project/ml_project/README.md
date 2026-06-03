# Predictive Modeling Using Machine Learning

**Internship Project #2** | Due: 15 Jun 2026

---

## What this project does

Builds and compares three classification models to predict whether a student will pass or fail, based on their study habits, attendance, and background. The goal was to go through a full ML workflow — from raw data all the way to evaluation and model saving.

---

## Project Structure

```
ml_project/
│
├── data/
│   └── student_data.csv          # generated dataset (500 students)
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── Predictive_Modeling_ML.ipynb   # full walkthrough notebook
│
├── outputs/
│   ├── model_report.txt               # accuracy, AUC, classification reports
│   └── plots/
│       ├── 01_correlation_heatmap.png
│       ├── 02_study_attendance_dist.png
│       ├── 03_feature_distributions.png
│       ├── 04_model_accuracy_comparison.png
│       ├── 05_confusion_matrices.png
│       ├── 06_roc_curves.png
│       ├── 07_feature_importance.png
│       ├── 08_decision_boundaries.png
│       ├── 09_cv_boxplot.png
│       └── 10_prediction_confidence.png
│
├── generate_dataset.py    # creates the raw dataset
├── predictive_model.py    # main training + evaluation pipeline
├── predict_new.py         # run inference on new data
├── requirements.txt
└── README.md
```

---

## How to run

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. generate dataset
python generate_dataset.py

# 3. train models and produce all plots
python predictive_model.py

# 4. predict on new students
python predict_new.py

# 5. (optional) interactive notebook
jupyter notebook notebooks/Predictive_Modeling_ML.ipynb
```

---

## Models

| Model | Approach |
|---|---|
| Logistic Regression | Linear baseline, trained on scaled features |
| Decision Tree | Depth-5 tree, interpretable rules |
| Random Forest | 100 trees, best overall accuracy |

---

## Evaluation

Each model is evaluated on:
- **Accuracy** (test + 10-fold CV)
- **Precision / Recall / F1** (classification report)
- **Confusion Matrix**
- **ROC Curve + AUC score**
- **Feature Importance** (Random Forest)

---

## Key findings

- `study_hours`, `prev_score`, and `attendance` are the three most important features
- Random Forest achieved the best test accuracy and AUC
- Part-time job negatively impacts pass probability (as expected)

---

## Libraries used

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `joblib`

---

*Submitted for Internship ML Project — Predictive Modeling*
