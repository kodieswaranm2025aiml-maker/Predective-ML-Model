# predictive_model.py
#
# Predictive Modeling Using Machine Learning
# ------------------------------------------
# Task: Predict whether a student will pass or fail
# based on their study habits, attendance, and background.
#
# Models used:  Logistic Regression, Decision Tree, Random Forest
# Evaluation:   Accuracy, Classification Report, Confusion Matrix, ROC Curve
#
# I tried three different classifiers and compared them side by side.
# Random Forest came out best in my tests, which isn't too surprising.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os, warnings

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier, export_text
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (accuracy_score, classification_report,
                                       confusion_matrix, roc_curve, auc,
                                       ConfusionMatrixDisplay)
warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────
DATA_PATH   = "data/student_data.csv"
MODEL_DIR   = "models"
PLOTS_DIR   = "outputs/plots"
REPORT_PATH = "outputs/model_report.txt"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)
os.makedirs("outputs",  exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 130


# ───────────────────────────────────────────
# 1. Load & quick look at the data
# ───────────────────────────────────────────
print("\n" + "="*55)
print(" 1. LOADING DATA")
print("="*55)

df = pd.read_csv(DATA_PATH)
print(f"  Shape  : {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"\n  First few rows:\n{df.head()}")
print(f"\n  Class balance:\n{df['passed'].value_counts()}")
print(f"\n  Missing values: {df.isnull().sum().sum()}")


# ───────────────────────────────────────────
# 2. EDA -- a few quick plots before modelling
# ───────────────────────────────────────────
print("\n" + "="*55)
print(" 2. EXPLORATORY DATA ANALYSIS")
print("="*55)

# 2a. Correlation heatmap
fig, ax = plt.subplots(figsize=(9, 6))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/01_correlation_heatmap.png")
plt.close()
print("  ✓ Plot saved: 01_correlation_heatmap")

# 2b. Study hours vs pass/fail
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, col in enumerate(["study_hours", "attendance"]):
    sns.histplot(data=df, x=col, hue="passed", bins=20,
                 palette={0: "#EF5350", 1: "#42A5F5"},
                 alpha=0.7, ax=axes[i])
    axes[i].set_title(f"{col.replace('_',' ').title()} by Outcome",
                      fontsize=12, fontweight="bold")
    axes[i].legend(["Fail", "Pass"], title="Result")
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/02_study_attendance_dist.png")
plt.close()
print("  ✓ Plot saved: 02_study_attendance_dist")

# 2c. Feature distributions
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
features = ["study_hours","attendance","prev_score","assignments",
            "sleep_hours","part_time_job","internet_hrs","parent_edu"]
axes = axes.flatten()
for i, col in enumerate(features):
    df[col].hist(ax=axes[i], bins=20, color="#5C6BC0", edgecolor="white")
    axes[i].set_title(col.replace("_", " ").title(), fontsize=10)
plt.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/03_feature_distributions.png")
plt.close()
print("  ✓ Plot saved: 03_feature_distributions")


# ───────────────────────────────────────────
# 3. Prepare data
# ───────────────────────────────────────────
print("\n" + "="*55)
print(" 3. PREPARING DATA")
print("="*55)

X = df.drop("passed", axis=1)
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train size : {len(X_train)}")
print(f"  Test  size : {len(X_test)}")

# Scale features -- important for Logistic Regression
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Save scaler for later use
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
print("  Scaler saved → models/scaler.pkl")


# ───────────────────────────────────────────
# 4. Train models
# ───────────────────────────────────────────
print("\n" + "="*55)
print(" 4. TRAINING MODELS")
print("="*55)

models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, max_depth=7,
                                                  random_state=42, n_jobs=-1)
}

results   = {}
roc_data  = {}

for name, model in models.items():
    use_scaled = name == "Logistic Regression"
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc  if use_scaled else X_test

    model.fit(Xtr, y_train)
    preds      = model.predict(Xte)
    probs      = model.predict_proba(Xte)[:, 1]
    acc        = accuracy_score(y_test, preds)
    cv_scores  = cross_val_score(model, Xtr, y_train, cv=5, scoring="accuracy")

    results[name] = {
        "model"    : model,
        "preds"    : preds,
        "probs"    : probs,
        "accuracy" : acc,
        "cv_mean"  : cv_scores.mean(),
        "cv_std"   : cv_scores.std(),
        "report"   : classification_report(y_test, preds,
                                           target_names=["Fail","Pass"]),
        "cm"       : confusion_matrix(y_test, preds)
    }

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_data[name] = (fpr, tpr, auc(fpr, tpr))

    print(f"\n  ── {name} ──")
    print(f"  Test Accuracy  : {acc*100:.2f}%")
    print(f"  CV Accuracy    : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"  Classification Report:\n{results[name]['report']}")

    # save model
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"{MODEL_DIR}/{safe_name}.pkl")
    print(f"  Model saved → models/{safe_name}.pkl")


# ───────────────────────────────────────────
# 5. Visualise results
# ───────────────────────────────────────────
print("\n" + "="*55)
print(" 5. GENERATING EVALUATION PLOTS")
print("="*55)

# 5a. Model accuracy comparison
fig, ax = plt.subplots(figsize=(8, 5))
names   = list(results.keys())
accs    = [results[n]["accuracy"] * 100 for n in names]
cv_means= [results[n]["cv_mean"]  * 100 for n in names]
x       = np.arange(len(names))
w       = 0.35
bars1   = ax.bar(x - w/2, accs,     w, label="Test Accuracy",  color="#42A5F5")
bars2   = ax.bar(x + w/2, cv_means, w, label="CV Accuracy",    color="#66BB6A")
for bar in bars1 + bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
            f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 110)
ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
ax.legend()
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/04_model_accuracy_comparison.png")
plt.close()
print("  ✓ Plot saved: 04_model_accuracy_comparison")

# 5b. Confusion matrices (all 3)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, name in zip(axes, names):
    cm = results[name]["cm"]
    disp = ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=11, fontweight="bold")
plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/05_confusion_matrices.png")
plt.close()
print("  ✓ Plot saved: 05_confusion_matrices")

# 5c. ROC curves
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#EF5350", "#42A5F5", "#66BB6A"]
for (name, (fpr, tpr, roc_auc)), color in zip(roc_data.items(), colors):
    ax.plot(fpr, tpr, lw=2.2, color=color,
            label=f"{name}  (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier")
ax.fill_between([0, 1], [0, 1], alpha=0.05, color="grey")
ax.set_xlim(0, 1.01);  ax.set_ylim(0, 1.05)
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/06_roc_curves.png")
plt.close()
print("  ✓ Plot saved: 06_roc_curves")

# 5d. Feature importance (Random Forest)
rf_model    = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors_bar = ["#EF5350" if v < importances.median() else "#42A5F5"
              for v in importances.values]
ax.barh(importances.index, importances.values, color=colors_bar)
ax.set_title("Feature Importance  (Random Forest)", fontsize=14, fontweight="bold")
ax.set_xlabel("Importance Score")
for i, v in enumerate(importances.values):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/07_feature_importance.png")
plt.close()
print("  ✓ Plot saved: 07_feature_importance")

# 5e. Decision boundary approx -- study_hours vs attendance
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
feat_idx  = [0, 1]   # study_hours, attendance
feat_names= ["Study Hours", "Attendance"]

for ax, name in zip(axes, names):
    use_scaled = name == "Logistic Regression"
    model      = results[name]["model"]

    X2_train = X_train_sc[:, feat_idx] if use_scaled else X_train.values[:, feat_idx]
    X2_test  = X_test_sc[:, feat_idx]  if use_scaled else X_test.values[:,  feat_idx]

    x_min, x_max = X2_train[:, 0].min()-1, X2_train[:, 0].max()+1
    y_min, y_max = X2_train[:, 1].min()-1, X2_train[:, 1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150),
                         np.linspace(y_min, y_max, 150))

    # build full feature array (zeros for the rest)
    grid = np.zeros((xx.ravel().shape[0], X_train.shape[1]))
    grid[:, feat_idx[0]] = xx.ravel()
    grid[:, feat_idx[1]] = yy.ravel()
    Z = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.25, cmap="RdYlGn")
    scatter = ax.scatter(X2_test[:, 0], X2_test[:, 1],
                         c=y_test, cmap="RdYlGn", edgecolors="k",
                         linewidths=0.4, s=30, alpha=0.8)
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.set_xlabel(feat_names[0])
    ax.set_ylabel(feat_names[1])

plt.suptitle("Decision Boundaries  (Study Hours vs Attendance)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/08_decision_boundaries.png")
plt.close()
print("  ✓ Plot saved: 08_decision_boundaries")

# 5f. Cross-validation score distribution
fig, ax = plt.subplots(figsize=(8, 5))
cv_data = []
for name, model in models.items():
    use_scaled = name == "Logistic Regression"
    Xtr = X_train_sc if use_scaled else X_train
    scores = cross_val_score(model, Xtr, y_train, cv=10, scoring="accuracy") * 100
    for s in scores:
        cv_data.append({"Model": name, "Accuracy": s})
cv_df = pd.DataFrame(cv_data)
sns.boxplot(x="Model", y="Accuracy", data=cv_df,
            palette=["#EF5350", "#42A5F5", "#66BB6A"], ax=ax)
ax.set_title("10-Fold Cross-Validation Accuracy", fontsize=14, fontweight="bold")
ax.set_ylabel("Accuracy (%)")
ax.tick_params(axis="x", labelsize=9)
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/09_cv_boxplot.png")
plt.close()
print("  ✓ Plot saved: 09_cv_boxplot")

# 5g. Prediction confidence histogram (best model)
fig, ax = plt.subplots(figsize=(8, 4))
probs_rf = results["Random Forest"]["probs"]
ax.hist(probs_rf[y_test == 0], bins=20, alpha=0.65, color="#EF5350", label="Actual Fail")
ax.hist(probs_rf[y_test == 1], bins=20, alpha=0.65, color="#42A5F5", label="Actual Pass")
ax.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Decision threshold")
ax.set_title("Random Forest — Prediction Confidence", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted Probability of Passing")
ax.set_ylabel("Count")
ax.legend()
plt.tight_layout()
fig.savefig(f"{PLOTS_DIR}/10_prediction_confidence.png")
plt.close()
print("  ✓ Plot saved: 10_prediction_confidence")


# ───────────────────────────────────────────
# 6. Pick best model & save report
# ───────────────────────────────────────────
print("\n" + "="*55)
print(" 6. SUMMARY & BEST MODEL")
print("="*55)

best_name = max(results, key=lambda n: results[n]["accuracy"])
best_acc  = results[best_name]["accuracy"]
print(f"\n  Best model  : {best_name}")
print(f"  Accuracy    : {best_acc*100:.2f}%")

report_text = ""
report_text += "PREDICTIVE MODELING PROJECT — MODEL REPORT\n"
report_text += "=" * 50 + "\n\n"
report_text += "Dataset : data/student_data.csv\n"
report_text += f"Samples : {len(df)}  (Train: {len(X_train)}, Test: {len(X_test)})\n"
report_text += f"Target  : passed (0 = Fail, 1 = Pass)\n\n"
report_text += "─" * 50 + "\n"
report_text += "MODEL RESULTS\n"
report_text += "─" * 50 + "\n\n"

for name in names:
    r = results[name]
    report_text += f"{name}\n"
    report_text += f"  Test Accuracy  : {r['accuracy']*100:.2f}%\n"
    report_text += f"  CV  Accuracy   : {r['cv_mean']*100:.2f}% ± {r['cv_std']*100:.2f}%\n"
    report_text += f"  ROC-AUC        : {roc_data[name][2]:.4f}\n"
    report_text += f"\n  Classification Report:\n"
    for line in r["report"].split("\n"):
        report_text += "    " + line + "\n"
    report_text += "\n"

report_text += "─" * 50 + "\n"
report_text += f"BEST MODEL  : {best_name}  ({best_acc*100:.2f}% accuracy)\n"
report_text += "─" * 50 + "\n\n"
report_text += "Feature Importance (Random Forest, top features):\n"
for feat, score in importances.sort_values(ascending=False).items():
    report_text += f"  {feat:<20} {score:.4f}\n"
report_text += "\nPlots saved in: outputs/plots/\n"
report_text += "Models saved in: models/\n"

with open(REPORT_PATH, "w") as f:
    f.write(report_text)

print(f"\n  Report saved → {REPORT_PATH}")
print("\n" + "="*55)
print("  ALL DONE.  Check outputs/ and models/ folders.")
print("="*55 + "\n")
