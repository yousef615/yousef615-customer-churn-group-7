"""
03_evaluation.py - Criterion 3: Model Evaluation & Comparison

Run after 02_models.py (from the project folder):
    python 03_evaluation.py
"""
import shutil

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

MODELS_DIR = "outputs_models"
OUT = "evaluation"
NAMES = ["Logistic Regression", "Decision Tree",
         "Random Forest", "Gradient Boosting"]


def file_name(name):
    return f"{MODELS_DIR}/{name.replace(' ', '_').lower()}.joblib"


import os
os.makedirs(OUT, exist_ok=True)

# 1. Choose the best model BEFORE using the test set: highest mean CV F1.

cv = pd.read_csv(f"{MODELS_DIR}/cv_summary.csv", index_col="Model",
                 encoding="utf-8")
cv_f1 = cv["CV F1"].str.split().str[0].astype(float)
best_name = cv_f1.idxmax()
print("Selected by cross-validation F1:", best_name)

# 2. Load the same test set that 02_models.py saved
*_, X_test, _, _, y_test = joblib.load(f"{MODELS_DIR}/splits.joblib")

# 3. Evaluate every tuned model on the test set
rows = []
fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
fig_cm, axes = plt.subplots(2, 2, figsize=(9, 8))

for name, ax in zip(NAMES, axes.ravel()):
    model = joblib.load(file_name(name))
    pred = model.predict(X_test)               # class: 0 or 1
    proba = model.predict_proba(X_test)[:, 1]  # probability of churn

    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),  # uses probabilities
    })

    RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax_roc)
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["No churn", "Churn"],
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name)

# 4. Save the table and charts
table = pd.DataFrame(rows).set_index("Model").round(3)
table.to_csv(f"{OUT}/test_metrics.csv")
print("\n=== TEST SET RESULTS ===")
print(table)

ax_roc.plot([0, 1], [0, 1], "k--", label="Random guess")
ax_roc.set_title("ROC curves (test set)")
ax_roc.legend(loc="lower right")
fig_roc.tight_layout()
fig_roc.savefig(f"{OUT}/roc_curves.png", dpi=150)

fig_cm.tight_layout()
fig_cm.savefig(f"{OUT}/confusion_matrices.png", dpi=150)

table.plot.bar(figsize=(10, 5), rot=0, ylim=(0, 1),
               title="Model comparison (test set)")
plt.legend(loc="lower center", ncol=5)
plt.tight_layout()
plt.savefig(f"{OUT}/metrics_comparison.png", dpi=150)

# 5. Copy the selected model for the web application
shutil.copy(file_name(best_name), f"{OUT}/best_model.joblib")
print(f"\nSaved results and best_model.joblib ({best_name}) to ./{OUT}")
