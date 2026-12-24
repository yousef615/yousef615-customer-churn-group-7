"""
02_models.py  -  Criterion 2: ML Model Implementation 

Continues directly from 01_eda_preprocessing.py (same cleaning, same split,
same preprocessing) and adds:
  * 4 classical algorithms: Logistic Regression, Decision Tree,
    Random Forest, Gradient Boosting
  * SMOTE for class imbalance (training folds only -> no data leakage)
  * GridSearchCV with 5-fold stratified cross-validation for every model
  * Best hyper-parameters + cross-validation scores for every model

Run (from the project folder):
    pip install pandas numpy scikit-learn imbalanced-learn joblib
    python 02_models.py
"""
import glob
import inspect
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUT = "outputs_models"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load + clean  (identical to 01_eda_preprocessing.py)
# ---------------------------------------------------------------
csv_files = glob.glob("WA_Fn-UseC_-Telco-Customer-Churn.csv") or \
            glob.glob("**/WA_Fn-UseC_-Telco-Customer-Churn.csv", recursive=True)
if not csv_files:
    raise FileNotFoundError("Put WA_Fn-UseC_-Telco-Customer-Churn.csv next to this file.")
df = pd.read_csv(csv_files[0])

# blank TotalCharges = customers with tenure 0 -> 0 (same decision as the EDA step)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])
df["Churn_binary"] = df["Churn"].map({"Yes": 1, "No": 0})

X = df.drop(columns=["Churn", "Churn_binary"])
y = df["Churn_binary"]
print("Data:", X.shape, "| churn rate: %.1f%%" % (y.mean() * 100))

# ---------------------------------------------------------------
# 2. Stratified split 70 / 15 / 15  (identical to the EDA step,
#    same random_state -> exactly the same rows in each set)
# ---------------------------------------------------------------
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
val_ratio = 0.15 / 0.85
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=RANDOM_STATE)
print(f"Train={len(X_train)}  Val={len(X_val)}  Test={len(X_test)}")
print("Churn rate train/val/test: %.3f / %.3f / %.3f"
      % (y_train.mean(), y_val.mean(), y_test.mean()))

# ---------------------------------------------------------------
# 3. Preprocessing (same ColumnTransformer as the EDA step)
# ---------------------------------------------------------------
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
])


def make_pipeline(classifier):
    """preprocessing -> SMOTE -> classifier.
    Inside GridSearchCV each fold fits the scaler/encoder/SMOTE on its own
    training part only, so the validation fold is never leaked."""
    return ImbPipeline([
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", classifier),
    ])


# ---------------------------------------------------------------
# 4. Algorithms and hyper-parameter grids
# ---------------------------------------------------------------
# Logistic Regression: scikit-learn 1.10 removed `penalty` and `C`.
# The regularisation strength is now `alpha` (= 1 / C) and the penalty type is
# chosen with `l1_ratio` (0 = L2, 1 = L1). Same search space, version-aware grid.
if "penalty" in inspect.signature(LogisticRegression.__init__).parameters:
    # scikit-learn < 1.10
    LR_GRID = {"clf__C": [0.01, 0.1, 1, 10],
               "clf__penalty": ["l1", "l2"],
               "clf__solver": ["liblinear"]}
else:
    # scikit-learn >= 1.10   (alpha 100, 10, 1, 0.1  <->  C 0.01, 0.1, 1, 10)
    LR_GRID = {"clf__alpha": [0.1, 1, 10, 100],
               "clf__l1_ratio": [0, 1]}

MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        LR_GRID),

    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"clf__max_depth": [3, 5, 7, 10, None],
         "clf__min_samples_split": [2, 10, 30],
         "clf__criterion": ["gini", "entropy"]}),

    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {"clf__n_estimators": [100, 200],
         "clf__max_depth": [8, 12, None],
         "clf__max_features": ["sqrt", "log2"]}),

    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200],
         "clf__learning_rate": [0.05, 0.1],
         "clf__max_depth": [2, 3]}),
}

# ---------------------------------------------------------------
# 5. GridSearchCV (5-fold stratified) for every model
#    scoring = F1 because only ~26% of customers churn
# ---------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, best_params = [], {}

for name, (clf, grid) in MODELS.items():
    n_combos = int(np.prod([len(v) for v in grid.values()]))
    print(f"\n=== {name} === ({n_combos} combinations x 5 folds = {n_combos * 5} fits)")

    t0 = time.time()
    gs = GridSearchCV(make_pipeline(clf), grid, cv=cv, scoring="f1",
                      n_jobs=-1, refit=True, return_train_score=True)
    gs.fit(X_train, y_train)
    elapsed = time.time() - t0

    best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    print("Best params :", best_params[name])
    print("Best CV F1  : %.4f   (%.0f s)" % (gs.best_score_, elapsed))

    # 5-fold CV of the tuned model, several metrics (mean +- std)
    cvres = cross_validate(
        gs.best_estimator_, X_train, y_train, cv=cv, n_jobs=-1,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])

    # overfitting check: train F1 minus CV F1 of the best configuration
    gap = gs.cv_results_["mean_train_score"][gs.best_index_] - gs.best_score_

    # validation set (never used for tuning)
    pred_val = gs.best_estimator_.predict(X_val)
    proba_val = gs.best_estimator_.predict_proba(X_val)[:, 1]

    def ms(key):
        return f"{cvres['test_' + key].mean():.3f} ± {cvres['test_' + key].std():.3f}"

    rows.append({
        "Model": name,
        "CV Accuracy": ms("accuracy"), "CV Precision": ms("precision"),
        "CV Recall": ms("recall"), "CV F1": ms("f1"), "CV ROC-AUC": ms("roc_auc"),
        "Train-CV F1 gap": round(gap, 3),
        "Val F1": round(f1_score(y_val, pred_val), 3),
        "Val ROC-AUC": round(roc_auc_score(y_val, proba_val), 3),
        "Tuning time (s)": round(elapsed),
    })

    fname = name.replace(" ", "_").lower()
    joblib.dump(gs.best_estimator_, f"{OUT}/{fname}.joblib")
    pd.DataFrame(gs.cv_results_).to_csv(f"{OUT}/gridsearch_{fname}.csv", index=False)

# ---------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------
summary = pd.DataFrame(rows).set_index("Model")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print("\n============ CROSS-VALIDATION SUMMARY (training set, 5-fold) ============")
print(summary)

summary.to_csv(f"{OUT}/cv_summary.csv")
with open(f"{OUT}/best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=str)
joblib.dump((X_train, X_val, X_test, y_train, y_val, y_test), f"{OUT}/splits.joblib")
print(f"\nSaved models, splits, cv_summary.csv and best_params.json to ./{OUT}")
