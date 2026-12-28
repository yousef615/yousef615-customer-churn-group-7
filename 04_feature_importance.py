"""
04_feature_importance.py - which features influence the selected model most?
Run after 02_models.py:  python 04_feature_importance.py
"""
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd

model = joblib.load("outputs_models/logistic_regression.joblib")
names = model.named_steps["prep"].get_feature_names_out()
coefs = model.named_steps["clf"].coef_[0]

# Positive coefficient = pushes towards churn, negative = towards staying
weights = pd.Series(coefs, index=[n.split("__", 1)[1] for n in names])
top = weights.loc[weights.abs().sort_values().tail(10).index]
print(top.iloc[::-1].round(3))

os.makedirs("evaluation", exist_ok=True)
plt.figure(figsize=(9, 6))
plt.barh(top.index, top.values,
         color=["tab:red" if v > 0 else "tab:blue" for v in top.values])
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Logistic Regression: 10 largest coefficients\n"
          "red = higher churn risk, blue = lower churn risk")
plt.xlabel("Coefficient")
plt.tight_layout()
plt.savefig("evaluation/feature_importance.png", dpi=150)
