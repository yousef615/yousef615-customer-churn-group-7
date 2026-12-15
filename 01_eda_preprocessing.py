import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("images", exist_ok=True)

# قراءة ملف تسرب العملاء ومن ثم العمل عليه
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
# طباعة عدد الحقول والأعمدة الموجودة في الملف
print("--- Data dimensions ---")
print(f"Number of rows: {df.shape[0]} | Number of columns: {df.shape[1]}")
print("\n---  Coloumns names ---")
print(df.columns.tolist())

#  حذف الحقول الفارغة في عمود TotalCharges وحساب عددها
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\n--- Number of missing values in TotalCharges before processing: ---")
print(df["TotalCharges"].isnull().sum())

# تغيير قيمة الحقول الفارغة الى صفر 
df["TotalCharges"] = df["TotalCharges"].fillna(0)

#  حذف عمود customerID
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# 4. رسم توزيع الفئة الهدف (Churn) وحفظ الصورة
plt.figure(figsize=(6, 4))
ax = sns.countplot(data=df, x="Churn", palette="viridis")
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
for p in ax.patches:
    height = p.get_height()
    pct = 100 * height / len(df)
    ax.annotate(f"{int(height)} ({pct:.1f}%)",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center", va="bottom")
plt.tight_layout()
plt.savefig("images/churn_distribution.png", dpi=150)
plt.close()

# 5. رسم خريطة الارتباط للمتغيرات الرقمية وحفظها
df["Churn_binary"] = df["Churn"].map({"Yes": 1, "No": 0})
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

plt.figure(figsize=(6, 5))
corr = df[num_cols + ["Churn_binary"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=150)
plt.close()

# 6. حفظ نسخة نظيفة من البيانات
os.makedirs("data", exist_ok=True)
df.drop(columns=["Churn_binary"]).to_csv("data/telco_churn_cleaned.csv", index=False)

print("\n✅Done! The images have been saved to the images/ folder, and the cleaned data to the /data folder.")

# ---------------------------------------------------------
# 7. إكمال رسومات EDA: Histograms و Boxplots للخصائص الرقمية
# ---------------------------------------------------------
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(num_cols):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=axes[i], bins=30)
    axes[i].set_title(f"{col} Histogram by Churn")
plt.tight_layout()
plt.savefig("images/numerical_histograms.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(num_cols):
    sns.boxplot(data=df, x="Churn", y=col, ax=axes[i])
    axes[i].set_title(f"{col} Boxplot by Churn")
plt.tight_layout()
plt.savefig("images/numerical_boxplots.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 8. تقسيم البيانات طبقياً (70% Train / 15% Val / 15% Test)
# ---------------------------------------------------------
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

X = df.drop(columns=["Churn", "Churn_binary"])
y = df["Churn_binary"]

# عزل 15% للاختبار النهائي (Test Set)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)

# تقسيم الـ 85% المتبقية إلى 70% تدريب و15% تحقق من الإجمالي
val_ratio = 0.15 / 0.85
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=42
)

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_cols,
        ),
    ]
)

# تطبيق fit على بيانات التدريب فقط لتفادي تسريب البيانات
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)
X_test_proc = preprocessor.transform(X_test)

print("\n---Summary of Segmentation and Processing---")
print(f"Train: {X_train_proc.shape} | Val: {X_val_proc.shape} | Test: {X_test_proc.shape}")
