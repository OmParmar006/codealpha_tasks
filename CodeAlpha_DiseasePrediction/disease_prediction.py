# ============================================================
# CodeAlpha Machine Learning Internship - Task 4
# Project  : Disease Prediction from Medical Data
# Dataset  : Heart Disease - UCI ML Repository
# Models   : Logistic Regression, Random Forest,
#            SVM, XGBoost
# Author   : [Your Full Name]
# Date     : May 2026
# GitHub   : github.com/[yourname]/CodeAlpha_DiseasePrediction
# ============================================================


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ----------------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------------

print("=" * 55)
print(" CodeAlpha - Disease Prediction from Medical Data")
print("=" * 55)

print("\n[1/7] Loading Heart Disease dataset...")

# loads directly from UCI repository - no manual download needed
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(url, names=columns, na_values="?")

print(f"    Rows    : {df.shape[0]}")
print(f"    Columns : {df.shape[1]}")

# convert target to binary (0 = no disease, 1 = disease)
df["target"] = (df["target"] > 0).astype(int)

print(f"\n    Target distribution:")
print(f"      No Disease (0) : {sum(df['target'] == 0)}")
print(f"      Disease    (1) : {sum(df['target'] == 1)}")


# ----------------------------------------------------------
# 2. EDA
# ----------------------------------------------------------

print("\n[2/7] Exploratory Data Analysis...")

print("\n    Dataset Info:")
print(df.info())

print("\n    Missing values:")
print(df.isnull().sum())

print("\n    Basic statistics:")
print(df.describe().round(2).to_string())

# target distribution
plt.figure(figsize=(5, 4))
df["target"].value_counts().plot(
    kind="bar",
    color=["steelblue", "salmon"],
    edgecolor="black"
)
plt.title("Heart Disease Distribution")
plt.xlabel("0 = No Disease   |   1 = Disease")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=150)
plt.close()
print("    Saved: target_distribution.png")

# correlation heatmap
plt.figure(figsize=(11, 8))
sns.heatmap(
    df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.3
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()
print("    Saved: correlation_heatmap.png")

# feature distributions by target
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
features_to_plot = ["age", "trestbps", "chol", "thalach",
                    "oldpeak", "cp", "ca", "thal"]

for ax, feature in zip(axes.flatten(), features_to_plot):
    df.groupby("target")[feature].plot(kind="kde", ax=ax, legend=True)
    ax.set_title(f"{feature} by Target")
    ax.set_xlabel(feature)
    ax.legend(["No Disease", "Disease"])

plt.suptitle("Feature Distributions by Disease Status", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=150)
plt.close()
print("    Saved: feature_distributions.png")


# ----------------------------------------------------------
# 3. Handle Missing Values
# ----------------------------------------------------------

print("\n[3/7] Handling missing values...")

df.fillna(df.median(numeric_only=True), inplace=True)

print(f"    Missing values after fix: {df.isnull().sum().sum()}")


# ----------------------------------------------------------
# 4. Feature Engineering
# ----------------------------------------------------------

print("\n[4/7] Feature engineering...")

# age group
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 40, 55, 70, 100],
    labels=["young", "middle", "senior", "elderly"]
).astype(str)
df["age_group"] = df["age_group"].map(
    {"young": 0, "middle": 1, "senior": 2, "elderly": 3}
)

# high cholesterol flag
df["high_chol"] = (df["chol"] > 240).astype(int)

# high blood pressure flag
df["high_bp"] = (df["trestbps"] > 130).astype(int)

print("    Added: age_group, high_chol, high_bp")


# ----------------------------------------------------------
# 5. Prepare Features and Target
# ----------------------------------------------------------

print("\n[5/7] Preparing features and target...")

X = df.drop("target", axis=1)
y = df["target"]

print(f"    Features shape : {X.shape}")
print(f"    Target shape   : {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"    Train samples  : {X_train.shape[0]}")
print(f"    Test  samples  : {X_test.shape[0]}")


# ----------------------------------------------------------
# 6. Train and Evaluate Models
# ----------------------------------------------------------

print("\n[6/7] Training models...\n")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM"                : SVC(probability=True, random_state=42),
    "XGBoost"            : XGBClassifier(n_estimators=200, random_state=42,
                                          eval_metric="logloss", verbosity=0)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    # 5-fold cross validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

    results[name] = {
        "model"    : model,
        "y_pred"   : y_pred,
        "y_prob"   : y_prob,
        "auc"      : auc,
        "report"   : report,
        "cv_mean"  : cv_scores.mean(),
        "cv_std"   : cv_scores.std()
    }

    print(f"  {name}")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))
    print(f"  ROC-AUC       : {auc:.4f}")
    print(f"  CV ROC-AUC    : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n")

# model comparison table
print("  Model Comparison Summary:")
summary = pd.DataFrame({
    name: {
        "Precision (Disease)": v["report"]["1"]["precision"],
        "Recall (Disease)"   : v["report"]["1"]["recall"],
        "F1-Score (Disease)" : v["report"]["1"]["f1-score"],
        "ROC-AUC"            : v["auc"],
        "CV ROC-AUC"         : v["cv_mean"]
    }
    for name, v in results.items()
}).T.round(4)
print(summary.to_string())
print()


# ----------------------------------------------------------
# 7. Plots
# ----------------------------------------------------------

print("[7/7] Saving plots...\n")

# ROC curve
plt.figure(figsize=(8, 6))
for name, v in results.items():
    fpr, tpr, _ = roc_curve(y_test, v["y_prob"])
    plt.plot(fpr, tpr, lw=2, label=f"{name}  (AUC = {v['auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - All Models")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()
print("    Saved: roc_curve.png")

# confusion matrices
fig, axes = plt.subplots(1, 4, figsize=(20, 4))
for ax, (name, v) in zip(axes, results.items()):
    cm   = confusion_matrix(y_test, v["y_pred"])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease", "Disease"]
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.suptitle("Confusion Matrices - All Models", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()
print("    Saved: confusion_matrices.png")

# feature importance (Random Forest)
rf_model    = results["Random Forest"]["model"]
feature_names = df.drop("target", axis=1).columns
importances = pd.Series(rf_model.feature_importances_, index=feature_names)
top_features = importances.sort_values(ascending=True)

plt.figure(figsize=(8, 6))
top_features.plot(kind="barh", color="steelblue", edgecolor="black")
plt.title("Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("    Saved: feature_importance.png")

# save best model (XGBoost usually wins)
best_model_name = max(results, key=lambda n: results[n]["auc"])
best_model      = results[best_model_name]["model"]

joblib.dump(best_model, "disease_prediction_model.pkl")
joblib.dump(scaler,     "scaler.pkl")
print(f"    Saved: disease_prediction_model.pkl  ({best_model_name})")
print(f"    Saved: scaler.pkl")


# ----------------------------------------------------------
# Sample Prediction
# ----------------------------------------------------------

print("\n--- Sample Prediction Demo ---")

# feature names for display
feature_cols = df.drop("target", axis=1).columns.tolist()

sample_raw    = pd.DataFrame([X_test[0]], columns=feature_cols)
sample_scaled = scaler.transform(sample_raw) if hasattr(scaler, "mean_") else X_test[[0]]

prediction  = best_model.predict(X_test[[0]])[0]
probability = best_model.predict_proba(X_test[[0]])[0][1]

print(f"  Model used          : {best_model_name}")
print(f"  Actual label        : {y_test.iloc[0]}")
print(f"  Predicted label     : {prediction}")
print(f"  Disease probability : {probability:.4f}")
print(f"  Result : {'⚠️  Patient likely has HEART DISEASE' if prediction == 1 else '✅ Patient likely has NO heart disease'}")

print("\n" + "=" * 55)
print(" Task 4 completed successfully.")
print("=" * 55)