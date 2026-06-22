import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")


# ----------------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------------

print("=" * 55)
print(" CodeAlpha - Credit Scoring Model")
print("=" * 55)

print("\n[1/8] Loading dataset...")

df = pd.read_csv("dataset/UCI_Credit_Card.csv")

if "default payment next month" in df.columns:
    df.rename(columns={"default payment next month": "default"}, inplace=True)
elif "default.payment.next.month" in df.columns:
    df.rename(columns={"default.payment.next.month": "default"}, inplace=True)

print(f"    Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"    Target column: 'default'")


# ----------------------------------------------------------
# 2. Basic EDA
# ----------------------------------------------------------

print("\n[2/8] Exploratory Data Analysis...")

print("\n    Missing values per column:")
print(df.isnull().sum().to_string())

print("\n    Target distribution:")
print(df["default"].value_counts().to_string())
print(f"    Default rate: {df['default'].mean() * 100:.2f}%")

# target distribution plot
plt.figure(figsize=(5, 4))
df["default"].value_counts().plot(
    kind="bar",
    color=["steelblue", "salmon"],
    edgecolor="black"
)
plt.title("Default vs Non-Default Customers")
plt.xlabel("0 = No Default   |   1 = Default")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=150)
plt.close()
print("    Saved: target_distribution.png")

# correlation heatmap
plt.figure(figsize=(13, 9))
sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    center=0,
    linewidths=0.3,
    annot=False
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()
print("    Saved: correlation_heatmap.png")


# ----------------------------------------------------------
# 3. Handle Missing Values (before feature engineering)
# ----------------------------------------------------------

print("\n[3/8] Handling missing values...")

# fill numeric columns with their median
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "default"]

df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

print(f"    Missing values after fix: {df.isnull().sum().sum()}")


# ----------------------------------------------------------
# 4. Feature Engineering
# ----------------------------------------------------------

print("\n[4/8] Feature engineering...")

df["AVG_PAY_AMT"] = df[
    ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
     "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
].mean(axis=1)

df["AVG_BILL_AMT"] = df[
    ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
     "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
].mean(axis=1)

df["PAY_BILL_RATIO"] = df["AVG_PAY_AMT"] / (df["AVG_BILL_AMT"] + 1)

df["AVG_PAY_STATUS"] = df[
    ["PAY_0", "PAY_2", "PAY_3",
     "PAY_4", "PAY_5", "PAY_6"]
].mean(axis=1)

print("    Added: AVG_PAY_AMT, AVG_BILL_AMT, PAY_BILL_RATIO, AVG_PAY_STATUS")


# ----------------------------------------------------------
# 5. Prepare Features and Target
# ----------------------------------------------------------

print("\n[5/8] Preparing features and target...")

X = df.drop("default", axis=1)
y = df["default"]

print(f"    Features shape: {X.shape}")
print(f"    Target shape  : {y.shape}")


# ----------------------------------------------------------
# 6. Train / Test Split + SMOTE
# ----------------------------------------------------------

print("\n[6/8] Splitting data and applying SMOTE...")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# impute any remaining NaNs just before SMOTE
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train_raw)
X_test_imp  = imputer.transform(X_test_raw)

# fix class imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_imp, y_train)

print(f"    Before SMOTE -> Class 0: {sum(y_train == 0)}, Class 1: {sum(y_train == 1)}")
print(f"    After  SMOTE -> Class 0: {sum(y_train_res == 0)}, Class 1: {sum(y_train_res == 1)}")

# scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_res)
X_test  = scaler.transform(X_test_imp)


# ----------------------------------------------------------
# 7. Train Models and Evaluate
# ----------------------------------------------------------

print("\n[7/8] Training models...\n")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train_res)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    results[name] = {
        "model" : model,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "auc"   : auc,
        "report": report
    }

    print(f"  {name}")
    print(classification_report(y_test, y_pred))
    print(f"  ROC-AUC: {auc:.4f}\n")

# model comparison table
print("  Model Comparison Summary:")
summary = pd.DataFrame({
    name: {
        "Precision (Default)": v["report"]["1"]["precision"],
        "Recall (Default)"   : v["report"]["1"]["recall"],
        "F1-Score (Default)" : v["report"]["1"]["f1-score"],
        "ROC-AUC"            : v["auc"]
    }
    for name, v in results.items()
}).T.round(4)
print(summary.to_string())
print()


# ----------------------------------------------------------
# 8. Plots + Save Model
# ----------------------------------------------------------

print("[8/8] Saving plots and model...\n")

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
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, v) in zip(axes, results.items()):
    cm   = confusion_matrix(y_test, v["y_pred"])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Default", "Default"]
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()
print("    Saved: confusion_matrices.png")

# feature importance
rf_model    = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top15       = importances.sort_values(ascending=True).tail(15)

plt.figure(figsize=(8, 6))
top15.plot(kind="barh", color="steelblue", edgecolor="black")
plt.title("Top 15 Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("    Saved: feature_importance.png")

# save model
joblib.dump(rf_model, "credit_scoring_model.pkl")
joblib.dump(scaler,   "scaler.pkl")
joblib.dump(imputer,  "imputer.pkl")
print("    Saved: credit_scoring_model.pkl, scaler.pkl, imputer.pkl")


# ----------------------------------------------------------
# Sample Prediction
# ----------------------------------------------------------

print("\n--- Sample Prediction Demo ---")

sample        = X_test_raw.iloc[[0]]
sample_imp    = imputer.transform(sample)
sample_scaled = scaler.transform(sample_imp)
prediction    = rf_model.predict(sample_scaled)[0]
probability   = rf_model.predict_proba(sample_scaled)[0][1]

print(f"  Actual label        : {y_test.iloc[0]}")
print(f"  Predicted label     : {prediction}")
print(f"  Default probability : {probability:.4f}")
print(f"  Result : {'Customer is likely to DEFAULT' if prediction == 1 else 'Customer is NOT likely to default'}")

print("\n" + "=" * 55)
print(" Task 1 completed successfully.")
print("=" * 55)