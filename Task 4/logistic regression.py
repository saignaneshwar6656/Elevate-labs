# BREAST CANCER CLASSIFICATION USING LOGISTIC REGRESSION
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

# Setup output directory and load dataset
os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("data.csv")
print("FIRST FIVE ROWS\n", df.head())
print("\nDATASET SHAPE:", df.shape)
df.info()
print("\nMISSING VALUES:\n", df.isnull().sum())
print("\nDIAGNOSIS DISTRIBUTION:\n", df["diagnosis"].value_counts())
print("\nDUPLICATE RECORDS:", df.duplicated().sum())

# Clean data and encode target (Benign: 0, Malignant: 1)
df = df.drop(columns=["id", "Unnamed: 32"]).drop_duplicates().copy()
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"B": 0, "M": 1})
print("\nFEATURE SHAPE:", X.shape)
print("\nTARGET DISTRIBUTION:\n", y.value_counts())

# Stratified split: 64% train, 16% validation, 20% test
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
)
print(f"\nRECORDS -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# Standardize features and train Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])
model.fit(X_train, y_train)
print("\nLOGISTIC REGRESSION MODEL TRAINED SUCCESSFULLY")

# Generate class-1 (Malignant) prediction probabilities
validation_probabilities = model.predict_proba(X_val)[:, 1]
test_probabilities = model.predict_proba(X_test)[:, 1]

# Tune classification threshold on validation set to maximize F1-score
thresholds = np.arange(0.10, 0.91, 0.01)
threshold_results = []
for threshold in thresholds:
    val_preds = (validation_probabilities >= threshold).astype(int)
    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(y_val, val_preds, zero_division=0),
        "Recall": recall_score(y_val, val_preds, zero_division=0),
        "F1 Score": f1_score(y_val, val_preds, zero_division=0)
    })
threshold_df = pd.DataFrame(threshold_results)
best_threshold = threshold_df.loc[threshold_df["F1 Score"].idxmax(), "Threshold"]
print("\nBEST THRESHOLD:", best_threshold)

# Apply optimal threshold to test set and evaluate performance
default_predictions = (test_probabilities >= 0.50).astype(int)
final_predictions = (test_probabilities >= best_threshold).astype(int)
accuracy = accuracy_score(y_test, final_predictions)
precision = precision_score(y_test, final_predictions, zero_division=0)
recall = recall_score(y_test, final_predictions, zero_division=0)
f1 = f1_score(y_test, final_predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, test_probabilities)
print(f"\nRESULTS -> Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")
print("\nCLASSIFICATION REPORT:\n", classification_report(y_test, final_predictions, target_names=["Benign", "Malignant"]))

# Plot and save Confusion Matrix
cm = confusion_matrix(y_test, final_predictions)
print("\nCONFUSION MATRIX:\n", cm)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# Plot and save ROC Curve
fpr, tpr, roc_thresholds = roc_curve(y_test, test_probabilities)
plt.figure(figsize=(8, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("Receiver Operating Characteristic Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/roc_curve.png")
plt.close()

# Plot and save reference Sigmoid curve
z = np.linspace(-10, 10, 200)
sigmoid = 1 / (1 + np.exp(-z))
plt.figure(figsize=(8, 5))
plt.plot(z, sigmoid)
plt.axhline(0.5, linestyle="--")
plt.axvline(0, linestyle="--")
plt.title("Sigmoid Function")
plt.xlabel("Input Value (z)")
plt.ylabel("Probability")
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/sigmoid_curve.png")
plt.close()

# Plot and save Precision/Recall/F1 across thresholds
plt.figure(figsize=(8, 5))
plt.plot(threshold_df["Threshold"], threshold_df["Precision"], label="Precision")
plt.plot(threshold_df["Threshold"], threshold_df["Recall"], label="Recall")
plt.plot(threshold_df["Threshold"], threshold_df["F1 Score"], label="F1 Score")
plt.axvline(best_threshold, linestyle="--", label=f"Best Threshold = {best_threshold:.2f}")
plt.title("Performance at Different Thresholds")
plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/threshold_comparison.png")
plt.close()

# Export metrics, predictions, and threshold tuning logs to CSV
metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "Best Threshold"],
    "Value": [accuracy, precision, recall, f1, roc_auc, best_threshold]
})
metrics.to_csv("outputs/model_metrics.csv", index=False)
predictions_df = pd.DataFrame({
    "Actual Diagnosis": y_test.map({0: "Benign", 1: "Malignant"}).values,
    "Predicted Diagnosis": pd.Series(final_predictions, index=y_test.index).map({0: "Benign", 1: "Malignant"}).values,
    "Malignant Probability": test_probabilities,
    "Predicted Class": final_predictions
})
predictions_df.to_csv("outputs/predictions.csv", index=False)
threshold_df.to_csv("outputs/threshold_results.csv", index=False)
