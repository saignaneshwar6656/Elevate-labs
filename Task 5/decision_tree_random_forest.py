
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

os.makedirs("outputs", exist_ok=True)

# STEP 1: LOAD AND EXPLORE DATASET
df = pd.read_csv("heart.csv")
print("FIRST FIVE ROWS")
print(df.head())
print("\nDATASET SHAPE")
print(df.shape)
print("\nDATASET INFORMATION")
df.info()
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())
print("\nTARGET DISTRIBUTION")
print(df["target"].value_counts())

# STEP 2: DATA CLEANING
df = df.drop_duplicates().copy()
print("\nDATASET SHAPE AFTER CLEANING")
print(df.shape)
print("\nDUPLICATES AFTER CLEANING")
print(df.duplicated().sum())
df.to_csv("outputs/cleaned_heart.csv", index=False)

# STEP 3: FEATURE SELECTION AND ENCODING
X = df.drop(columns=["target"])
y = df["target"]
categorical_columns = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
X = pd.get_dummies(X, columns=categorical_columns, dtype=int)
print("\nFEATURES AFTER ENCODING")
print(X.head())
print("\nTOTAL FEATURES")
print(X.shape[1])

# STEP 4: TRAIN AND TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

# STEP 5: DECISION TREE BASELINE MODEL
decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)
tree_train_predictions = decision_tree.predict(X_train)
tree_test_predictions = decision_tree.predict(X_test)
tree_train_accuracy = accuracy_score(y_train, tree_train_predictions)
tree_test_accuracy = accuracy_score(y_test, tree_test_predictions)
print("\nDECISION TREE BASELINE RESULTS")
print("Training Accuracy:", tree_train_accuracy)
print("Testing Accuracy:", tree_test_accuracy)

# STEP 6: CONTROL OVERFITTING USING TREE DEPTH
depth_parameters = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), depth_parameters, cv=5, scoring="accuracy", n_jobs=-1)
grid_search.fit(X_train, y_train)
best_tree = grid_search.best_estimator_
print("\nBEST DECISION TREE PARAMETERS")
print(grid_search.best_params_)
print("\nBEST DECISION TREE CROSS-VALIDATION ACCURACY")
print(grid_search.best_score_)

# STEP 7: VISUALIZE DECISION TREE
plt.figure(figsize=(24, 12))
plot_tree(best_tree, feature_names=X.columns, class_names=["No Disease", "Disease"], filled=True, rounded=True, fontsize=7)
plt.title("Optimized Decision Tree")
plt.tight_layout()
plt.savefig("outputs/decision_tree.png", dpi=300)
plt.close()

# STEP 8: TRAIN RANDOM FOREST
random_forest = RandomForestClassifier(n_estimators=200, random_state=42, max_features="sqrt", n_jobs=-1)
random_forest.fit(X_train, y_train)
forest_train_predictions = random_forest.predict(X_train)
forest_test_predictions = random_forest.predict(X_test)
forest_train_accuracy = accuracy_score(y_train, forest_train_predictions)
forest_test_accuracy = accuracy_score(y_test, forest_test_predictions)
print("\nRANDOM FOREST RESULTS")
print("Training Accuracy:", forest_train_accuracy)
print("Testing Accuracy:", forest_test_accuracy)

# STEP 9: CROSS-VALIDATION
tree_cv_scores = cross_val_score(best_tree, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
forest_cv_scores = cross_val_score(random_forest, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
print("\nDECISION TREE CROSS-VALIDATION SCORES")
print(tree_cv_scores)
print("Decision Tree Mean CV Accuracy:", tree_cv_scores.mean())
print("\nRANDOM FOREST CROSS-VALIDATION SCORES")
print(forest_cv_scores)
print("Random Forest Mean CV Accuracy:", forest_cv_scores.mean())

# STEP 10: FINAL MODEL EVALUATION
tree_test_predictions = best_tree.predict(X_test)
forest_test_predictions = random_forest.predict(X_test)
tree_accuracy = accuracy_score(y_test, tree_test_predictions)
forest_accuracy = accuracy_score(y_test, forest_test_predictions)
print("\nOPTIMIZED DECISION TREE CLASSIFICATION REPORT")
print(classification_report(y_test, tree_test_predictions, target_names=["No Disease", "Disease"], zero_division=0))
print("\nRANDOM FOREST CLASSIFICATION REPORT")
print(classification_report(y_test, forest_test_predictions, target_names=["No Disease", "Disease"], zero_division=0))

# STEP 11: CONFUSION MATRICES
tree_cm = confusion_matrix(y_test, tree_test_predictions)
forest_cm = confusion_matrix(y_test, forest_test_predictions)
plt.figure(figsize=(7, 5))
sns.heatmap(tree_cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Disease", "Disease"], yticklabels=["No Disease", "Disease"])
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_tree.png")
plt.close()
plt.figure(figsize=(7, 5))
sns.heatmap(forest_cm, annot=True, fmt="d", cmap="Greens", xticklabels=["No Disease", "Disease"], yticklabels=["No Disease", "Disease"])
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_forest.png")
plt.close()

# STEP 12: FEATURE IMPORTANCE
importance = pd.DataFrame({"Feature": X.columns, "Importance": random_forest.feature_importances_})
importance = importance.sort_values(by="Importance", ascending=False)
print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10))
plt.figure(figsize=(10, 7))
sns.barplot(data=importance.head(10), x="Importance", y="Feature")
plt.title("Top 10 Random Forest Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()
importance.to_csv("outputs/feature_importance.csv", index=False)

# STEP 13: MODEL ACCURACY COMPARISON
model_comparison = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Training Accuracy": [accuracy_score(y_train, best_tree.predict(X_train)), forest_train_accuracy],
    "Testing Accuracy": [tree_accuracy, forest_accuracy],
    "Mean CV Accuracy": [tree_cv_scores.mean(), forest_cv_scores.mean()]
})
print("\nMODEL COMPARISON")
print(model_comparison)
plt.figure(figsize=(9, 5))
model_comparison.set_index("Model")[["Training Accuracy", "Testing Accuracy", "Mean CV Accuracy"]].plot(kind="bar", figsize=(9, 5))
plt.title("Decision Tree vs Random Forest")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.savefig("outputs/model_comparison.png")
plt.close()

# STEP 14: SAVE FINAL RESULTS
model_comparison.to_csv("outputs/model_metrics.csv", index=False)
cv_results = pd.DataFrame({
    "Fold": range(1, 6),
    "Decision Tree": tree_cv_scores,
    "Random Forest": forest_cv_scores
})
cv_results.to_csv("outputs/cross_validation_scores.csv", index=False)

