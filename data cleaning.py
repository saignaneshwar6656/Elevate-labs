
# STEP 1: DATASET EXPLORATION
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler

df = pd.read_csv("Titanic-Dataset.csv")

print("FIRST FIVE ROWS")
print(df.head())
print("\nDATASET SHAPE")
print(df.shape)
print("\nDATASET INFORMATION")
df.info()
print("\nSTATISTICAL SUMMARY")
print(df.describe())
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# STEP 2: HANDLING MISSING VALUES
print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop(columns=["Cabin"])
print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())
print("\nTOTAL MISSING VALUES")
print(df.isnull().sum().sum())

# STEP 3: CATEGORICAL ENCODING
print("\nCATEGORICAL ENCODING")
df["Sex"] = df["Sex"].map({"female": 0, "male": 1})
df = pd.get_dummies(df, columns=["Embarked"], dtype=int)
print("\nENCODED DATA")
print(df.head())
print("\nENCODED COLUMN NAMES")
print(df.columns.tolist())

# STEP 4: NORMALIZATION AND STANDARDIZATION
numerical_columns = ["Age", "Fare", "SibSp", "Parch"]
print("\nFEATURES SELECTED FOR SCALING:")
print(numerical_columns)
print("\nNormalization uses MinMaxScaler.")
print("Standardization uses StandardScaler.")

# STEP 5: OUTLIER DETECTION AND REMOVAL
os.makedirs("outputs", exist_ok=True)
outlier_columns = ["Age", "Fare"]
print("\nOUTLIER DETECTION")

# Boxplots before outlier removal
for column in outlier_columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df[column])
    plt.title(f"{column} Before Outlier Removal")
    plt.xlabel(column)
    plt.savefig(f"outputs/{column.lower()}_before.png")
    plt.close()

# Detect outliers using the IQR method
outlier_condition = pd.Series(False, index=df.index)
for column in outlier_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    print(f"\nAnalysis of {column}")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower limit:", lower_limit)
    print("Upper limit:", upper_limit)
    column_outliers = (df[column] < lower_limit) | (df[column] > upper_limit)
    print("Potential outliers:", column_outliers.sum())
    outlier_condition = outlier_condition | column_outliers

# Remove identified outliers
before_removal = len(df)
df = df.loc[~outlier_condition].copy()
after_removal = len(df)
print("\nOUTLIER REMOVAL SUMMARY")
print("Rows before:", before_removal)
print("Rows after:", after_removal)
print("Rows removed:", before_removal - after_removal)

# Boxplots after outlier removal
for column in outlier_columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df[column])
    plt.title(f"{column} After Outlier Removal")
    plt.xlabel(column)
    plt.savefig(f"outputs/{column.lower()}_after.png")
    plt.close()
print("\nOutlier detection and removal completed.")

# STEP 6: FINAL SCALING AND SAVING
print("\nFINAL DATASET PROCESSING")

# Normalization
minmax_scaler = MinMaxScaler()
normalized_data = df[numerical_columns].copy()
normalized_data[numerical_columns] = minmax_scaler.fit_transform(normalized_data[numerical_columns])

# Standardization
standard_scaler = StandardScaler()
standardized_data = df[numerical_columns].copy()
standardized_data[numerical_columns] = standard_scaler.fit_transform(standardized_data[numerical_columns])

# Save final datasets
df.to_csv("outputs/cleaned_titanic_data.csv", index=False)
normalized_data.to_csv("outputs/normalized_data.csv", index=False)
standardized_data.to_csv("outputs/standardized_data.csv", index=False)

# Final verification
print("\nFINAL DATASET SHAPE:")
print(df.shape)
print("\nTOTAL MISSING VALUES:")
print(df.isnull().sum().sum())
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())
print("\nNORMALIZED DATA:")
print(normalized_data.head())
print("\nSTANDARDIZED DATA:")
print(standardized_data.head())

