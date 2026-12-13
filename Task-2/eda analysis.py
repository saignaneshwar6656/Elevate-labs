
# EXPLORATORY DATA ANALYSIS (EDA)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from importlib import import_module
import os

try:
    px = import_module("plotly.express")
except ImportError:
    px = None

# STEP 1: LOAD AND EXPLORE DATASET
df = pd.read_csv("Titanic-Dataset.csv")
print("FIRST FIVE ROWS")
print(df.head())
print("\nDATASET SHAPE")
print(df.shape)
print("\nDATASET INFORMATION")
df.info()
print("\nCOLUMN NAMES")
print(df.columns.tolist())
print("\nDATA TYPES")
print(df.dtypes)
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

os.makedirs("outputs/histograms", exist_ok=True)
os.makedirs("outputs/boxplots", exist_ok=True)

# STEP 2: DESCRIPTIVE STATISTICS
print("\nDESCRIPTIVE STATISTICS")
print(df.describe())
print("\nMEDIAN VALUES")
print(df.median(numeric_only=True))
print("\nMODE VALUES")
print(df.mode().iloc[0])
print("\nSTANDARD DEVIATION")
print(df.std(numeric_only=True))

# STEP 3: NUMERICAL AND CATEGORICAL FEATURES
numerical_columns = df.select_dtypes(include=np.number).columns.tolist()
categorical_columns = df.select_dtypes(include="object").columns.tolist()
print("\nNUMERICAL FEATURES")
print(numerical_columns)
print("\nCATEGORICAL FEATURES")
print(categorical_columns)
print("\nCATEGORICAL VALUE COUNTS")
for column in categorical_columns:
    print(f"\n{column}")
    print(df[column].value_counts(dropna=False))

# STEP 4: HISTOGRAMS
for column in numerical_columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=column, bins=30, kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"outputs/histograms/{column}_histogram.png")
    plt.close()
print("\nHISTOGRAMS GENERATED SUCCESSFULLY")

# STEP 5: BOXPLOTS
for column in numerical_columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df[column])
    plt.title(f"Boxplot of {column}")
    plt.xlabel(column)
    plt.tight_layout()
    plt.savefig(f"outputs/boxplots/{column}_boxplot.png")
    plt.close()
print("\nBOXPLOTS GENERATED SUCCESSFULLY")

# STEP 6: PAIRPLOT
pairplot_columns = ["Age", "Fare", "Pclass", "Survived"]
pair_data = df[pairplot_columns].dropna()
pair_plot = sns.pairplot(pair_data, hue="Survived", diag_kind="hist")
pair_plot.fig.suptitle("Pairplot of Titanic Features", y=1.02)
pair_plot.savefig("outputs/pairplot.png")
plt.close("all")
print("\nPAIRPLOT GENERATED SUCCESSFULLY")

# STEP 7: CORRELATION MATRIX AND HEATMAP
correlation_matrix = df.corr(numeric_only=True)
print("\nCORRELATION MATRIX")
print(correlation_matrix)
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Titanic Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()
print("\nCORRELATION HEATMAP GENERATED SUCCESSFULLY")

# STEP 8: INTERACTIVE VISUALIZATION USING PLOTLY
if px is None:
    print("\nPlotly is not installed; skipping interactive visualization.")
else:
    fig = px.histogram(df, x="Age", color="Survived", title="Age Distribution by Survival Status", labels={"Age": "Passenger Age", "Survived": "Survival Status"}, barmode="overlay")
    fig.write_html("outputs/interactive_age_distribution.html")
    print("\nINTERACTIVE PLOT SAVED SUCCESSFULLY")

# STEP 9: BASIC DATASET INSIGHTS
print("\nDATASET INSIGHTS")
print("Total passengers:", len(df))
print("Average age:", df["Age"].mean())
print("Median age:", df["Age"].median())
print("Average ticket fare:", df["Fare"].mean())
print("Survival counts:")
print(df["Survived"].value_counts())
print("Survival percentage:")
print(df["Survived"].value_counts(normalize=True) * 100)
print("Passenger class distribution:")
print(df["Pclass"].value_counts().sort_index())
