
# HOUSE PRICE PREDICTION USING LINEAR REGRESSION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# STEP 1: LOAD AND EXPLORE DATASET

df = pd.read_csv("Housing.csv")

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

print("\nSTATISTICAL SUMMARY")
print(df.describe())

# STEP 2: DATA PREPROCESSING

df = df.drop_duplicates().copy()

target = "price"

X = df.drop(columns=[target])
y = df[target]

numerical_columns = X.select_dtypes(include=np.number).columns.tolist()
categorical_columns = X.select_dtypes(include="object").columns.tolist()

print("\nNUMERICAL FEATURES")
print(numerical_columns)

print("\nCATEGORICAL FEATURES")
print(categorical_columns)

# STEP 3: SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

# STEP 4: SIMPLE LINEAR REGRESSION

X_simple = df[["area"]]
y_simple = df["price"]

X_simple_train, X_simple_test, y_simple_train, y_simple_test = train_test_split(
    X_simple, y_simple, test_size=0.2, random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_simple_train, y_simple_train)

simple_predictions = simple_model.predict(X_simple_test)

simple_mae = mean_absolute_error(y_simple_test, simple_predictions)
simple_mse = mean_squared_error(y_simple_test, simple_predictions)
simple_rmse = np.sqrt(simple_mse)
simple_r2 = r2_score(y_simple_test, simple_predictions)

print("\nSIMPLE LINEAR REGRESSION RESULTS")
print("Intercept:", simple_model.intercept_)
print("Area coefficient:", simple_model.coef_[0])
print("MAE:", simple_mae)
print("MSE:", simple_mse)
print("RMSE:", simple_rmse)
print("R2 Score:", simple_r2)

# STEP 5: MULTIPLE LINEAR REGRESSION

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_columns),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_columns)
    ]
)

multiple_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

multiple_model.fit(X_train, y_train)

multiple_predictions = multiple_model.predict(X_test)

multiple_mae = mean_absolute_error(y_test, multiple_predictions)
multiple_mse = mean_squared_error(y_test, multiple_predictions)
multiple_rmse = np.sqrt(multiple_mse)
multiple_r2 = r2_score(y_test, multiple_predictions)

print("\nMULTIPLE LINEAR REGRESSION RESULTS")
print("Intercept:", multiple_model.named_steps["regressor"].intercept_)
print("MAE:", multiple_mae)
print("MSE:", multiple_mse)
print("RMSE:", multiple_rmse)
print("R2 Score:", multiple_r2)

# STEP 6: MODEL COMPARISON

metrics = pd.DataFrame({
    "Model": ["Simple Linear Regression", "Multiple Linear Regression"],
    "MAE": [simple_mae, multiple_mae],
    "MSE": [simple_mse, multiple_mse],
    "RMSE": [simple_rmse, multiple_rmse],
    "R2 Score": [simple_r2, multiple_r2]
})

print("\nMODEL PERFORMANCE COMPARISON")
print(metrics)

# STEP 7: SIMPLE REGRESSION VISUALIZATION

plt.figure(figsize=(8, 5))

plt.scatter(X_simple_test["area"], y_simple_test, label="Actual Prices")
sorted_indices = np.argsort(X_simple_test["area"].values)

plt.plot(
    X_simple_test["area"].values[sorted_indices],
    simple_predictions[sorted_indices],
    label="Regression Line"
)

plt.title("Simple Linear Regression - House Price vs Area")
plt.xlabel("House Area")
plt.ylabel("House Price")
plt.legend()
plt.tight_layout()
plt.close()

# STEP 8: MULTIPLE REGRESSION VISUALIZATION

plt.figure(figsize=(8, 5))

plt.scatter(y_test, multiple_predictions)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.title("Multiple Linear Regression - Actual vs Predicted Prices")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.tight_layout()
plt.close()

# STEP 9: COEFFICIENT ANALYSIS

feature_names = multiple_model.named_steps["preprocessor"].get_feature_names_out()
coefficients = multiple_model.named_steps["regressor"].coef_

coefficient_data = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

print("\nMULTIPLE REGRESSION COEFFICIENTS")
print(coefficient_data)

# STEP 10: SAVE RESULTS

os.makedirs("outputs", exist_ok=True)

metrics.to_csv("outputs/model_metrics.csv", index=False)

coefficient_data.to_csv(
    "outputs/multiple_regression_coefficients.csv",
    index=False
)

predictions_data = pd.DataFrame({
    "Actual Price": y_test.values,
    "Simple Predicted Price": simple_predictions,
    "Multiple Predicted Price": multiple_predictions
})

predictions_data.to_csv(
    "outputs/predictions.csv",
    index=False
)
