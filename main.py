import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import(
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
import os
print("Libraries imported successfully!")

os.makedirs("outputs", exist_ok=True)

#Load the dataset

df = pd.read_csv("Housing.csv")

#display first five rows

print("\n First five rows:")
print(df.head())

#display dataset information

print("\n Dataset information:")
print(df.info())

#display datset shape

print("\n Dataset shape:")
print(df.shape)

#display statistical summary

print("\n Statistical summary:")
print(df.describe())

#check for missing values

print("\n missing values:")
print(df.isnull().sum())

#remove duplicate records
df = df.drop_duplicates()

#remove rows with missing values
df = df.dropna()

#seperate input features and target variables

X = df.drop("price", axis=1)
y = df["price"]

#convert categorical variables to numerical values

X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\n Preprocessed features:")
print(X.head())
print("\n Target variable:")
print(y.head())

# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data size:", X_train.shape)
print("Testing data size:", X_test.shape)

# SIMPLE LINEAR REGRESSION

print("\n-------- SIMPLE LINEAR REGRESSION ----------")

# Select only area as input feature

X_simple = df[["area"]]
y_simple = df["price"]

# Split the dataset

X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
    X_simple,
    y_simple,
    test_size=0.2,
    random_state=42
)

# Create the model

simple_model = LinearRegression()

# Train the model

simple_model.fit(X_train_simple, y_train_simple)

# Predict house prices

y_pred_simple = simple_model.predict(X_test_simple)

# Evaluate model

mae_simple = mean_absolute_error(y_test_simple, y_pred_simple)

mse_simple = mean_squared_error(y_test_simple, y_pred_simple)

r2_simple = r2_score(y_test_simple, y_pred_simple)

print("\nSimple Linear Regression Results")

print("MAE:", mae_simple)
print("MSE:", mse_simple)
print("R2 Score:", r2_simple)

# Display coefficients

print("Intercept:", simple_model.intercept_)
print("Coefficient:", simple_model.coef_[0])

# Plot Simple Linear Regression

plt.figure(figsize=(8, 5))

# Actual data points
plt.scatter(
    X_test_simple["area"],
    y_test_simple,
    color="blue",
    label="Actual Prices"
)

# Regression line
sorted_indices = np.argsort(X_test_simple["area"].values)

plt.plot(
    X_test_simple["area"].values[sorted_indices],
    y_pred_simple[sorted_indices],
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.xlabel("House Area")
plt.ylabel("House Price")

plt.title("Simple Linear Regression - House Price Prediction")

plt.legend()
plt.grid(True)

plt.savefig("outputs/simple_linear_regression.png")

plt.show()

# MULTIPLE LINEAR REGRESSION

print("\n========== MULTIPLE LINEAR REGRESSION ==========")

# Create the model

multiple_model = LinearRegression()

# Train the model

multiple_model.fit(X_train, y_train)

# Predict house prices

y_pred_multiple = multiple_model.predict(X_test)

# Evaluate the model

mae_multiple = mean_absolute_error(y_test, y_pred_multiple)

mse_multiple = mean_squared_error(y_test, y_pred_multiple)

r2_multiple = r2_score(y_test, y_pred_multiple)

print("\nMultiple Linear Regression Results")

print("MAE:", mae_multiple)
print("MSE:", mse_multiple)
print("R2 Score:", r2_multiple)

# Display intercept

print("\nIntercept:", multiple_model.intercept_)

# Display coefficients

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": multiple_model.coef_
})

print("\nFeature Coefficients:")
print(coefficients)

# Actual vs Predicted Price Graph

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred_multiple,
    color="green",
    alpha=0.7
)

# Perfect prediction reference line

minimum = min(y_test.min(), y_pred_multiple.min())
maximum = max(y_test.max(), y_pred_multiple.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title("Multiple Linear Regression - Actual vs Predicted")

plt.legend()
plt.grid(True)

plt.savefig("outputs/multiple_linear_regression.png")

plt.show()

# Compare both regression models

comparison = pd.DataFrame({
    "Model": [
        "Simple Linear Regression",
        "Multiple Linear Regression"
    ],
    "MAE": [
        mae_simple,
        mae_multiple
    ],
    "MSE": [
        mse_simple,
        mse_multiple
    ],
    "R2 Score": [
        r2_simple,
        r2_multiple
    ]
})

print("\n========== MODEL COMPARISON ==========")

print(comparison)

# Save comparison results

comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

# Save actual and predicted prices

predictions = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred_multiple
})

predictions.to_csv(
    "outputs/predictions.csv",
    index=False
)

# Save feature coefficients

coefficients.to_csv(
    "outputs/feature_coefficients.csv",
    index=False
)

print("\nPredictions and coefficients saved successfully!")

print("\nPROJECT COMPLETED SUCCESSFULLY!")



