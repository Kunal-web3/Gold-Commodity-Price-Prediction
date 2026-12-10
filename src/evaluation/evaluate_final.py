from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"

METRIC_DIR = ROOT / "reports" / "metrics"
FIGURE_DIR = ROOT / "reports" / "figures"

METRIC_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Target_Next_Month_Gold_Price"

# Load chronological training and testing datasets.
train = pd.read_csv(TRAIN_PATH, parse_dates=["Date", "Forecast_Date"])
test = pd.read_csv(TEST_PATH, parse_dates=["Date", "Forecast_Date"])

feature_columns = [
    col for col in train.columns
    if col not in ["Date", "Forecast_Date", TARGET]
]

X_train = train[feature_columns]
y_train = train[TARGET]

X_test = test[feature_columns]
y_test = test[TARGET].to_numpy()

if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing feature values detected.")

if train["Forecast_Date"].max() >= test["Forecast_Date"].min():
    raise ValueError("Training and testing forecast periods overlap.")

# Build the selected model.
model = make_pipeline(
    StandardScaler(),
    ElasticNet(
        alpha=0.001,
        l1_ratio=0.5,
        max_iter=50000
    )
)

# Fit only on training data.
model.fit(X_train, y_train)

# Predict the unseen test period.
elastic_predictions = model.predict(X_test)

# Persistence baseline: next month equals current month.
baseline_predictions = test["Price_Current"].to_numpy()

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE_Percent": mean_absolute_percentage_error(
            actual, predicted
        ) * 100,
        "R2": r2_score(actual, predicted)
    }

baseline_metrics = calculate_metrics(y_test, baseline_predictions)
elastic_metrics = calculate_metrics(y_test, elastic_predictions)

results = pd.DataFrame([
    {"Model": "Persistence Baseline", **baseline_metrics},
    {"Model": "ElasticNet", **elastic_metrics}
])

# Calculate improvement in MAE relative to the baseline.
improvement = (
    (baseline_metrics["MAE"] - elastic_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

results.to_csv(
    METRIC_DIR / "test_evaluation.csv",
    index=False
)

# Save individual predictions and errors.
predictions = pd.DataFrame({
    "Forecast_Date": test["Forecast_Date"],
    "Actual_Price": y_test,
    "Baseline_Prediction": baseline_predictions,
    "ElasticNet_Prediction": elastic_predictions
})

predictions["ElasticNet_Error"] = (
    predictions["ElasticNet_Prediction"]
    - predictions["Actual_Price"]
)

predictions.to_csv(
    METRIC_DIR / "test_predictions.csv",
    index=False,
    date_format="%Y-%m-%d"
)

# Plot actual and predicted prices.
fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    predictions["Forecast_Date"],
    predictions["Actual_Price"],
    label="Actual Price",
    linewidth=1.8
)

ax.plot(
    predictions["Forecast_Date"],
    predictions["ElasticNet_Prediction"],
    label="ElasticNet Prediction",
    linewidth=1.4
)

ax.plot(
    predictions["Forecast_Date"],
    predictions["Baseline_Prediction"],
    label="Persistence Baseline",
    linewidth=1.2,
    alpha=0.7
)

ax.set_title("Actual vs Predicted Gold Prices - Test Period")
ax.set_xlabel("Forecast Date")
ax.set_ylabel("Gold Price (USD per troy ounce)")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(
    FIGURE_DIR / "actual_vs_predicted.png",
    dpi=150
)
plt.close(fig)

print("\n========== UNSEEN TEST EVALUATION ==========")
print(f"Training records: {len(train)}")
print(f"Testing records: {len(test)}")
print(f"Testing forecast period: {test['Forecast_Date'].min().date()} to {test['Forecast_Date'].max().date()}")

print("\n========== MODEL PERFORMANCE ==========")
print(results.round(4).to_string(index=False))

print(f"\nMAE improvement over baseline: {improvement:.2f}%")

if improvement > 0:
    print("Result: ElasticNet improves upon the persistence baseline.")
else:
    print("Result: ElasticNet does not beat the persistence baseline.")

print("\nFiles saved:")
print(METRIC_DIR / "test_evaluation.csv")
print(METRIC_DIR / "test_predictions.csv")
print(FIGURE_DIR / "actual_vs_predicted.png")
