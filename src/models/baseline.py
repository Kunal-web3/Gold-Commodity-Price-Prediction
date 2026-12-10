from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "processed" / "gold_features.csv"
OUTPUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "metrics"

REPORTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, parse_dates=["Date", "Forecast_Date"])
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 20:
    raise ValueError("Not enough records for chronological splitting.")

# 80/20 chronological split. Never shuffle time-series data.
split_index = int(len(df) * 0.80)

train = df.iloc[:split_index].copy()
test = df.iloc[split_index:].copy()

if train["Forecast_Date"].max() > test["Forecast_Date"].min():
    raise ValueError("Unexpected overlapping forecast periods.")

# Save datasets.
train.to_csv(OUTPUT / "train.csv", index=False, date_format="%Y-%m-%d")
test.to_csv(OUTPUT / "test.csv", index=False, date_format="%Y-%m-%d")

# Persistence baseline: next month's price = current month's price.
actual = test["Target_Next_Month_Gold_Price"].to_numpy()
predicted = test["Price_Current"].to_numpy()

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
mape = np.mean(np.abs((actual - predicted) / actual)) * 100
r2 = r2_score(actual, predicted)

# Save predictions.
predictions = pd.DataFrame({
    "Forecast_Date": test["Forecast_Date"],
    "Actual_Price": actual,
    "Baseline_Prediction": predicted
})

predictions.to_csv(
    REPORTS / "baseline_predictions.csv",
    index=False,
    date_format="%Y-%m-%d"
)

# Save metrics.
metrics = pd.DataFrame([{
    "Model": "Persistence Baseline",
    "MAE": mae,
    "RMSE": rmse,
    "MAPE_Percent": mape,
    "R2": r2
}])

metrics.to_csv(REPORTS / "baseline_metrics.csv", index=False)

print("\n========== CHRONOLOGICAL SPLIT ==========")
print(f"Total records: {len(df)}")
print(f"Training records: {len(train)}")
print(f"Testing records: {len(test)}")
print(f"Training input dates: {train['Date'].min().date()} to {train['Date'].max().date()}")
print(f"Testing forecast dates: {test['Forecast_Date'].min().date()} to {test['Forecast_Date'].max().date()}")

print("\n========== BASELINE PERFORMANCE ==========")
print(f"MAE:  ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2:   {r2:.4f}")

print("\nFiles saved:")
print(OUTPUT / "train.csv")
print(OUTPUT / "test.csv")
print(REPORTS / "baseline_metrics.csv")
print(REPORTS / "baseline_predictions.csv")
