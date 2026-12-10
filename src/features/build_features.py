from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "gold_prices.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "gold_features.csv"

PRICE = "Gold_USD_per_troy_oz"
TARGET = "Target_Next_Month_Gold_Price"

# Load historical data.
df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if df.empty or df[PRICE].isna().any():
    raise ValueError("Input dataset is empty or contains missing prices.")

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates found.")

# Current month's observed price.
df["Price_Current"] = df[PRICE]

# Historical price lag features.
for lag in [1, 2, 3, 6, 12]:
    df[f"Price_Lag_{lag}"] = df[PRICE].shift(lag)

# Historical percentage returns.
df["Return_1M"] = df[PRICE].pct_change()
df["Return_3M"] = df[PRICE].pct_change(periods=3)

# Rolling averages using only current and past observations.
for window in [3, 6, 12]:
    df[f"Rolling_Mean_{window}M"] = (
        df[PRICE].rolling(window=window).mean()
    )

# Rolling volatility.
for window in [3, 6]:
    df[f"Rolling_Std_{window}M"] = (
        df[PRICE].rolling(window=window).std()
    )

# Next month's date and target price.
df["Forecast_Date"] = df["Date"].shift(-1)
df[TARGET] = df[PRICE].shift(-1)

# Seasonality features for the month being forecast.
forecast_month = df["Forecast_Date"].dt.month

df["Month_Sin"] = np.sin(
    2 * np.pi * (forecast_month - 1) / 12
)

df["Month_Cos"] = np.cos(
    2 * np.pi * (forecast_month - 1) / 12
)

# Select features explicitly.
feature_columns = [
    "Price_Current",
    "Price_Lag_1",
    "Price_Lag_2",
    "Price_Lag_3",
    "Price_Lag_6",
    "Price_Lag_12",
    "Return_1M",
    "Return_3M",
    "Rolling_Mean_3M",
    "Rolling_Mean_6M",
    "Rolling_Mean_12M",
    "Rolling_Std_3M",
    "Rolling_Std_6M",
    "Month_Sin",
    "Month_Cos",
]

output_columns = (
    ["Date", "Forecast_Date"]
    + feature_columns
    + [TARGET]
)

# Remove rows without sufficient historical information
# or a next-month target.
model_data = (
    df[output_columns]
    .dropna()
    .reset_index(drop=True)
)

if model_data.empty:
    raise ValueError("No valid feature records generated.")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
model_data.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")

print("\n========== FEATURE ENGINEERING COMPLETE ==========")
print(f"Original records: {len(df)}")
print(f"Supervised records: {len(model_data)}")
print(f"Features created: {len(feature_columns)}")
print("Forecast horizon: 1 month ahead")
print(f"First forecast date: {model_data['Forecast_Date'].min().date()}")
print(f"Last forecast date: {model_data['Forecast_Date'].max().date()}")
print(f"Output file: {OUTPUT_PATH}")

print("\nFeature columns:")
for feature in feature_columns:
    print(f"- {feature}")

print("\nFirst 5 records:")
print(model_data.head().to_string(index=False))

print("\nLast 5 records:")
print(model_data.tail().to_string(index=False))
