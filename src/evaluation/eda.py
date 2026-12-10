from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "gold_prices.csv"
FIGURE_DIR = ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PRICE = "Gold_USD_per_troy_oz"

# Load and validate the processed dataset.
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if df.empty:
    raise ValueError("Dataset is empty.")

if df[PRICE].isna().any():
    raise ValueError("Gold price column contains missing values.")

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates found.")

# Calculate monthly percentage returns.
df["Monthly_Return_Pct"] = df[PRICE].pct_change() * 100

# Basic dataset information.
expected_months = pd.date_range(
    start=df["Date"].min(),
    end=df["Date"].max(),
    freq="MS"
)

missing_months = len(expected_months.difference(df["Date"]))

print("\n========== GOLD PRICE EDA ==========")
print(f"Total records: {len(df)}")
print(f"Start date: {df['Date'].min().date()}")
print(f"End date: {df['Date'].max().date()}")
print(f"Missing price values: {df[PRICE].isna().sum()}")
print(f"Duplicate dates: {df['Date'].duplicated().sum()}")
print(f"Missing calendar months: {missing_months}")

print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df[PRICE].describe().round(2).to_string())

print("\n========== MONTHLY RETURN STATISTICS ==========")
print(df["Monthly_Return_Pct"].describe().round(2).to_string())

# Annual average price.
annual_avg = (
    df.assign(Year=df["Date"].dt.year)
    .groupby("Year")[PRICE]
    .mean()
)

# Plot 1: Historical Gold price trend.
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(df["Date"], df[PRICE], linewidth=1.5)
ax.set_title("Historical Gold Price Trend (1960–2026)")
ax.set_xlabel("Year")
ax.set_ylabel("Gold Price (USD per troy ounce)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "gold_price_history.png", dpi=150)
plt.close(fig)

# Plot 2: Annual average Gold price.
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(annual_avg.index, annual_avg.values, linewidth=1.8)
ax.set_title("Annual Average Gold Price")
ax.set_xlabel("Year")
ax.set_ylabel("Average Price (USD per troy ounce)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "annual_average_gold_price.png", dpi=150)
plt.close(fig)

# Plot 3: Monthly percentage returns.
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(
    df["Date"],
    df["Monthly_Return_Pct"],
    linewidth=0.9
)
ax.axhline(0, linewidth=1)
ax.set_title("Monthly Gold Price Percentage Returns")
ax.set_xlabel("Year")
ax.set_ylabel("Monthly Return (%)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "monthly_gold_returns.png", dpi=150)
plt.close(fig)

# Save annual statistics.
annual_avg.rename("Annual_Average_Gold_Price").to_csv(
    ROOT / "data" / "processed" / "annual_gold_prices.csv"
)

print("\nEDA completed successfully!")
print(f"Charts saved in: {FIGURE_DIR}")
print("1. gold_price_history.png")
print("2. annual_average_gold_price.png")
print("3. monthly_gold_returns.png")
