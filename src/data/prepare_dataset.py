from pathlib import Path
import pandas as pd

SOURCE = Path("data/raw/world_bank_commodity_prices_monthly.xlsx")
OUTPUT = Path("data/processed/gold_prices.csv")

if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE}")

# Read the original workbook without changing it.
raw = pd.read_excel(
    SOURCE,
    sheet_name="Monthly Prices",
    header=None,
    engine="openpyxl"
)

# Row index 4 contains the actual commodity names.
headers = raw.iloc[4].fillna("").astype(str).str.strip()

gold_columns = [
    index for index, name in enumerate(headers)
    if name.casefold() == "gold"
]

if len(gold_columns) != 1:
    raise ValueError(f"Expected one Gold column, found {len(gold_columns)}")

gold_column = gold_columns[0]

# Row 5 contains units; actual monthly data starts at row index 6.
data = raw.iloc[6:, [0, gold_column]].copy()
data.columns = ["Date", "Gold_USD_per_troy_oz"]

# Convert dates such as 1960M01 into proper datetime values.
data["Date"] = pd.to_datetime(
    data["Date"].astype(str).str.strip(),
    format="%YM%m",
    errors="coerce"
)

# Convert missing markers and numeric values safely.
data["Gold_USD_per_troy_oz"] = pd.to_numeric(
    data["Gold_USD_per_troy_oz"]
    .replace(["…", "...", ""], pd.NA)
    .astype("string"),
    errors="coerce"
)

original_rows = len(data)
missing_gold = int(data["Gold_USD_per_troy_oz"].isna().sum())

# Remove invalid dates and missing Gold prices.
data = data.dropna(
    subset=["Date", "Gold_USD_per_troy_oz"]
)

# Sort chronologically and remove duplicate months.
data = (
    data.sort_values("Date")
    .drop_duplicates(subset=["Date"])
    .reset_index(drop=True)
)

if data.empty:
    raise ValueError("No valid Gold price records were extracted.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")

print("\nGOLD DATASET CREATED SUCCESSFULLY")
print("----------------------------------")
print(f"Original monthly rows: {original_rows}")
print(f"Missing Gold values: {missing_gold}")
print(f"Clean records: {len(data)}")
print(f"Start date: {data['Date'].min().date()}")
print(f"End date: {data['Date'].max().date()}")
print(f"Minimum price: ${data['Gold_USD_per_troy_oz'].min():.2f}")
print(f"Maximum price: ${data['Gold_USD_per_troy_oz'].max():.2f}")
print(f"Output file: {OUTPUT}")

print("\nFirst 5 records:")
print(data.head().to_string(index=False))

print("\nLast 5 records:")
print(data.tail().to_string(index=False))
