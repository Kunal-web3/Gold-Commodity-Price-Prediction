from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "gold_features.csv"
METRICS_PATH = ROOT / "reports" / "metrics" / "test_evaluation.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Target_Next_Month_Gold_Price"
NON_FEATURES = ["Date", "Forecast_Date", TARGET]

df = pd.read_csv(DATA_PATH, parse_dates=["Date", "Forecast_Date"])
df = df.sort_values("Date").reset_index(drop=True)

features = [c for c in df.columns if c not in NON_FEATURES]

X = df[features]
y = df[TARGET]

if X.empty or X.isna().any().any() or y.isna().any():
    raise ValueError("Invalid training data.")

# Refit the evaluated ML candidate on all available historical records.
model = make_pipeline(
    StandardScaler(),
    ElasticNet(
        alpha=0.001,
        l1_ratio=0.5,
        max_iter=50000
    )
)

model.fit(X, y)

model_path = MODEL_DIR / "elasticnet_gold_price.joblib"
metadata_path = MODEL_DIR / "model_metadata.json"

joblib.dump(model, model_path)

# Retain the held-out test results for transparent reporting.
test_results = pd.read_csv(METRICS_PATH).to_dict(orient="records")

metadata = {
    "model_name": "ElasticNet",
    "role": "Secondary ML comparison model",
    "forecast_horizon": "One month ahead",
    "target": TARGET,
    "price_unit": "USD per troy ounce",
    "feature_columns": features,
    "training_records": len(df),
    "training_start": str(df["Date"].min().date()),
    "training_end": str(df["Date"].max().date()),
    "test_evaluation": test_results,
    "primary_forecast_method": "Persistence Baseline",
    "note": "ElasticNet did not outperform the persistence baseline on the held-out test set."
}

metadata_path.write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8"
)

# Verify that the saved artifact can be loaded.
loaded_model = joblib.load(model_path)

sample_prediction = loaded_model.predict(X.tail(1))[0]

print("\n========== MODEL SAVED ==========")
print(f"Model: {model_path}")
print(f"Metadata: {metadata_path}")
print(f"Training records: {len(df)}")
print(f"Features: {len(features)}")
print(f"Verification prediction: ${sample_prediction:.2f}")
print("\nElasticNet saved as the secondary comparison model.")
print("Persistence Baseline remains the primary forecast method.")
