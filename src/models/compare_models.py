from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
OUTPUT_PATH = ROOT / "reports" / "metrics" / "model_comparison.csv"

TARGET = "Target_Next_Month_Gold_Price"
NON_FEATURES = ["Date", "Forecast_Date", TARGET]

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        "Training data not found. Run src/models/baseline.py first."
    )

df = pd.read_csv(TRAIN_PATH, parse_dates=["Date", "Forecast_Date"])
df = df.sort_values("Date").reset_index(drop=True)

feature_columns = [
    col for col in df.columns if col not in NON_FEATURES
]

X = df[feature_columns]
y = df[TARGET]

if X.empty or X.isna().any().any() or y.isna().any():
    raise ValueError("Features or target contain missing values.")

if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
    raise ValueError("All model features must be numeric.")

models = {
    "Linear Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "Ridge Regression": make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    ),

    "ElasticNet": make_pipeline(
        StandardScaler(),
        ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=50000)
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=2,
        loss="huber",
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
}

cv = TimeSeriesSplit(n_splits=5)
results = []

print("\n========== MODEL CROSS-VALIDATION ==========")
print(f"Training observations: {len(df)}")
print(f"Features: {len(feature_columns)}")
print("Validation: 5-fold expanding TimeSeriesSplit")
print("Selection metric: Mean validation MAE")

for name, model in models.items():
    fold_mae = []
    fold_rmse = []
    fold_r2 = []

    for train_idx, val_idx in cv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        fold_mae.append(mean_absolute_error(y_val, predictions))
        fold_rmse.append(
            np.sqrt(mean_squared_error(y_val, predictions))
        )
        fold_r2.append(r2_score(y_val, predictions))

    results.append({
        "Model": name,
        "Mean_MAE": np.mean(fold_mae),
        "Std_MAE": np.std(fold_mae),
        "Mean_RMSE": np.mean(fold_rmse),
        "Mean_R2": np.mean(fold_r2)
    })

    print(f"Completed: {name}")

comparison = (
    pd.DataFrame(results)
    .sort_values("Mean_MAE")
    .reset_index(drop=True)
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUTPUT_PATH, index=False)

print("\n========== MODEL RANKING ==========")
print(comparison.round(4).to_string(index=False))

print("\nBest model based on cross-validation MAE:")
print(comparison.iloc[0]["Model"])

print(f"\nResults saved to: {OUTPUT_PATH}")
