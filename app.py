from pathlib import Path
from io import BytesIO
import base64
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, flash, Response


ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "elasticnet_gold_price.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
METRICS_PATH = ROOT / "reports" / "metrics" / "test_evaluation.csv"

PRICE_COLUMN = "Gold_USD_per_troy_oz"
DATE_COLUMN = "Date"
TARGET_COLUMN = "Target_Next_Month_Gold_Price"

app = Flask(__name__)
app.secret_key = "change-this-before-deployment"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise FileNotFoundError(
        "Model files are missing. Run src/models/train_final_model.py first."
    )

model = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
FEATURE_COLUMNS = metadata["feature_columns"]


def prepare_uploaded_data(file):
    """Validate uploaded monthly Gold prices and prepare the latest feature row."""

    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    required = [DATE_COLUMN, PRICE_COLUMN]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            "CSV must contain these columns: Date, Gold_USD_per_troy_oz"
        )

    if len(df) > 5000:
        raise ValueError("CSV contains too many records. Maximum is 5,000.")

    df = df[required].copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df[PRICE_COLUMN] = pd.to_numeric(
        df[PRICE_COLUMN], errors="coerce"
    )

    if df.isna().any().any():
        raise ValueError("CSV contains invalid or missing dates/prices.")

    if (df[PRICE_COLUMN] <= 0).any():
        raise ValueError("Gold prices must be greater than zero.")

    # Convert each observation to its corresponding month.
    df["Date"] = df["Date"].dt.to_period("M").dt.to_timestamp()

    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("CSV contains duplicate monthly dates.")

    if len(df) < 13:
        raise ValueError(
            "At least 13 consecutive monthly records are required."
        )

    # Reject gaps in monthly history instead of silently filling them.
    expected_dates = pd.date_range(
        start=df["Date"].min(),
        end=df["Date"].max(),
        freq="MS"
    )

    if not df["Date"].tolist() == expected_dates.tolist():
        raise ValueError(
            "CSV must contain continuous monthly records without missing months."
        )

    prices = df[PRICE_COLUMN]

    if prices.isna().any():
        raise ValueError("Gold prices contain missing values.")

    # Build the latest feature row using past and current prices only.
    row = {
        "Price_Current": prices.iloc[-1],
        "Price_Lag_1": prices.shift(1).iloc[-1],
        "Price_Lag_2": prices.shift(2).iloc[-1],
        "Price_Lag_3": prices.shift(3).iloc[-1],
        "Price_Lag_6": prices.shift(6).iloc[-1],
        "Price_Lag_12": prices.shift(12).iloc[-1],
        "Return_1M": prices.pct_change().iloc[-1],
        "Return_3M": prices.pct_change(periods=3).iloc[-1],
        "Rolling_Mean_3M": prices.rolling(3).mean().iloc[-1],
        "Rolling_Mean_6M": prices.rolling(6).mean().iloc[-1],
        "Rolling_Mean_12M": prices.rolling(12).mean().iloc[-1],
        "Rolling_Std_3M": prices.rolling(3).std().iloc[-1],
        "Rolling_Std_6M": prices.rolling(6).std().iloc[-1],
    }

    last_date = df["Date"].iloc[-1]
    forecast_date = last_date + pd.offsets.MonthBegin(1)
    forecast_month = forecast_date.month

    row["Month_Sin"] = np.sin(
        2 * np.pi * (forecast_month - 1) / 12
    )
    row["Month_Cos"] = np.cos(
        2 * np.pi * (forecast_month - 1) / 12
    )

    feature_frame = pd.DataFrame([row])[FEATURE_COLUMNS]

    if feature_frame.isna().any().any():
        raise ValueError("Unable to generate all required model features.")

    return df, feature_frame, forecast_date


def create_chart(df, baseline, elasticnet, forecast_date):
    """Create a historical price chart with both forecast estimates."""

    history = df.tail(120)

    fig, ax = plt.subplots(figsize=(11, 4.5))

    ax.plot(
        history["Date"],
        history[PRICE_COLUMN],
        label="Historical Gold Price",
        linewidth=1.8
    )

    ax.scatter(
        [forecast_date],
        [baseline],
        marker="o",
        s=70,
        label="Persistence Forecast"
    )

    ax.scatter(
        [forecast_date],
        [elasticnet],
        marker="X",
        s=90,
        label="ElasticNet Forecast"
    )

    ax.set_title("Gold Price: History and Next-Month Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("USD per troy ounce")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        uploaded_file = request.files.get("file")

        if not uploaded_file or not uploaded_file.filename:
            flash("Please select a CSV file.", "error")
            return redirect(url_for("index"))

        if not uploaded_file.filename.lower().endswith(".csv"):
            flash("Only CSV files are supported.", "error")
            return redirect(url_for("index"))

        try:
            history, features, forecast_date = prepare_uploaded_data(
                uploaded_file
            )

            # Persistence baseline: next month's price equals the latest price.
            baseline_prediction = float(
                history[PRICE_COLUMN].iloc[-1]
            )

            # Secondary machine-learning estimate.
            elasticnet_prediction = float(
                model.predict(features)[0]
            )

            chart = create_chart(
                history,
                baseline_prediction,
                elasticnet_prediction,
                forecast_date
            )

            # Prepare downloadable forecast CSV.
            download_data = pd.DataFrame([{
                "Uploaded_Records": len(history),
                "Latest_Observed_Date": history["Date"].iloc[-1].strftime("%Y-%m-%d"),
                "Forecast_Date": forecast_date.strftime("%Y-%m-%d"),
                "Latest_Gold_Price_USD_per_troy_oz": baseline_prediction,
                "Persistence_Forecast_USD_per_troy_oz": baseline_prediction,
                "ElasticNet_Estimate_USD_per_troy_oz": elasticnet_prediction,
                "Note": "Statistical estimates, not guaranteed market prices."
            }])

            download_csv = base64.b64encode(
                download_data.to_csv(index=False).encode("utf-8")
            ).decode("ascii")

            result = {
                "filename": uploaded_file.filename,
                "records": len(history),
                "start_date": history["Date"].min().strftime("%b %Y"),
                "end_date": history["Date"].max().strftime("%b %Y"),
                "forecast_date": forecast_date.strftime("%B %Y"),
                "latest_price": baseline_prediction,
                "baseline_prediction": baseline_prediction,
                "elasticnet_prediction": elasticnet_prediction,
                "chart": chart,
                "download_csv": download_csv,
                "download_filename": forecast_date.strftime("%Y-%m"),
                "recent_records": history.tail(8).iloc[::-1].to_dict(
                    orient="records"
                )
            }

            metrics = None

            if METRICS_PATH.exists():
                metrics_df = pd.read_csv(METRICS_PATH)
                metrics = metrics_df.to_dict(orient="records")

            return render_template(
                "index.html",
                result=result,
                metrics=metrics
            )

        except Exception as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))

    return render_template("index.html", result=None, metrics=None)


@app.route("/sample.csv")
def sample_csv():
    sample = (
        "Date,Gold_USD_per_troy_oz\n"
        "2025-01-01,2700\n"
        "2025-02-01,2750\n"
        "2025-03-01,2800\n"
        "2025-04-01,2850\n"
        "2025-05-01,2900\n"
        "2025-06-01,2950\n"
        "2025-07-01,3000\n"
        "2025-08-01,3050\n"
        "2025-09-01,3100\n"
        "2025-10-01,3150\n"
        "2025-11-01,3200\n"
        "2025-12-01,3250\n"
        "2026-01-01,3300\n"
    )

    return Response(
        sample,
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=gold_price_sample.csv"
        }
    )


@app.errorhandler(413)
def file_too_large(error):
    flash("File is too large. Maximum upload size is 5 MB.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
