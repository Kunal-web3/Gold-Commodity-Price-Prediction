# 🥇 Gold Price Forecasting & Analytics Dashboard

<p align="center">
  <strong>A Machine Learning-powered web application for historical gold price analysis and one-month-ahead forecasting.</strong>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python 3.11"></a>
  <a href="https://flask.palletsprojects.com/"><img src="https://img.shields.io/badge/Flask-Web%20App-black?logo=flask" alt="Flask"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" alt="Scikit-learn"></a>
  <a href="https://github.com/Kunal-web3/Gold-Commodity-Price-Prediction-ML"><img src="https://img.shields.io/badge/Status-Development-yellow" alt="Development"></a>
</p>

---

## 📌 Overview

**Gold Price Forecasting & Analytics Dashboard** is a Python-based machine learning project that analyzes historical monthly gold prices and generates next-month forecast estimates through an interactive Flask dashboard.

Users can upload their own historical gold-price CSV files, validate the data, visualize price movements, compare forecasting estimates and download forecast results.

The project combines data preprocessing, exploratory data analysis (EDA), feature engineering, time-series validation, machine learning model comparison and web application development.

## ✨ Key Features

- 📂 **CSV Upload:** Upload historical monthly gold-price datasets.
- ✅ **Data Validation:** Validate date formats, numerical prices, duplicate records and missing months.
- 📊 **Exploratory Data Analysis:** Analyze historical price trends and monthly returns.
- ⚙️ **Feature Engineering:** Generate lag features, rolling averages, volatility and seasonal features.
- 🤖 **Multiple ML Models:** Compare seven regression algorithms.
- 📈 **Forecast Visualization:** Display historical prices and next-month forecast estimates.
- 🔍 **Model Evaluation:** Evaluate models using MAE, RMSE, MAPE and R².
- 📥 **Forecast CSV Download:** Download generated forecast estimates as a CSV file.
- 📄 **Sample CSV:** Download a sample dataset to understand the required upload format.
- 📱 **Responsive Dashboard:** Dark-themed, gold-accented interface for desktop and mobile.

## Project Screenshots

### Gold Price Forecasting Dashboard

![Gold Price Forecasting Dashboard](screenshots/Dashboard.png)

### Gold Price Analytics Dashboard

![Gold Price Analytics Dashboard](screenshots/D2.png)

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Backend | Flask |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Matplotlib |
| Model Persistence | Joblib |
| Frontend | HTML5, CSS3, JavaScript |
| Dataset Format | CSV, Excel |
| Version Control | Git, GitHub |

## 🧠 Machine Learning Approach

The project focuses on predicting the next month's gold price using historical monthly observations.

### Feature Engineering

The following features are generated:

- Historical price lags: 1, 2, 3, 6 and 12 months.
- Monthly percentage returns: 1-month and 3-month.
- Rolling averages over 3, 6 and 12 months.
- Rolling standard deviations over 3 and 6 months.
- Cyclical monthly seasonality using sine and cosine transformations.

### Models Compared

Seven regression algorithms were evaluated:

1. Linear Regression
2. Ridge Regression
3. ElasticNet
4. Random Forest
5. Extra Trees
6. Gradient Boosting
7. XGBoost

TimeSeriesSplit with five expanding validation folds was used for model comparison. The data was kept in chronological order rather than randomly shuffled.

### 📊 Model Comparison Results

| Model | Mean CV MAE (USD) |
|---|---:|
| **ElasticNet** | **18.38** |
| Ridge Regression | 21.47 |
| Linear Regression | 22.18 |
| Extra Trees | 157.85 |
| Random Forest | 161.20 |
| Gradient Boosting | 161.65 |
| XGBoost | 163.91 |

ElasticNet achieved the lowest mean validation MAE among the seven models.

### 🏆 Held-Out Test Evaluation

The ElasticNet model was evaluated against a simple persistence baseline on an untouched chronological test period.

| Metric | Persistence Baseline | ElasticNet |
|---|---:|---:|
| MAE | **60.09** | 63.34 |
| RMSE | **96.92** | 100.38 |
| MAPE | **2.77%** | 2.89% |
| R² | **0.9893** | 0.9885 |

**Key Finding:** Although ElasticNet performed best during cross-validation, the persistence baseline performed better on the held-out test dataset.

Therefore, the application presents the persistence baseline as its primary benchmark forecast and ElasticNet as a secondary ML comparison estimate.

This transparent comparison helps avoid overstating model performance.

## 🖥️ Dashboard Workflow

1. Open the Gold Price Forecasting Dashboard.
2. Select a historical gold-price CSV file.
3. Upload the file.
4. The application validates the uploaded dataset.
5. The forecasting pipeline generates the required features.
6. The application displays:
   - Latest observed gold price.
   - Persistence baseline estimate.
   - ElasticNet estimate.
   - Historical price chart and forecast estimates.
   - Recent historical observations.
   - Historical model evaluation metrics.
7. Download the forecast estimates as a CSV file.

**Note:** Uploaded CSV files are used for prediction and analysis. They do not automatically retrain the saved machine learning model.

## 📁 CSV Upload Format

The application expects two columns:

```csv
Date,Gold_USD_per_troy_oz
2025-01-01,2700
2025-02-01,2750
2025-03-01,2800
2025-04-01,2850
2025-05-01,2900
2025-06-01,2950
2025-07-01,3000
2025-08-01,3050
2025-09-01,3100
2025-10-01,3150
2025-11-01,3200
2025-12-01,3250
2026-01-01,3300
```

### Upload Requirements

- Minimum 13 monthly observations.
- Valid dates and positive numerical prices.
- Consecutive monthly records.
- No duplicate months.
- No missing dates or price values.

**Price Unit:** USD per troy ounce.

## 📂 Project Structure

```text
Gold-Commodity-Price-Prediction-ML/
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── DATA_SOURCE.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── elasticnet_gold_price.joblib
│   └── model_metadata.json
│
├── src/
│   ├── data/
│   │   └── prepare_dataset.py
│   │
│   ├── features/
│   │   └── build_features.py
│   │
│   ├── models/
│   │   ├── baseline.py
│   │   ├── compare_models.py
│   │   └── train_final_model.py
│   │
│   └── evaluation/
│       ├── eda.py
│       └── evaluate_final.py
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

*Note: Raw and processed datasets and generated reports are excluded from the public Git repository. Refer to [DATA_SOURCE.md](DATA_SOURCE.md) for dataset information.*

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Kunal-web3/Gold-Commodity-Price-Prediction-ML.git

cd Gold-Commodity-Price-Prediction-ML
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Open the application in your browser:

**http://127.0.0.1:5000**

## 📊 Dataset & Attribution

**Dataset Source:** [World Bank Commodity Price Data (The Pink Sheet)](https://www.worldbank.org/en/research/commodity-markets).

The project uses the monthly Gold price series, measured in USD per troy ounce.

Historical coverage in the downloaded workbook:

- Start: January 1960
- End: November 2026

**Important Data Note:** The World Bank workbook marks the Gold series with an asterisk, and its footnote defines an asterisk as a forecast series. The historical observations should therefore be interpreted according to the source metadata, not as a verified live spot-market feed.

The source workbook lists multiple data providers. Please consult [DATA_SOURCE.md](DATA_SOURCE.md) for detailed attribution, source information and processing notes.

The raw source workbook and derived data files are not included in this repository. Obtain the dataset from its official source and comply with the applicable licensing and third-party data conditions before redistribution.

## ⚠️ Limitations

- The project uses monthly historical observations rather than a live market feed.
- The Gold series is marked as a forecast series in the source workbook.
- Historical model metrics do not guarantee future forecasting accuracy.
- The persistence baseline outperformed ElasticNet on the held-out test set.
- The application is intended for educational and analytical purposes.

## 🔮 Future Enhancements

- [ ] Live commodity price data integration.
- [ ] More advanced time-series forecasting approaches.
- [ ] Improved model tuning and walk-forward evaluation.
- [ ] Automated data refresh pipeline.
- [ ] Cloud deployment and public access.

## 👨‍💻 Author

**Kunal Jadhav**

- GitHub: [Kunal-web3](https://github.com/Kunal-web3)
- Project Repository: [Gold Price Forecasting & Analytics Dashboard](https://github.com/Kunal-web3/Gold-Price-Forecasting-Analytics-Dashboard)

---

## 📄 Disclaimer

This project is developed for educational and analytical purposes only. Forecasts are statistical estimates and are not financial advice, investment recommendations or guaranteed market prices.

This project is not affiliated with or endorsed by the World Bank.