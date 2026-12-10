\# Gold Commodity Price Prediction



An independently implemented Python and Flask project for historical gold-price analysis and one-month-ahead forecasting.



\## Features



\- Historical Gold price analysis

\- CSV upload and validation

\- Feature engineering using historical prices

\- Time-series cross-validation

\- Comparison of seven regression models

\- Persistence baseline forecasting

\- ElasticNet model comparison

\- Interactive Flask dashboard

\- Historical price visualizations



\## Technology Stack



\- Python 3.11

\- Flask

\- Pandas and NumPy

\- Scikit-learn

\- XGBoost

\- Matplotlib

\- HTML and CSS



\## Dataset



Source: World Bank Commodity Price Data (The Pink Sheet).



Gold prices are denominated in USD per troy ounce.



Important: The World Bank workbook marks the Gold series with an asterisk. Its footnote states that an asterisk denotes a forecast series. Therefore, this dataset should not be interpreted as a verified live spot-market feed.



See DATA\_SOURCE.md for source details and attribution.



\## Installation



Clone the repository:



&#x20;   git clone https://github.com/Kunal-web3/Gold-Commodity-Price-Prediction.git



&#x20;   cd Gold-Commodity-Price-Prediction



Create a virtual environment:



&#x20;   python -m venv .venv



Activate on Windows:



&#x20;   .\\.venv\\Scripts\\Activate.ps1



Install dependencies:



&#x20;   python -m pip install -r requirements.txt



\## Run the Application



&#x20;   python app.py



Open http://127.0.0.1:5000



\## CSV Format



The application expects:



&#x20;   Date,Gold\_USD\_per\_troy\_oz

&#x20;   2025-01-01,2700

&#x20;   2025-02-01,2750

&#x20;   2025-03-01,2800



At least 13 consecutive monthly observations are required.



\## Model Evaluation



Historical held-out test results:



| Model | MAE | RMSE | MAPE |

|---|---:|---:|---:|

| Persistence Baseline | 60.09 | 96.92 | 2.77% |

| ElasticNet | 63.34 | 100.38 | 2.89% |



The persistence baseline performed better on the held-out test set. It is the primary forecasting benchmark, while ElasticNet is retained as a secondary comparison model.



\## Disclaimer



This project is for educational and analytical purposes. Forecasts are statistical estimates, not guaranteed market prices or investment recommendations.



The project is not affiliated with or endorsed by the World Bank.



\## Author



Kunal Jadhav



GitHub: https://github.com/Kunal-web3

