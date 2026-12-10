\# Dataset Source and Attribution



\## Primary Source



Publisher: World Bank Prospects Group



Dataset: World Bank Commodity Price Data (The Pink Sheet)



Official webpage:

https://www.worldbank.org/en/research/commodity-markets



Monthly workbook:

https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx



\## Gold Series Details



Commodity: Gold



Unit: USD per troy ounce



Frequency: Monthly



Historical coverage: January 1960 to November 2026

(Workbook downloaded December 2026)



The workbook describes the Gold series as:

Gold spot average of daily rates from June 2025; previously UK 99.5% fine, London afternoon fixing, average of daily rates.



IMPORTANT:

The Gold series is marked with an asterisk in the workbook.

The Description sheet states that an asterisk denotes a forecast series.



Therefore, this project treats the source as a World Bank-reported forecast series, not a verified live spot-market price feed.



\## Data Providers Listed in the Workbook



\- Bloomberg Finance L.P.

\- Kitco.com

\- International Monetary Fund, International Financial Statistics

\- London Bullion Market

\- Metals Week

\- Platts Metals Week

\- Shearson Lehman Brothers, Metal Market Weekly Review

\- Thomson Reuters Datastream

\- World Bank



\## Licence and Attribution



The World Bank's default dataset licence is Creative Commons Attribution 4.0 International (CC BY 4.0), unless a dataset or indicator specifies otherwise.



Attribution:



The World Bank: World Bank Commodity Price Data (The Pink Sheet): Gold series and its listed data sources.



Licence information:

https://data.worldbank.org/summary-terms-of-use



The World Bank's terms also explain that certain third-party datasets may have additional restrictions. Those conditions must be followed where applicable.



This project does not claim or imply endorsement by the World Bank.



\## Data Processing and Modifications



The downloaded monthly workbook was processed to:



1\. Extract the Gold monthly price series.

2\. Convert monthly date identifiers into datetime values.

3\. Clean invalid and missing observations.

4\. Generate a processed CSV dataset.

5\. Create historical lag features.

6\. Calculate monthly returns.

7\. Generate rolling averages and volatility features.

8\. Create seasonal features.

9\. Train and evaluate forecasting models.



The processed data and model outputs are modified analytical products.



\## Project Disclaimer



This project is independently developed for educational and analytical purposes.



Forecasts are statistical estimates and are not guaranteed market prices or investment recommendations.

