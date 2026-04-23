# Industrial AI — Predictive Maintenance & Time Series Forecasting

A Streamlit application demonstrating time series forecasting, anomaly
detection, and Remaining Useful Life (RUL) estimation on a synthetic fleet of
rotating industrial assets (pumps, motors, compressors). 

## Features

- **Fleet overview** — KPIs, degradation ranking, multi-sensor traces.
- **Forecasting** — Holt-Winters and Random Forest (with lag features) time
  series forecasts, with hold-out MAE / RMSE / MAPE metrics.
- **Anomaly detection** — Isolation Forest on the multivariate sensor stream.
- **Remaining Useful Life** — composite health-index projection vs failure
  threshold, returning RUL in hours / days.
- **Raw data** — table view with CSV export.
- Accepts uploaded sensor CSVs with columns:
  `timestamp, asset_id, temperature_c, vibration_mm_s, pressure_bar, current_a`.

## Stack

- Python 3.11
- Streamlit
- scikit-learn, statsmodels
- pandas, numpy, plotly


