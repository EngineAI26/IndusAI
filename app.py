"""
Industrial AI — Predictive Maintenance & Time Series Forecasting
A portfolio Streamlit app for a Mechanical Engineer specialized in AI.

Features
--------
1. Synthetic multi-sensor time series (vibration, temperature, pressure, current)
   for a fleet of industrial assets (pumps / motors / compressors).
2. Time series forecasting with Holt-Winters (statsmodels) and a Random Forest
   regressor with lag features.
3. Anomaly detection with Isolation Forest.
4. Remaining Useful Life (RUL) estimation using a degradation index.
5. Live operational KPI dashboard.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Industrial AI — Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Synthetic data generator (industrial sensor fleet)
# ---------------------------------------------------------------------------
ASSETS = {
    "PUMP-101": {"type": "Centrifugal Pump", "site": "Plant A", "base_temp": 65.0, "base_vib": 2.5},
    "MOTOR-204": {"type": "Induction Motor", "site": "Plant A", "base_temp": 72.0, "base_vib": 1.8},
    "COMP-310": {"type": "Air Compressor", "site": "Plant B", "base_temp": 80.0, "base_vib": 3.2},
    "PUMP-415": {"type": "Centrifugal Pump", "site": "Plant B", "base_temp": 60.0, "base_vib": 2.0},
    "MOTOR-528": {"type": "Servo Motor",     "site": "Plant C", "base_temp": 55.0, "base_vib": 1.2},
}


@dataclass
class SimConfig:
    days: int = 90
    freq_minutes: int = 60
    seed: int = 42


@st.cache_data(show_spinner=False)
def generate_fleet_data(cfg: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    end = datetime(2026, 4, 23, 0, 0, 0)
    start = end - timedelta(days=cfg.days)
    idx = pd.date_range(start, end, freq=f"{cfg.freq_minutes}min", inclusive="left")
    n = len(idx)
    hours = np.arange(n)

    rows = []
    for asset_id, meta in ASSETS.items():
        # Daily seasonality (operating shifts) + weekly drift
        daily = 1.5 * np.sin(2 * np.pi * hours / 24) + 0.7 * np.sin(2 * np.pi * hours / 12)
        weekly = 0.5 * np.sin(2 * np.pi * hours / (24 * 7))

        # Slow degradation (linear drift starting ~60% into the window)
        deg_start = int(0.55 * n)
        degradation = np.zeros(n)
        degradation[deg_start:] = np.linspace(0, 1, n - deg_start) ** 1.4

        temp = (
            meta["base_temp"]
            + daily
            + weekly
            + 8.0 * degradation
            + rng.normal(0, 0.6, n)
        )
        vib = (
            meta["base_vib"]
            + 0.25 * daily
            + 1.6 * degradation
            + rng.normal(0, 0.08, n)
        )
        pressure = (
            5.0
            + 0.3 * np.sin(2 * np.pi * hours / 24 + 1.0)
            - 0.4 * degradation
            + rng.normal(0, 0.05, n)
        )
        current = (
            12.0
            + 0.6 * daily
            + 1.1 * degradation
            + rng.normal(0, 0.15, n)
        )

        # Inject a few discrete anomalies
        anomaly_idx = rng.choice(n, size=max(3, n // 400), replace=False)
        vib[anomaly_idx] += rng.uniform(1.5, 3.5, size=anomaly_idx.size)
        temp[anomaly_idx] += rng.uniform(2.5, 6.0, size=anomaly_idx.size)

        df = pd.DataFrame(
            {
                "timestamp": idx,
                "asset_id": asset_id,
                "asset_type": meta["type"],
                "site": meta["site"],
                "temperature_c": temp,
                "vibration_mm_s": vib,
                "pressure_bar": pressure,
                "current_a": current,
            }
        )
        rows.append(df)

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fit_holt_winters(series: pd.Series, seasonal_periods: int, horizon: int):
    series = series.astype(float)
    try:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        ).fit(optimized=True)
        forecast = model.forecast(horizon)
        fitted = model.fittedvalues
        return fitted, forecast, model
    except Exception:
        # Fallback: simple exponential smoothing
        model = ExponentialSmoothing(series, initialization_method="estimated").fit()
        return model.fittedvalues, model.forecast(horizon), model


def make_lag_features(series: pd.Series, lags: int = 24) -> pd.DataFrame:
    df = pd.DataFrame({"y": series.values}, index=series.index)
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    return df.dropna()


@st.cache_data(show_spinner=False)
def fit_random_forest(series: pd.Series, lags: int, horizon: int):
    feats = make_lag_features(series, lags=lags)
    X = feats.drop(columns=["y"])
    y = feats["y"]
    model = RandomForestRegressor(
        n_estimators=200, max_depth=10, n_jobs=-1, random_state=7
    )
    model.fit(X, y)
    in_sample = pd.Series(model.predict(X), index=y.index)

    # Recursive multi-step forecast
    history = list(series.values[-lags:])
    last_idx = series.index[-1]
    step = series.index[-1] - series.index[-2]
    future_idx = pd.date_range(last_idx + step, periods=horizon, freq=step)
    preds = []
    for ts in future_idx:
        feat = {f"lag_{i+1}": history[-(i + 1)] for i in range(lags)}
        feat["hour"] = ts.hour
        feat["dow"] = ts.dayofweek
        x = pd.DataFrame([feat])[X.columns]
        yhat = float(model.predict(x)[0])
        preds.append(yhat)
        history.append(yhat)
    forecast = pd.Series(preds, index=future_idx)
    return in_sample, forecast, model


@st.cache_data(show_spinner=False)
def detect_anomalies(df: pd.DataFrame, contamination: float) -> pd.DataFrame:
    feats = df[["temperature_c", "vibration_mm_s", "pressure_bar", "current_a"]].values
    iso = IsolationForest(
        contamination=contamination, random_state=11, n_estimators=200
    )
    iso.fit(feats)
    df = df.copy()
    df["anomaly_score"] = -iso.score_samples(feats)
    df["is_anomaly"] = iso.predict(feats) == -1
    return df


def compute_health_index(df: pd.DataFrame) -> pd.DataFrame:
    """Composite degradation index (0 = healthy, 1 = failure)."""
    g = df.copy()
    cols = ["temperature_c", "vibration_mm_s", "current_a"]
    norm = (g[cols] - g[cols].min()) / (g[cols].max() - g[cols].min() + 1e-9)
    g["health_index"] = norm.mean(axis=1).rolling(24, min_periods=1).mean()
    return g


def estimate_rul(asset_df: pd.DataFrame, failure_threshold: float = 0.85) -> dict:
    """Project the health index forward and find when it crosses the threshold."""
    g = compute_health_index(asset_df).sort_values("timestamp")
    hi = g["health_index"].values
    ts = g["timestamp"].values
    if len(hi) < 48:
        return {"rul_hours": None, "current_hi": float(hi[-1]), "trend": 0.0}
    recent = hi[-72:]
    x = np.arange(len(recent))
    slope, intercept = np.polyfit(x, recent, 1)
    current_hi = float(recent[-1])
    if slope <= 1e-5:
        return {"rul_hours": None, "current_hi": current_hi, "trend": float(slope)}
    steps_to_fail = (failure_threshold - current_hi) / slope
    if steps_to_fail <= 0:
        return {"rul_hours": 0, "current_hi": current_hi, "trend": float(slope)}
    step_minutes = (pd.Timestamp(ts[-1]) - pd.Timestamp(ts[-2])).total_seconds() / 60.0
    return {
        "rul_hours": float(steps_to_fail * step_minutes / 60.0),
        "current_hi": current_hi,
        "trend": float(slope),
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Industrial AI")
st.sidebar.caption("Predictive maintenance & time series forecasting")

uploaded = st.sidebar.file_uploader(
    "Upload sensor CSV (optional)",
    type=["csv"],
    help="Columns: timestamp, asset_id, temperature_c, vibration_mm_s, pressure_bar, current_a",
)

with st.sidebar.expander("Simulator settings", expanded=False):
    sim_days = st.slider("History (days)", 30, 180, 90, step=15)
    sim_freq = st.selectbox("Sampling interval (minutes)", [15, 30, 60], index=2)
    seed = st.number_input("Random seed", value=42, step=1)

if uploaded is not None:
    data = pd.read_csv(uploaded, parse_dates=["timestamp"])
else:
    data = generate_fleet_data(SimConfig(days=sim_days, freq_minutes=sim_freq, seed=int(seed)))

asset_ids = sorted(data["asset_id"].unique().tolist())
selected_asset = st.sidebar.selectbox("Asset", asset_ids, index=0)

sensor = st.sidebar.selectbox(
    "Primary sensor",
    ["temperature_c", "vibration_mm_s", "pressure_bar", "current_a"],
    index=1,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**  \n"
    "Built by a Mechanical Engineer specialized in AI. "
    "Demonstrates time series forecasting, anomaly detection and "
    "remaining useful life estimation on industrial sensor data."
)


# ---------------------------------------------------------------------------
# Header & KPIs
# ---------------------------------------------------------------------------
st.title("Industrial AI — Predictive Maintenance Suite")
st.caption(
    "Forecast equipment behavior, detect early-stage faults and estimate "
    "remaining useful life across a fleet of rotating assets."
)

asset_df = data[data["asset_id"] == selected_asset].sort_values("timestamp").reset_index(drop=True)
hi_df = compute_health_index(asset_df)
rul = estimate_rul(asset_df)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Asset", selected_asset, ASSETS.get(selected_asset, {}).get("type", "—"))
k2.metric("Samples", f"{len(asset_df):,}")
k3.metric("Health index", f"{rul['current_hi']:.2f}", f"slope {rul['trend']:+.4f}/step")
rul_txt = "—" if rul["rul_hours"] is None else f"{rul['rul_hours']:.0f} h"
k4.metric("Estimated RUL", rul_txt)
k5.metric("Mean vibration", f"{asset_df['vibration_mm_s'].mean():.2f} mm/s")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_forecast, tab_anomaly, tab_rul, tab_data = st.tabs(
    ["Fleet overview", "Forecasting", "Anomaly detection", "Remaining useful life", "Raw data"]
)


# ---------- Fleet overview ----------
with tab_overview:
    st.subheader("Fleet status")
    fleet_summary = []
    for aid in asset_ids:
        sub = data[data["asset_id"] == aid]
        ru = estimate_rul(sub)
        fleet_summary.append(
            {
                "asset_id": aid,
                "type": ASSETS[aid]["type"],
                "site": ASSETS[aid]["site"],
                "avg_temp_c": round(sub["temperature_c"].mean(), 2),
                "avg_vib_mm_s": round(sub["vibration_mm_s"].mean(), 2),
                "health_index": round(ru["current_hi"], 3),
                "rul_hours": None if ru["rul_hours"] is None else round(ru["rul_hours"], 1),
            }
        )
    summary_df = pd.DataFrame(fleet_summary)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    fig = px.bar(
        summary_df.sort_values("health_index", ascending=False),
        x="asset_id",
        y="health_index",
        color="site",
        title="Composite degradation index by asset (higher = more degraded)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Sensor traces — {selected_asset}")
    long_df = asset_df.melt(
        id_vars="timestamp",
        value_vars=["temperature_c", "vibration_mm_s", "pressure_bar", "current_a"],
        var_name="sensor",
        value_name="value",
    )
    fig2 = px.line(long_df, x="timestamp", y="value", facet_row="sensor", height=600)
    fig2.update_yaxes(matches=None)
    st.plotly_chart(fig2, use_container_width=True)


# ---------- Forecasting ----------
with tab_forecast:
    st.subheader(f"Time series forecast — {selected_asset} · {sensor}")

    c1, c2, c3 = st.columns(3)
    horizon = c1.slider("Forecast horizon (hours)", 6, 168, 48)
    test_size = c2.slider("Hold-out window (hours)", 12, 168, 72)
    model_choice = c3.selectbox("Model", ["Holt-Winters", "Random Forest (lag features)"])

    series = asset_df.set_index("timestamp")[sensor].asfreq(f"{sim_freq}min").interpolate()
    if len(series) <= test_size + 48:
        st.warning("Not enough data for the chosen hold-out window.")
    else:
        train = series.iloc[:-test_size]
        test = series.iloc[-test_size:]

        if model_choice == "Holt-Winters":
            seasonal_periods = max(2, int(24 * 60 / sim_freq))
            _, forecast_full, _ = fit_holt_winters(train, seasonal_periods, horizon=test_size + horizon)
            test_pred = forecast_full.iloc[:test_size]
            future = forecast_full.iloc[test_size:]
        else:
            lags = max(6, int(24 * 60 / sim_freq))
            _, forecast_full, _ = fit_random_forest(train, lags=lags, horizon=test_size + horizon)
            test_pred = forecast_full.iloc[:test_size]
            future = forecast_full.iloc[test_size:]

        mae = mean_absolute_error(test.values, test_pred.values)
        rmse = float(np.sqrt(mean_squared_error(test.values, test_pred.values)))
        denom = np.where(np.abs(test.values) < 1e-6, 1e-6, np.abs(test.values))
        mape = float(np.mean(np.abs((test.values - test_pred.values) / denom)) * 100)

        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{mae:.3f}")
        m2.metric("RMSE", f"{rmse:.3f}")
        m3.metric("MAPE", f"{mape:.2f}%")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=train.index, y=train.values, name="Train", line=dict(color="#4C78A8")))
        fig.add_trace(go.Scatter(x=test.index, y=test.values, name="Actual (hold-out)", line=dict(color="#000000")))
        fig.add_trace(go.Scatter(x=test_pred.index, y=test_pred.values, name="Predicted (hold-out)", line=dict(color="#F58518", dash="dash")))
        fig.add_trace(go.Scatter(x=future.index, y=future.values, name=f"Forecast (+{horizon}h)", line=dict(color="#54A24B", dash="dot")))
        fig.update_layout(title=f"{model_choice} forecast", xaxis_title="Time", yaxis_title=sensor, height=520)
        st.plotly_chart(fig, use_container_width=True)


# ---------- Anomaly detection ----------
with tab_anomaly:
    st.subheader(f"Multivariate anomaly detection — {selected_asset}")
    contamination = st.slider("Expected anomaly fraction", 0.005, 0.10, 0.02, step=0.005)
    ad = detect_anomalies(asset_df, contamination=contamination)
    n_anom = int(ad["is_anomaly"].sum())
    st.write(f"Detected **{n_anom}** anomalous samples out of **{len(ad):,}** "
             f"using an Isolation Forest on 4 sensor channels.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ad["timestamp"], y=ad[sensor], mode="lines", name=sensor, line=dict(color="#4C78A8")))
    anom = ad[ad["is_anomaly"]]
    fig.add_trace(go.Scatter(x=anom["timestamp"], y=anom[sensor], mode="markers",
                             name="Anomaly", marker=dict(color="#E45756", size=9, symbol="x")))
    fig.update_layout(height=420, xaxis_title="Time", yaxis_title=sensor)
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(
        ad, x="vibration_mm_s", y="temperature_c", color="is_anomaly",
        color_discrete_map={True: "#E45756", False: "#4C78A8"},
        title="Operating envelope — vibration vs temperature",
        hover_data=["timestamp", "pressure_bar", "current_a", "anomaly_score"],
    )
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Top anomaly events"):
        st.dataframe(
            ad[ad["is_anomaly"]]
            .sort_values("anomaly_score", ascending=False)
            .head(20)[["timestamp", "temperature_c", "vibration_mm_s", "pressure_bar", "current_a", "anomaly_score"]],
            use_container_width=True,
            hide_index=True,
        )


# ---------- RUL ----------
with tab_rul:
    st.subheader(f"Remaining useful life — {selected_asset}")
    threshold = st.slider("Failure threshold (health index)", 0.60, 0.99, 0.85, step=0.01)
    g = compute_health_index(asset_df)

    recent = g.tail(72)
    x = np.arange(len(recent))
    slope, intercept = np.polyfit(x, recent["health_index"].values, 1)

    horizon_steps = 24 * 7  # project one week ahead
    future_x = np.arange(len(recent), len(recent) + horizon_steps)
    future_hi = intercept + slope * future_x
    last_ts = recent["timestamp"].iloc[-1]
    step = recent["timestamp"].iloc[-1] - recent["timestamp"].iloc[-2]
    future_ts = pd.date_range(last_ts + step, periods=horizon_steps, freq=step)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["timestamp"], y=g["health_index"], name="Health index", line=dict(color="#4C78A8")))
    fig.add_trace(go.Scatter(x=future_ts, y=future_hi, name="Projection", line=dict(color="#F58518", dash="dash")))
    fig.add_hline(y=threshold, line_dash="dot", line_color="#E45756",
                  annotation_text=f"Failure threshold {threshold:.2f}")
    fig.update_layout(height=460, xaxis_title="Time", yaxis_title="Health index")
    st.plotly_chart(fig, use_container_width=True)

    rul_dyn = estimate_rul(asset_df, failure_threshold=threshold)
    if rul_dyn["rul_hours"] is None:
        st.success("No degradation trend detected — asset operating within healthy envelope.")
    elif rul_dyn["rul_hours"] == 0:
        st.error("Health index already exceeds the failure threshold. Schedule inspection immediately.")
    else:
        days = rul_dyn["rul_hours"] / 24.0
        st.warning(
            f"Projected to reach failure threshold in **{rul_dyn['rul_hours']:.0f} hours "
            f"(~{days:.1f} days)**. Recommend scheduling maintenance."
        )


# ---------- Raw data ----------
with tab_data:
    st.subheader("Raw sensor data")
    st.dataframe(asset_df, use_container_width=True, hide_index=True)
    csv_buf = io.StringIO()
    asset_df.to_csv(csv_buf, index=False)
    st.download_button(
        "Download CSV",
        data=csv_buf.getvalue(),
        file_name=f"{selected_asset}_sensors.csv",
        mime="text/csv",
    )
