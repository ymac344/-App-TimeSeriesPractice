"""Single-series forecasts. Each origin receives only its training prefix."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

MODELS = {
    "Naive": "Repeat the most recent observation.",
    "Seasonal naive": "Repeat the last complete season.",
    "Drift": "Extend the average change from the first observation to the last.",
    "Moving average": "Use the mean of the most recent window as a level forecast.",
    "Simple exponential smoothing": "Estimate the level with more weight on recent observations.",
    "Holt": "Smooth the level and trend separately.",
    "Holt-Winters": "Add a repeating seasonal pattern to Holt's trend.",
    "ARIMA": "Model past values and forecast errors after differencing.",
    "ARIMAX": "Combine known predictors with ARIMA errors. Predictions depend on the future predictor values you supply.",
    "SARIMA": "Add seasonal autoregression, differencing and moving-average terms.",
    "Prophet": "Fit a changing trend and a repeating Fourier seasonal pattern.",
}

ML_MODELS = {
    "Ridge regression": "Learn a regularized linear combination of recent observations.",
    "Random forest": "Average decision trees trained on past demand.",
    "Gradient boosting": "Fit successive trees to correct errors in lag-based predictions.",
}


@dataclass(frozen=True)
class Settings:
    season: int = 7
    window: int = 7
    order: tuple = (1, 1, 1)
    seasonal: tuple = (1, 0, 0)
    flexibility: float = 0.05
    damped: bool = False


def prepare(frame, date, target):
    if date == target or pd.api.types.is_numeric_dtype(frame[date]):
        raise ValueError("Choose a calendar date column and a separate numeric target.")
    index = pd.DatetimeIndex(pd.to_datetime(frame[date], errors="coerce", utc=True)).tz_localize(None)
    values = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    if index.hasnans or not np.isfinite(values).all():
        raise ValueError("Correct missing or invalid dates and target values before fitting.")
    if index.has_duplicates:
        raise ValueError("Use one row per timestamp. Filter to one series or aggregate duplicates.")
    series = pd.Series(values, index=index, name="actual").sort_index()
    if len(series) < 16:
        raise ValueError("Provide at least 16 observations.")
    with pd.option_context("future.infer_freq_returns_offset", True):
        freq = pd.infer_freq(series.index)
    if not freq:
        raise ValueError("Dates must be evenly spaced. Check for missing periods or mixed frequencies.")
    return series.asfreq(freq).rename_axis("date")


def future_dates(y, n):
    return pd.date_range(y.index[-1], periods=n + 1, freq=y.index.freq, name="date")[1:]


def prophet_fit(y, dates, cfg):
    from prophet import Prophet

    model = Prophet(yearly_seasonality=False, weekly_seasonality=False,
                    daily_seasonality=False, uncertainty_samples=0,
                    changepoint_prior_scale=cfg.flexibility)
    # A Fourier cycle in observation steps also works for business days and months.
    def design(index, start):
        frame = pd.DataFrame({"ds": index})
        phase = 2 * np.pi * np.arange(start, start + len(index)) / cfg.season
        for k in range(1, min(3, cfg.season // 2) + 1):
            frame[f"cos{k}"] = np.cos(k * phase)
            if 2 * k != cfg.season:
                frame[f"sin{k}"] = np.sin(k * phase)
        return frame

    train = design(y.index, 0)
    for column in train.columns[1:]:
        model.add_regressor(column, standardize=False)
    model.fit(train.assign(y=y.values))
    return model.predict(design(dates, len(y)))["yhat"].values


def recursive(y, n, name, window):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    models = {"Ridge regression": Ridge(), "Random forest": RandomForestRegressor(random_state=411),
              "Gradient boosting": GradientBoostingRegressor(random_state=411)}
    rows = np.lib.stride_tricks.sliding_window_view(y.values, window + 1)
    model = models[name].fit(rows[:, :-1], rows[:, -1])
    history = y.tolist()
    for _ in range(n):
        history.append(model.predict([history[-window:]])[0])
    return history[-n:]


def arimax_inputs(x, history, dates):
    if x is None or x.empty:
        raise ValueError("Select at least one predictor known in advance.")
    aligned = x.reindex(history.append(dates)).astype(float)
    if not np.isfinite(aligned.values).all():
        raise ValueError("Provide a finite numeric value for each predictor on every training and forecast date.")
    train = aligned.iloc[:len(history)]
    if (train.nunique() < 2).any():
        raise ValueError("Each predictor must vary in the training window.")
    return train, aligned.iloc[len(history):]


def forecast(y, n, name, cfg, x=None):
    dates = future_dates(y, n)
    s = cfg.season
    if name in ("Seasonal naive", "Holt-Winters", "SARIMA", "Prophet") and len(y) < 2 * s:
        raise ValueError("Use at least two full seasons in the first training window.")
    if name in ("Moving average", "Ridge regression", "Random forest", "Gradient boosting") and cfg.window >= len(y):
        raise ValueError("Shorten the lag window to less than the training length.")
    if name == "Naive":
        result = np.repeat(y.iloc[-1], n)
    elif name == "Seasonal naive":
        result = np.resize(y.values[-s:], n)
    elif name == "Drift":
        result = y.iloc[-1] + np.arange(1, n + 1) * (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    elif name == "Moving average":
        result = np.repeat(y.tail(cfg.window).mean(), n)
    elif name in ("Simple exponential smoothing", "Holt", "Holt-Winters"):
        trend = name != "Simple exponential smoothing"
        model = ExponentialSmoothing(y, trend="add" if trend else None,
                                     damped_trend=trend and cfg.damped,
                                     seasonal="add" if name == "Holt-Winters" else None,
                                     seasonal_periods=s)
        result = model.fit().forecast(n)
    elif name in ("ARIMA", "ARIMAX", "SARIMA"):
        train_x, future_x = arimax_inputs(x, y.index, dates) if name == "ARIMAX" else (None, None)
        seasonal = (*cfg.seasonal, s) if name == "SARIMA" else (0, 0, 0, 0)
        if name == "SARIMA":
            ar, diff, ma = cfg.seasonal
            if not any(cfg.seasonal):
                raise ValueError("Choose a seasonal term or use ARIMA.")
            if (max(ar, ma) + diff) * s > 120:
                raise ValueError("Reduce the seasonal order or use Prophet for long cycles.")
        model = ARIMA(y, exog=train_x, order=cfg.order, seasonal_order=seasonal).fit(low_memory=True)
        result = model.forecast(n, exog=future_x)
    elif name == "Prophet":
        result = prophet_fit(y, dates, cfg)
    else:
        result = recursive(y, n, name, cfg.window)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite forecast. Try simpler settings.")
    return pd.Series(np.asarray(result), index=dates, name=name)


def backtest(y, horizon, folds, name, cfg, x=None):
    if len(y) - (folds + 1) * horizon < 8:
        raise ValueError("Leave at least eight observations before validation and test.")
    predictions = []
    for i in range(folds, 0, -1):
        end = len(y) - (i + 1) * horizon
        predictions.append(forecast(y.iloc[:end], horizon, name, cfg, x))
    return pd.concat(predictions)


def scores(actual, prediction):
    errors = prediction - actual.loc[prediction.index]
    return {"MAE": errors.abs().mean(), "RMSE": np.sqrt((errors ** 2).mean()),
            "Bias": errors.mean()}
