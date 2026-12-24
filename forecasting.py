"""Single-series forecasts. Each origin receives only its training prefix."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Lecture 3 order: simple methods, exponential smoothing, additional models.
FAMILIES = {
    "Simple methods": ["Mean", "Naive", "Seasonal naive", "Drift"],
    "Exponential smoothing": ["Simple exponential smoothing", "Holt", "Holt with damped trend", "Holt-Winters"],
    "Additional models": ["ARIMA", "SARIMA", "SARIMAX", "Prophet"],
}

MODELS = {
    "Mean": "Average all past observations with equal weights.",
    "Naive": "Repeat the last observation.",
    "Seasonal naive": "Repeat the last value of the same season.",
    "Drift": "Extend the line through the first and last observations.",
    "Simple exponential smoothing": "Average all past observations, with higher weights on recent ones. The forecast is flat.",
    "Holt": "Add a trend to exponential smoothing.",
    "Holt with damped trend": "Add a trend that fades over time.",
    "Holt-Winters": "Add a trend and a season.",
    "ARIMA": "Combine past values and past errors, after taking differences to remove the trend.",
    "SARIMA": "Add seasonal terms to ARIMA.",
    "SARIMAX": "Add external variables, such as a promotion, to SARIMA. The forecast needs their future values.",
    "Prophet": "Decompose the series into a trend, seasonality and holidays. This app fits the trend and one season, without holidays.",
}

FORMULAS = {
    "Mean": r"\hat{y}_{T+h} = \frac{y_1 + \cdots + y_T}{T}",
    "Naive": r"\hat{y}_{T+h} = y_T",
    "Seasonal naive": r"\hat{y}_{T+h} = y_{T+h-m} \quad (h \le m)",
    "Drift": r"\hat{y}_{T+h} = y_T + h\,\frac{y_T - y_1}{T-1}",
    "Simple exponential smoothing": r"\hat{y}_{t+1} = \alpha\, y_t + (1-\alpha)\,\hat{y}_t",
    "Holt": r"\hat{y}_{t+h} = \ell_t + h\, b_t",
    "Holt with damped trend": r"\hat{y}_{t+h} = \ell_t + (\phi + \phi^2 + \cdots + \phi^h)\, b_t, \quad 0 < \phi < 1",
    "Holt-Winters": r"\hat{y}_{t+h} = \ell_t + h\, b_t + s_{t+h-m} \quad (h \le m)",
    "ARIMA": r"y_t = c + \phi_1 y_{t-1} + \cdots + \phi_p y_{t-p} + \theta_1 e_{t-1} + \cdots + \theta_q e_{t-q} + e_t",
    "Prophet": r"y(t) = g(t) + s(t) + h(t) + \varepsilon_t",
}

# Working methods that Lecture 3 does not cover. The app does not offer them.
HIDDEN_MODELS = {
    "Moving average": "Use the mean of the most recent window as a level forecast.",
    "Ridge regression": "Learn a regularized linear combination of recent observations.",
    "Random forest": "Average decision trees trained on past demand.",
    "Gradient boosting": "Fit successive trees to correct errors in lag-based predictions.",
}

ALPHAS = np.arange(1, 101) / 100


@dataclass(frozen=True)
class Settings:
    season: int = 7
    window: int = 7
    order: tuple = (1, 1, 1)
    seasonal: tuple = (1, 0, 0)
    flexibility: float = 0.05
    alpha: float | None = None  # None: keep the value with the smallest squared errors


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


def ses(y, alphas):
    """Next forecast and one-step RMSE for each alpha, starting from the first observation."""
    alphas = np.asarray(alphas, dtype=float)
    values = np.asarray(y, dtype=float)
    prediction = np.full(len(alphas), values[0])
    squared = np.zeros(len(alphas))
    for i, value in enumerate(values):
        if i:  # The first forecast is the starting value, so it has no error to count.
            squared += (value - prediction) ** 2
        prediction = alphas * value + (1 - alphas) * prediction
    return prediction, np.sqrt(squared / max(len(values) - 1, 1))


def best_alpha(y):
    return float(ALPHAS[np.argmin(ses(y, ALPHAS)[1])])


def smoothing_fit(y, name, season):
    return ExponentialSmoothing(y, trend="add", damped_trend=name == "Holt with damped trend",
                                seasonal="add" if name == "Holt-Winters" else None,
                                seasonal_periods=season if name == "Holt-Winters" else None).fit()


def smoothing_parameters(y, name, cfg):
    """Smoothing parameters in the lecture's notation."""
    if name == "Simple exponential smoothing":
        return {"α (level)": cfg.alpha if cfg.alpha is not None else best_alpha(y)}
    params = smoothing_fit(y, name, cfg.season).params
    result = {"α (level)": params["smoothing_level"], "β (trend)": params["smoothing_trend"]}
    if name == "Holt with damped trend":
        result["φ (damping)"] = params["damping_trend"]
    if name == "Holt-Winters":
        result["γ (season)"] = params["smoothing_seasonal"]
    return result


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
    if name in ("Seasonal naive", "Holt-Winters", "Prophet") and len(y) < 2 * s:
        raise ValueError("Use at least two full seasons in the first training window.")
    if name in ("Moving average", "Ridge regression", "Random forest", "Gradient boosting") and cfg.window >= len(y):
        raise ValueError("Shorten the lag window to less than the training length.")
    if name == "Mean":
        result = np.repeat(y.mean(), n)
    elif name == "Naive":
        result = np.repeat(y.iloc[-1], n)
    elif name == "Seasonal naive":
        result = np.resize(y.values[-s:], n)
    elif name == "Drift":
        result = y.iloc[-1] + np.arange(1, n + 1) * (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    elif name == "Moving average":
        result = np.repeat(y.tail(cfg.window).mean(), n)
    elif name == "Simple exponential smoothing":
        alpha = cfg.alpha if cfg.alpha is not None else best_alpha(y)
        result = np.repeat(ses(y, [alpha])[0], n)
    elif name in ("Holt", "Holt with damped trend", "Holt-Winters"):
        result = smoothing_fit(y, name, s).forecast(n)
    elif name in ("ARIMA", "SARIMA", "SARIMAX"):
        train_x, future_x = arimax_inputs(x, y.index, dates) if name == "SARIMAX" else (None, None)
        seasonal = (0, 0, 0, 0)
        if name == "SARIMA" and not any(cfg.seasonal):
            raise ValueError("Choose a seasonal term or use ARIMA.")
        if name != "ARIMA" and any(cfg.seasonal):
            ar, diff, ma = cfg.seasonal
            if len(y) < 2 * s:
                raise ValueError("Use at least two full seasons in the first training window.")
            if (max(ar, ma) + diff) * s > 120:
                raise ValueError("Reduce the seasonal order or use Prophet for long cycles.")
            seasonal = (*cfg.seasonal, s)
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
