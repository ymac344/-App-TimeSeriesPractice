from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from forecasting import (FAMILIES, HIDDEN_MODELS, MODELS, Settings, backtest, best_alpha, forecast, prepare, ses,
                         smoothing_parameters)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def series():
    return prepare(pd.read_csv(ROOT / "data/daily_demand.csv").iloc[:100], "date", "units")


@pytest.mark.parametrize("name", MODELS | HIDDEN_MODELS)
def test_forecasts(series, name):
    x = pd.read_csv(ROOT / "data/daily_demand.csv", parse_dates=["date"], index_col="date")[["promotion"]]
    result = forecast(series, 10, name, Settings(), x)
    assert np.isfinite(result).all()
    assert result.index.equals(pd.date_range("2025-04-11", periods=10))


def test_chronology(series):
    result = backtest(series, 7, 2, "Seasonal naive", Settings())
    assert result.index.equals(series.index[-21:-7])
    np.testing.assert_equal(result.values, series.iloc[-28:-14].values)
    changed = series.copy()
    changed.iloc[-7:] = -1000
    pd.testing.assert_series_equal(result, backtest(changed, 7, 2, "Seasonal naive", Settings()))


def test_invalid_series(series):
    raw = series.reset_index()
    for invalid in [raw.drop(5), pd.concat([raw, raw]), raw.assign(actual=np.nan)]:
        with pytest.raises(ValueError):
            prepare(invalid, "date", "actual")


def test_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    for label in ["Compare on validation data", "Reveal final test", "Forecast future periods"]:
        assert not app.exception and not app.error
        next(b for b in app.button if b.label == label).click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["runs"]) == 6
    assert len(app.session_state["final"]) == 14
    assert any(b.label == "Download forecast" for b in app.get("download_button"))
    app.sidebar.slider[0].set_value(2).run()
    assert not app.session_state["runs"] and app.session_state["final"] is None

def test_arimax_alignment_and_missing_inputs(series):
    x = pd.DataFrame({"promo": np.arange(len(series)) % 2}, index=series.index)
    train = series.iloc[:-7]
    with pytest.raises(ValueError, match="every training and forecast date"):
        forecast(train, 7, "SARIMAX", Settings(), x.iloc[:-1])
    cfg = Settings(order=(0, 0, 0), seasonal=(0, 0, 0))
    y = series + x.promo * 100
    base = backtest(y, 7, 2, "SARIMAX", cfg, x)
    changed = x.iloc[::-1].copy()
    changed.iloc[:7] = 999
    pd.testing.assert_series_equal(base, backtest(y, 7, 2, "SARIMAX", cfg, changed))
    effect = forecast(y.iloc[:-7], 7, "SARIMAX", cfg, changed) - forecast(y.iloc[:-7], 7, "SARIMAX", cfg, x)
    assert (effect > 0).all()


def test_arimax_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert set(HIDDEN_MODELS).isdisjoint(app.multiselect[0].options)
    app.multiselect[0].set_value(["SARIMAX"]).run(timeout=120)
    for label in ["Compare on validation data", "Reveal final test", "Forecast future periods"]:
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception and not app.error
    assert app.session_state["future"].name == "SARIMAX"


def test_lecture_numeric_example():
    y = pd.Series([100, 120, 110, 130, 120, 140], dtype=float,
                  index=pd.date_range("2027-01-04", periods=6, freq="W-MON"))
    cfg = Settings(season=2, alpha=0.4)
    expected = {"Mean": 120, "Naive": 140, "Seasonal naive": 120, "Drift": 148, "Simple exponential smoothing": 127.0}
    for name, value in expected.items():
        assert round(forecast(y, 1, name, cfg).iloc[0], 1) == value
    steps = [round(ses(y.iloc[:n], [0.4])[0][0], 1) for n in range(1, 7)]
    assert steps == [100, 108, 108.8, 117.3, 118.4, 127.0]


def test_smoothing(series):
    assert [name for names in FAMILIES.values() for name in names] == list(MODELS)
    name = "Simple exponential smoothing"
    naive = forecast(series, 5, "Naive", Settings())
    np.testing.assert_allclose(forecast(series, 5, name, Settings(alpha=1.0)), naive)
    assert smoothing_parameters(series, name, Settings()) == {"α (level)": best_alpha(series)}
    damped = smoothing_parameters(series, "Holt with damped trend", Settings())
    assert 0 < damped["φ (damping)"] < 1
    # Each step ahead adds less trend.
    steps = forecast(series, 10, "Holt with damped trend", Settings()).diff().dropna().abs()
    assert (steps.diff().dropna() <= 1e-9).all()


def test_airline_app_with_every_method_and_rolling_windows():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    app.sidebar.radio[0].set_value("Airline passengers").run()
    app.sidebar.slider[0].set_value(2).run()
    app.multiselect[0].set_value([name for name in MODELS if name != "SARIMAX"]).run()
    next(b for b in app.button if b.label == "Compare on validation data").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["runs"]) == len(MODELS) - 1
    assert all(len(run) == 24 for run in app.session_state["runs"].values())
