from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from forecasting import ML_MODELS, MODELS, Settings, backtest, forecast, prepare

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def series():
    return prepare(pd.read_csv(ROOT / "data/daily_demand.csv").iloc[:100], "date", "units")


@pytest.mark.parametrize("name", MODELS | ML_MODELS)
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
    for label in ["Run backtest", "Reveal final test", "Forecast future periods"]:
        assert not app.exception and not app.error
        next(b for b in app.button if b.label == label).click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["runs"]) == 4
    assert len(app.session_state["final"]) == 14
    assert any(b.label == "Download forecast" for b in app.get("download_button"))
    app.sidebar.slider[0].set_value(1).run()
    assert not app.session_state["runs"] and app.session_state["final"] is None

def test_arimax_alignment_and_missing_inputs(series):
    x = pd.DataFrame({"promo": np.arange(len(series)) % 2}, index=series.index)
    train = series.iloc[:-7]
    with pytest.raises(ValueError, match="every training and forecast date"):
        forecast(train, 7, "ARIMAX", Settings(), x.iloc[:-1])
    cfg = Settings(order=(0, 0, 0))
    y = series + x.promo * 100
    base = backtest(y, 7, 2, "ARIMAX", cfg, x)
    changed = x.iloc[::-1].copy()
    changed.iloc[:7] = 999
    pd.testing.assert_series_equal(base, backtest(y, 7, 2, "ARIMAX", cfg, changed))
    effect = forecast(y.iloc[:-7], 7, "ARIMAX", cfg, changed) - forecast(y.iloc[:-7], 7, "ARIMAX", cfg, x)
    assert (effect > 0).all()


def test_arimax_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert set(ML_MODELS).isdisjoint(app.multiselect[0].options)
    app.multiselect[0].set_value(["ARIMAX"]).run()
    for label in ["Run backtest", "Reveal final test", "Forecast future periods"]:
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception and not app.error
    assert app.session_state["future"].name == "ARIMAX"
