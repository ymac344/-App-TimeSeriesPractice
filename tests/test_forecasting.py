from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from forecasting import MODELS, Settings, backtest, forecast, prepare

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def series():
    return prepare(pd.read_csv(ROOT / "data/daily_demand.csv").iloc[:100], "date", "units")


@pytest.mark.parametrize("name", MODELS)
def test_forecasts(series, name):
    result = forecast(series, 10, name, Settings())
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
