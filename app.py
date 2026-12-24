"""Run with streamlit run app.py."""
from pathlib import Path
import warnings

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from branding import BANNER, STYLES, NAVY, BLUE
from forecasting import MODELS, Settings, backtest, forecast, future_dates, prepare, scores

ROOT = Path(__file__).parent
st.set_page_config(page_title="TimeSeriesPractice", page_icon="📈", layout="wide")
st.html(STYLES)
st.html(BANNER)
state = st.session_state


def chart(actual, predictions=None):
    fig = go.Figure()
    fig.add_scatter(x=actual.index, y=actual, name="Observed", line=dict(color=NAVY, width=2))
    palette = [BLUE, "#D57A00", "#008678", "#9345BC", "#B33F62"]
    for i, (name, series) in enumerate((predictions or {}).items()):
        fig.add_scatter(x=series.index, y=series, name=name,
                        line=dict(color=palette[i % len(palette)], dash="dash" if i >= 5 else "solid"))
    fig.update_layout(height=330, hovermode="x unified", margin=dict(l=5, r=5, t=5, b=5),
                      legend=dict(orientation="h", y=-0.22), yaxis_title=str(target))
    st.plotly_chart(fig, width="stretch")


def download(label, frame, filename):
    st.download_button(label, frame.to_csv(), filename, "text/csv", on_click="ignore")


with st.sidebar:
    st.image(ROOT / "static/urochester-simon-white.svg", width=224)
    st.markdown("### 1 · Choose a series")
    source = st.radio("Data source", ["Daily demand", "Upload CSV or Excel"])
    if source == "Daily demand":
        data = pd.read_csv(ROOT / "data/daily_demand.csv")
        st.caption("365 simulated days of unit sales. Try ARIMAX with the planned promotion flag.")
        st.download_button("Download example", data.to_csv(index=False), "daily_demand.csv")
    else:
        file = st.file_uploader("One row per timestamp", type=["csv", "xlsx"])
        if not file:
            st.stop()
        try:
            data = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
        except Exception as exc:
            st.error(f"Could not read the file. {exc}")
            st.stop()
    if len(data.columns) < 2:
        st.error("Include a date and a numeric target.")
        st.stop()
    date = st.selectbox("Timestamp", data.columns)
    target = st.selectbox("Forecast target", [c for c in data if c != date])
    try:
        y = prepare(data, date, target)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        st.stop()

    st.markdown("### 2 · Plan the backtest")
    folds = st.slider("Validation windows", 1, 5, 2)
    limit = min(365, (len(y) - 8) // (folds + 1))
    horizon = st.number_input("Periods per window", 1, limit, min(14, limit))
    training = y.iloc[:-(folds + 1) * horizon]
    freq = y.index.freqstr
    default = {"D": 7, "B": 5, "h": 24, "W": 52, "M": 12, "Q": 4}.get(freq[0], 7)
    season = st.number_input("Observations per season", 2, 365, min(default, len(training) // 2),
                             help="For weekly patterns in daily data use 7. For annual patterns in monthly data use 12.")
    st.caption("The final window stays hidden during comparison. Changing settings clears results. A previously viewed test is no longer independent.")

st.subheader("Training history")
a, b, c, d = st.columns(4)
a.metric("First training window", f"{len(training):,}")
b.metric("Validation", f"{folds} × {horizon}")
c.metric("Final test", horizon)
d.metric("Frequency", freq)
chart(training)
st.caption(f"Initial cutoff {training.index[-1]} · Final test starts {y.index[-horizon]}. Each validation step adds the preceding window to training.")
with st.expander("Inspect trend and seasonality"):
    st.line_chart(pd.DataFrame({"Observed": training, "Trailing mean": training.rolling(season).mean()}))
    st.caption("High correlation near the seasonal lag suggests a repeating pattern. Trends can also raise correlation.")
    lags = range(1, min(season * 2, len(training) // 2, 120) + 1)
    st.bar_chart(pd.Series([training.autocorr(i) for i in lags], index=lags, name="Autocorrelation"))

st.subheader("Compare forecasts")
selected = st.multiselect("Models", list(MODELS), default=["Seasonal naive", "Holt-Winters", "ARIMA", "Prophet"])
x = None
if "ARIMAX" in selected:
    available = [c for c in data.select_dtypes(include="number") if c not in (date, target)]
    st.caption("Use only predictors available at each forecast origin, such as a planned promotion. Realized future values can make a backtest misleading.")
    predictors = st.multiselect("ARIMAX predictors", available,
                                default=["promotion"] if source == "Daily demand" and "promotion" in available else [])
    if predictors:
        x = data[predictors].copy()
        x.index = pd.DatetimeIndex(pd.to_datetime(data[date], utc=True)).tz_localize(None)
        x = x.sort_index()
    else:
        st.info("ARIMAX needs a numeric column in addition to the date and target. Other models can run without it.")
with st.expander("Model settings and explanations"):
    for name in selected:
        st.markdown(f"**{name}** · {MODELS[name]}")
    def order(labels, defaults):
        return tuple(col.number_input(label, 0, maximum, value)
                     for col, label, value, maximum in zip(st.columns(3), labels, defaults, (4, 2, 4)))

    st.markdown("**ARIMA, ARIMAX and SARIMA**")
    regular = order(["Autoregression (p)", "Differences (d)", "Moving average (q)"], (1, 1, 1))
    seasonal = order(["Seasonal AR (P)", "Seasonal differences (D)", "Seasonal MA (Q)"], (1, 0, 0))
    flexibility = st.select_slider("Prophet trend flexibility", [0.001, 0.01, 0.05, 0.1, 0.5], 0.05)
    damped = st.checkbox("Dampen the Holt and Holt-Winters trends")
    window = st.number_input("Moving average window", 1, len(training)-1, min(season, len(training)-1))
cfg = Settings(season, window, regular, seasonal, flexibility, damped)
signature = (y.to_csv(), None if x is None else x.to_csv(), target, horizon, folds, cfg, tuple(selected))
if state.get("signature") != signature:
    state.signature = signature
    state.runs = {}
    state.final = None
    state.future = None
    state.issues = []

if st.button("Run backtest", type="primary", disabled=not selected):
    state.runs, state.issues, state.final, state.future = {}, [], None, None
    for name in selected:
        with st.spinner(f"Backtesting {name}…"), warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
            try:
                state.runs[name] = backtest(y, horizon, folds, name, cfg, x)
            except Exception as exc:
                state.issues.append(f"{name} failed. {exc}")
            state.issues.extend(dict.fromkeys(f"{name} · {note.message}" for note in notes))

for issue in state.issues:
    st.warning(issue)
if not state.runs:
    st.stop()
table = pd.DataFrame({name: scores(y, pred) for name, pred in state.runs.items()}).T.sort_values("MAE")
st.dataframe(table.style.format("{:.2f}"), width="stretch")
st.caption("Lower MAE means smaller typical absolute errors. RMSE penalizes large misses more. Positive bias means overforecasting.")
validation = y.loc[next(iter(state.runs.values())).index]
chart(validation, state.runs)
comparison = pd.DataFrame({"Observed": validation, **state.runs})
comparison.insert(0, "Window", [i + 1 for i in range(folds) for _ in range(horizon)])
download("Download validation predictions", comparison, "validation.csv")

st.subheader("Final test and future demand")
chosen = st.selectbox("Model to take forward", table.index, disabled=state.final is not None)
if state.final is None:
    st.caption("Choose once using validation. The final test estimates accuracy on unseen dates.")
    if st.button("Reveal final test", type="primary"):
        try:
            state.final = forecast(y.iloc[:-horizon], horizon, chosen, cfg, x)
        except Exception as exc:
            st.error(f"Final fit failed. {exc}")
            st.stop()
        st.rerun()
    st.stop()
test = state.final
metrics = scores(y, test)
for col, (label, value) in zip(st.columns(3), metrics.items()):
    col.metric("Test " + label, f"{value:.2f}")
chart(y.iloc[-horizon:], {test.name: test})
download("Download test results", pd.DataFrame({"Observed": y.loc[test.index], test.name: test,
         "Error": test - y.loc[test.index]}), "test.csv")
steps = st.number_input("Future periods", 1, 365, horizon)
st.caption(f"{test.name} will refit on all {len(y)} observations, including the final test.")
scenario = None
if test.name == "ARIMAX":
    st.markdown("**Future predictor values**")
    example = source == "Daily demand"
    st.caption("Edit the promotion plan below. Zero means no promotion." if example else
               "Enter or paste one row of known predictor values per future date.")
    plan = pd.DataFrame(0.0 if example else float("nan"), index=future_dates(y, steps), columns=x.columns)
    edited = st.data_editor(plan, disabled=["_index"], width="stretch")
    scenario = pd.concat([x, edited])
    if state.get("plan") != edited.to_csv():
        state.future = None
        state.plan = edited.to_csv()
if st.button("Forecast future periods", type="primary"):
    try:
        state.future = forecast(y, steps, test.name, cfg, scenario)
    except Exception as exc:
        st.error(f"Forecast failed. {exc}")
        st.stop()
if state.future is not None and len(state.future) == steps:
    future = state.future
    chart(y.tail(max(3 * season, steps)), {test.name: future})
    st.dataframe(future.to_frame(), width="stretch")
    download("Download forecast", future, "forecast.csv")
