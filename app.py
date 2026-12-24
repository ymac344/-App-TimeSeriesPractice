"""Run with streamlit run app.py."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

from branding import BANNER, STYLES, NAVY, BLUE
from forecasting import (ALPHAS, FAMILIES, FORMULAS, MODELS, Settings, backtest, best_alpha, forecast,
                         future_dates, prepare, scores, ses, smoothing_parameters)

ROOT = Path(__file__).parent
st.set_page_config(page_title="TimeSeriesPractice", page_icon="📈", layout="wide")
st.html(STYLES)
st.html(BANNER)
state = st.session_state
SES = "Simple exponential smoothing"
PALETTE = [BLUE, "#D57A00", "#008678", "#9345BC", "#B33F62", "#5F6B7A", "#7A4B14", "#2E9E2E"]
# The colors of the training, validation and test sets in the slides.
SETS = {"Training": "#8FCF9B", "Validation": "#FFD82B", "Final test": "#8C8C8C"}
EXAMPLES = {
    "Daily demand": ("daily_demand.csv", "365 simulated days of unit sales. Try SARIMAX with the planned promotion flag."),
    "Airline passengers": ("airline_passengers.csv", "The example from the lecture: monthly passengers in thousands, 1949 to 1960."),
}


def chart(actual, predictions=None):
    fig = go.Figure()
    fig.add_scatter(x=actual.index, y=actual, name="Observed", line=dict(color=NAVY, width=2))
    for name, series in (predictions or {}).items():
        i = list(MODELS).index(name)
        fig.add_scatter(x=series.index, y=series, name=name,
                        line=dict(color=PALETTE[i % len(PALETTE)], dash="dash" if i >= len(PALETTE) else "solid"))
    fig.update_layout(height=330, hovermode="x unified", margin=dict(l=5, r=5, t=5, b=5),
                      legend=dict(orientation="h", y=-0.22), yaxis_title=str(target))
    st.plotly_chart(fig, width="stretch")


def show(fig, height=330, **layout):
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=25, b=5), **layout)
    st.plotly_chart(fig, width="stretch")


def split_chart(training, y, horizon, folds):
    """The three sets on the time axis. Only training values are drawn."""
    fig = go.Figure()
    fig.add_scatter(x=training.index, y=training, name="Observed", line=dict(color=NAVY, width=2))
    starts = [y.index[0], *(y.index[-(i + 1) * horizon] for i in range(folds, 0, -1)), y.index[-horizon], y.index[-1]]
    names = ["Training", *["Validation"] * folds, "Final test"]
    for i, name in enumerate(names):
        label = f"Validation {i}" if name == "Validation" and folds > 1 else name
        fig.add_vrect(x0=starts[i], x1=starts[i + 1], fillcolor=SETS[name], opacity=0.35, layer="below",
                      line=dict(color="white", width=1))
        # Narrow neighboring sets get labels at alternating heights.
        fig.add_annotation(x=starts[i] + (starts[i + 1] - starts[i]) / 2, y=1.0 if i % 2 == 0 else 1.09,
                           yref="paper", yanchor="bottom", text=label, showarrow=False)
    fig.update_layout(height=330, margin=dict(l=5, r=5, t=55, b=5), showlegend=False, yaxis_title=str(target))
    st.plotly_chart(fig, width="stretch")


def seasonal_chart(training, season, freq):
    """The same data folded by season, with one line per season."""
    index = training.index
    if freq == "D" and season == 7:
        position, labels = index.day_of_week, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    elif freq[0] == "M" and season == 12:
        position, labels = index.month - 1, ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    else:
        position, labels = np.arange(len(index)) % season, [str(i + 1) for i in range(season)]
    position = np.asarray(position)
    group = np.cumsum(np.r_[0, np.diff(position) < 0])
    fig = go.Figure()
    last = max(group[-1], 1)
    for k in range(group[-1] + 1):
        part = training[group == k]
        fig.add_scatter(x=position[group == k], y=part, mode="lines", showlegend=False,
                        name=f"from {part.index[0]:%Y-%m-%d}",
                        line=dict(color=BLUE, width=1.2), opacity=0.15 + 0.6 * k / last)
    average = training.groupby(position).mean()
    fig.add_scatter(x=average.index, y=average, name="Average", line=dict(color="#D57A00", width=3))
    if season <= 31:
        fig.update_xaxes(tickvals=list(range(season)), ticktext=labels)
    show(fig, yaxis_title=str(target), xaxis_title="Period in the season", legend=dict(orientation="h", y=1.12))


def autocorrelation_chart(training, season):
    lags = min(season * 2, len(training) // 2, 120)
    values = acf(training, nlags=lags)[1:]
    x = np.arange(1, len(values) + 1)
    colors = ["#D57A00" if lag % season == 0 else BLUE for lag in x]
    fig = go.Figure(go.Bar(x=x, y=values, marker_color=colors, name="Autocorrelation"))
    bound = 1.96 / np.sqrt(len(training))
    for level in (bound, -bound):
        fig.add_hline(y=level, line=dict(color=NAVY, dash="dash", width=1))
    show(fig, xaxis_title="Lag k", yaxis_title="Correlation of y(t) with y(t−k)")


def decomposition_chart(training, season):
    parts = seasonal_decompose(training, model="additive", period=season)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    for row, (name, values) in enumerate({"Observed": training, "Trend": parts.trend, "Season": parts.seasonal,
                                          "Remainder": parts.resid}.items(), 1):
        fig.add_scatter(x=values.index, y=values, name=name, line=dict(color=NAVY if row == 1 else BLUE, width=1.5),
                        row=row, col=1)
        fig.update_yaxes(title_text=name, row=row, col=1)
    show(fig, height=560, showlegend=False)


def download(label, frame, filename):
    st.download_button(label, frame.to_csv(), filename, "text/csv", on_click="ignore")


with st.sidebar:
    st.image(ROOT / "static/urochester-simon-white.svg", width=224)
    st.markdown("### 1 · Choose a series")
    source = st.radio("Data source", [*EXAMPLES, "Upload CSV or Excel"])
    if source in EXAMPLES:
        filename, description = EXAMPLES[source]
        data = pd.read_csv(ROOT / "data" / filename)
        st.caption(description)
        st.download_button("Download example", data.to_csv(index=False), filename)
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

    st.markdown("### 2 · Split the data")
    freq = y.index.freqstr
    folds = st.slider("Validation windows", 1, 5, 1,
                      help="One window is the training, validation and test split from the lecture. "
                           "With more windows, the model is refitted before each one, and the errors are pooled.")
    limit = min(365, (len(y) - 8) // (folds + 1))
    usual = {"M": 12, "Q": 4}.get(freq[0], 14)
    horizon = st.number_input("Periods per window (h)", 1, limit, min(usual, limit))
    training = y.iloc[:-(folds + 1) * horizon]
    default = {"D": 7, "B": 5, "h": 24, "W": 52, "M": 12, "Q": 4}.get(freq[0], 7)
    season = st.number_input("Periods in a season (m)", 2, 365, min(default, len(training) // 2),
                             help="For weekly patterns in daily data use 7. For annual patterns in monthly data use 12.")
    st.caption("The final test stays hidden while you compare methods. Changing settings clears the results.")

st.subheader("2 · Split the data")
a, b, c, d = st.columns(4)
a.metric("Training", f"{len(training):,}")
b.metric("Validation", f"{folds} × {horizon}" if folds > 1 else horizon)
c.metric("Final test", horizon)
d.metric("Frequency", freq)
split_chart(training, y, horizon, folds)
st.caption("The split follows time: train on the past, validate and test on later periods."
           + (" After each validation window, its data joins the training set." if folds > 1 else ""))

st.subheader("3 · Analyze the series")
time_tab, season_tab, correlation_tab, parts_tab = st.tabs(
    ["Time plot", "Seasonal plot", "Autocorrelation", "Decomposition"])
with time_tab:
    fig = go.Figure()
    fig.add_scatter(x=training.index, y=training, name="Observed", line=dict(color=NAVY, width=1.5))
    fig.add_scatter(x=training.index, y=training.rolling(season).mean(), name=f"Average of the last {season} periods",
                    line=dict(color="#D57A00", width=2.5))
    show(fig, yaxis_title=str(target), legend=dict(orientation="h", y=1.12))
    st.caption("Do you see a trend, seasonality or cycles? Seasonality has a fixed and known period. Cycles do not. "
               "Averaging over a full season cancels the seasonality.")
with season_tab:
    seasonal_chart(training, season, freq)
    st.caption("The same data, folded by season: one line per season, with recent seasons darker. "
               "Lines with a similar shape suggest seasonality.")
with correlation_tab:
    autocorrelation_chart(training, season)
    st.caption("Can the past help predict the future? Bars outside the dashed lines are significant. "
               "Orange bars compare each period with the same season before. A trend also raises the correlations.")
with parts_tab:
    if len(training) < 2 * season:
        st.info("The decomposition needs at least two full seasons of training data.")
    else:
        decomposition_chart(training, season)
        st.latex(r"y_t = T_t + S_t + R_t")
        st.caption("Classical decomposition. The trend is an average over a full season. The season is the average of "
                   "what remains for each period of the season, and the rest is the remainder. Compare the scales.")

st.subheader("4 · Compare methods")
selected = st.multiselect("Methods", list(MODELS), default=[*FAMILIES["Simple methods"], SES, "Holt-Winters"],
                          help="In the order of the lecture. The simple methods are also good benchmarks.")
x = None
if "SARIMAX" in selected:
    available = [c for c in data.select_dtypes(include="number") if c not in (date, target)]
    st.caption("Use only predictors available at each forecast origin, such as a planned promotion. Realized future values can make a backtest misleading.")
    predictors = st.multiselect("SARIMAX predictors", available,
                                default=["promotion"] if source == "Daily demand" and "promotion" in available else [])
    if predictors:
        x = data[predictors].copy()
        x.index = pd.DatetimeIndex(pd.to_datetime(data[date], utc=True)).tz_localize(None)
        x = x.sort_index()
    else:
        st.info("SARIMAX needs a numeric column in addition to the date and target. Other models can run without it.")
with st.expander("Methods and formulas"):
    for family, names in FAMILIES.items():
        if chosen_names := [name for name in names if name in selected]:
            st.markdown(f"#### {family}")
            for name in chosen_names:
                st.markdown(f"**{name}** · {MODELS[name]}")
                if name in FORMULAS:
                    st.latex(FORMULAS[name])
    st.caption("y: observations. ŷ: forecasts. T: last period in the training set. h: periods ahead. m: periods in a season. "
               "ℓ, b and s: level, trend and season, each updated every period by exponential smoothing. "
               "e: errors. For more than one season ahead, the last season repeats.")

alpha = None
if SES in selected:
    with st.expander("Exponential smoothing: which α?"):
        automatic = best_alpha(training)
        if st.radio("Choose α", ["Smallest squared errors on the training data", "Set it myself"],
                    horizontal=True) == "Set it myself":
            alpha = st.slider("α", 0.05, 1.0, 0.4, 0.05)
        shown = automatic if alpha is None else alpha
        left, right = st.columns(2)
        with left:
            st.markdown("**Error for each α** (RMSE, one period ahead, training data)")
            errors = ses(training, ALPHAS)[1]
            fig = go.Figure(go.Scatter(x=ALPHAS, y=errors, line=dict(color=BLUE), name="RMSE"))
            fig.add_scatter(x=[shown], y=ses(training, [shown])[1], mode="markers",
                            marker=dict(color="#D57A00", size=12), name=f"α = {shown:.2f}")
            show(fig, height=280, xaxis_title="α", yaxis_title="RMSE", legend=dict(orientation="h", y=1.15))
        with right:
            st.markdown("**Weight of each past observation**")
            weights = {f"α = {v:.2f}": [v * (1 - v) ** j for j in range(6)]
                       for v in sorted({0.2, 0.4, 0.6, 0.8, shown})}
            rows = ["y(T)", *[f"y(T−{j})" for j in range(1, 6)]]
            st.dataframe(pd.DataFrame(weights, index=rows).style.format("{:.4f}"), width="stretch")
        st.caption(f"The smallest error is at α = {automatic:.2f}. With α = 1 we get the naive method. "
                   "With α close to 0, the forecast barely moves. The first forecast is the first observation.")

with st.expander("Settings for ARIMA and Prophet"):
    def order(labels, defaults):
        return tuple(col.number_input(label, 0, maximum, value)
                     for col, label, value, maximum in zip(st.columns(3), labels, defaults, (4, 2, 4)))

    st.markdown("**ARIMA, SARIMA and SARIMAX**")
    regular = order(["Past values (p)", "Differences (d)", "Past errors (q)"], (1, 1, 1))
    seasonal = order(["Seasonal past values (P)", "Seasonal differences (D)", "Seasonal past errors (Q)"], (1, 0, 0))
    st.caption("P, D and Q apply to SARIMA and SARIMAX. ARIMA ignores them.")
    flexibility = st.select_slider("Prophet trend flexibility", [0.001, 0.01, 0.05, 0.1, 0.5], 0.05)
cfg = Settings(season=season, order=regular, seasonal=seasonal, flexibility=flexibility, alpha=alpha)
signature = (y.to_csv(), None if x is None else x.to_csv(), target, horizon, folds, cfg, tuple(selected))
if state.get("signature") != signature:
    state.signature = signature
    state.runs = {}
    state.final = None
    state.future = None
    state.issues = []
    state.parameters = {}

if st.button("Compare on validation data", type="primary", disabled=not selected):
    state.runs, state.issues, state.final, state.future, state.parameters = {}, [], None, None, {}
    for name in selected:
        with st.spinner(f"Fitting {name}…"), warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
            try:
                state.runs[name] = backtest(y, horizon, folds, name, cfg, x)
                if name in FAMILIES["Exponential smoothing"]:
                    state.parameters[name] = smoothing_parameters(training, name, cfg)
            except Exception as exc:
                state.issues.append(f"{name} failed. {exc}")
            state.issues.extend(dict.fromkeys(f"{name} · {note.message}" for note in notes))

for issue in state.issues:
    st.warning(issue)
if not state.runs:
    st.stop()
table = pd.DataFrame({name: scores(y, pred) for name, pred in state.runs.items()}).T.sort_values("MAE")
st.dataframe(table.style.format("{:.2f}"), width="stretch",
             column_config={"_index": st.column_config.Column("Method", width=240)})
st.caption("Lower MAE means smaller typical absolute errors. RMSE penalizes large misses more. Positive bias means overforecasting.")
simple = [name for name in table.index if name in FAMILIES["Simple methods"]]
others = [name for name in table.index if name not in simple]
if simple and others:
    st.markdown(f"**Benchmark:** the best simple method is {simple[0]}, with MAE {table.MAE[simple[0]]:.2f}. "
                f"The best other method is {others[0]}, with MAE {table.MAE[others[0]]:.2f}.")
validation = y.loc[next(iter(state.runs.values())).index]
chart(validation, state.runs)
comparison = pd.DataFrame({"Observed": validation, **state.runs})
comparison.insert(0, "Window", [i + 1 for i in range(folds) for _ in range(horizon)])
if state.parameters:
    with st.expander("Estimated smoothing parameters"):
        st.dataframe(pd.DataFrame(state.parameters).T.style.format("{:.3f}", na_rep=""), width="stretch",
                     column_config={"_index": st.column_config.Column("Method", width=240)})
        st.caption("Estimated on the training data. The software keeps the values with the smallest squared errors, "
                   "unless you set α yourself.")
download("Download validation predictions", comparison, "validation.csv")

st.subheader("5 · Final test")
chosen = st.selectbox("Method to take forward", table.index, disabled=state.final is not None)
if state.final is None:
    st.caption("Choose one method using the validation errors. It is refitted on the training and validation data, then tested once.")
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
st.caption(f"Validation MAE was {table.MAE[test.name]:.2f}. Is the test error similar? If not, examine the data: did something change?")
chart(y.iloc[-horizon:], {test.name: test})
download("Download test results", pd.DataFrame({"Observed": y.loc[test.index], test.name: test,
         "Error": test - y.loc[test.index]}), "test.csv")
st.subheader("6 · Forecast the future")
steps = st.number_input("Future periods", 1, 365, horizon)
st.caption(f"{test.name} will refit on all {len(y)} observations, including the final test.")
scenario = None
if test.name == "SARIMAX":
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
