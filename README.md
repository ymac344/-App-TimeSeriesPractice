# TimeSeriesPractice

A no-code Streamlit forecasting lab for OMG411 Supply Chain Analytics at the University of Rochester’s Simon Business School.

## First exercise

1. Start with **Daily demand**, a [synthetic year of sales](data/daily_demand.csv). Keep two 14-day validation windows and a weekly season of seven days.
2. Inspect the training chart and autocorrelation. Decide whether repeating last week looks like a useful baseline.
3. Choose **Run backtest**. Compare seasonal naive, Holt-Winters, ARIMA and Prophet. Look for systematic overforecasting and large misses. Add SARIMA or change the settings to test a hypothesis.
4. Pick one model and **Reveal final test**. Compare its error with validation. After seeing this window, treat further experiments on the same data as exploratory.
5. Select **Forecast future periods** to refit on all observed data. Download the forecasts before refreshing. Results live in the Streamlit session.

## Data and evaluation

Upload CSV or XLSX with one series, unique regular timestamps and a finite numeric target. Use ISO dates or Excel dates. The app sorts timestamps, normalizes them to UTC and rejects gaps or duplicates. Aggregate transactions into regular periods first. Only ARIMAX uses additional columns. All other models use dates and target history.

With horizon H and K validation windows, the first fit uses all but the final (K + 1) × H observations. Each new fit adds the previous H actual observations to training. The final H are reserved for testing. Scores pool all validation dates. MAE and RMSE are in target units. Bias is forecast minus observed, averaged across dates.

## Methods

- **Baselines** include naive, seasonal naive, drift and a fixed trailing mean.
- **Exponential smoothing** includes level-only, Holt trend and additive Holt-Winters. Both trend models support damping.
- **ARIMA and SARIMA** expose p, d, q and seasonal P, D, Q. The seasonal period comes from the sidebar. For a weekly cycle in daily data, try (1,1,1) with seasonal (1,0,0,7).
- **ARIMAX** fits regression with ARIMA errors using the same p, d, q controls. Select numeric predictors available in advance at every forecast origin. Try comparing ARIMA with ARIMAX using the example promotion schedule. Backtests use recorded predictor values for each forecast date, so selecting information unavailable at the time leaks future information. For future forecasts, enter or paste planned values into the dated grid. The example starts with no promotions. Change a few entries to 1 and rerun to explore a different scenario.
- **Prophet** fits a piecewise linear trend with adjustable changepoint prior scale. Fourier regressors encode the chosen cycle in observation steps, including monthly or business-day data. Automatic calendar seasonalities are disabled.

### Retained ML code

Ridge regression, random forest and gradient boosting are hidden from the model picker. Their implementations and tests remain in place. Unlike the original feature-based workflow, they learn from a window of past targets and recursively use prior predictions. To restore them, import `ML_MODELS` in `app.py`, merge it into `MODELS` before rendering the picker and relabel the moving average window to indicate it also controls the ML lag count.

The app produces point forecasts. Check for implausible values, including negative demand, before using results.

## Run locally

Tested with Python 3.14 on Linux. From this directory run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run_local.sh
```

Open [localhost on port 8503](http://localhost:8503). On Windows use `.venv\Scripts\python -m streamlit run app.py` after installing the dependencies in that environment.

For Streamlit Community Cloud use `ymac344/-App-TimeSeriesPractice`, branch `main`, entry point `app.py`, Python 3.14. Use public or synthetic data on shared deployments.

For forecasting tests install pytest and run `python -m pytest -q tests/test_forecasting.py`. The full development environment uses `requirements-dev.txt`.

## Original app

The original ModelPractice workflow remains available separately via `requirements-explanatory.txt` and `./run_explanatory.sh`. Its [guide](EXPLANATORY_GUIDE.md), deployment scripts and model archives apply only to that workflow.

## License

The [MIT License](LICENSE) covers the original code and documentation. The university logo is excluded. [Inter](static/Inter-LICENSE.txt) and other third-party components retain their own licenses.
