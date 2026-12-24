# TimeSeriesPractice

A no-code Streamlit forecasting lab for OMG411 Supply Chain Analytics at the University of Rochester’s Simon Business School.

The app follows the time series section of Lecture 3, with the same methods, names, order and notation.

## First exercise

1. **Choose a series.** Start with **Daily demand**, a [synthetic year of sales](data/daily_demand.csv), or **Airline passengers**, the [monthly series](data/airline_passengers.csv) shown in the lecture.
2. **Split the data.** Keep one validation window and the suggested season (m = 7 for daily data, 12 for monthly data).
3. **Analyze the series.** Look at the time plot, the seasonal plot, the autocorrelation and the decomposition. Is there a trend? Is there a season?
4. **Compare methods.** Start with the four simple methods, exponential smoothing and Holt-Winters. Open **Exponential smoothing: which α?** to see how α changes the errors and the weights. Choose **Compare on validation data**. Does any method beat the best simple one?
5. **Final test.** Pick one method and **Reveal final test**. Is the error similar to the validation error? After seeing this window, treat further experiments on the same data as exploratory.
6. **Forecast the future.** The method is refitted on all observed data. Download the forecasts before refreshing. Results live in the Streamlit session.

## Data and evaluation

Upload CSV or XLSX with one series, unique regular timestamps and a finite numeric target. Use ISO dates or Excel dates. The app sorts timestamps, normalizes them to UTC and rejects gaps or duplicates. Aggregate transactions into regular periods first. Only SARIMAX uses additional columns. All other methods use dates and target history.

By default, the last H periods are the final test and the H periods before them are the validation set, as in the lecture. Optionally, use up to five validation windows (rolling validation, which goes beyond the lecture). With K windows, the first fit uses all but the final (K + 1) × H observations, and each new fit adds the previous H actual observations to training. Scores pool all validation dates. MAE and RMSE are in target units. Bias is forecast minus observed, averaged across dates.

Each validation forecast covers H periods from one origin, so methods such as the mean, naive and exponential smoothing give a flat line. In a spreadsheet exercise that forecasts one period ahead every week, the errors will differ.

## Methods

- **Simple methods** are the mean of all history, naive, seasonal naive and drift.
- **Exponential smoothing** includes simple exponential smoothing (SES), Holt, Holt with damped trend and additive Holt-Winters. SES starts from the first observation. Its α is either the value from 0.01 to 1 with the smallest squared one-period-ahead errors on the training data, or a value you set. The other methods estimate their parameters the same way, with statsmodels.
- **ARIMA and SARIMA** expose p, d, q and seasonal P, D, Q. The seasonal period comes from the sidebar. For a weekly cycle in daily data, try (1,1,1) with seasonal (1,0,0,7).
- **SARIMAX** adds external variables to SARIMA, using the same controls. Set P, D and Q to 0 for a model without seasonal terms. Select numeric predictors available in advance at every forecast origin. Try comparing SARIMA with SARIMAX using the example promotion schedule. Validation uses recorded predictor values for each forecast date, so selecting information unavailable at the time leaks future information. For future forecasts, enter or paste planned values into the dated grid. The example starts with no promotions. Change a few entries to 1 and rerun to explore a different scenario.
- **Prophet** fits a piecewise linear trend with adjustable changepoint prior scale. Fourier regressors encode the chosen cycle in observation steps, including monthly or business-day data. Automatic calendar seasonalities and holidays are disabled.

### Retained code

The moving average, ridge regression, random forest and gradient boosting are not covered in the lecture's time series section and are hidden from the method picker. Their implementations and tests remain in place. The three ML models learn from a window of past targets and recursively use prior predictions. To restore any of them, import `HIDDEN_MODELS` in `app.py`, merge it into `MODELS` before rendering the picker, and add an input for `Settings.window`, which sets the moving average window and the ML lag count.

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
