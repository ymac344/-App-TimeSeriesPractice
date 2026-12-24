# ModelPractice

ModelPractice is a Streamlit app for learning regression and classification without writing code. It was developed for **OMG411 Supply Chain Analytics** at the University of Rochester’s Simon Business School.

**[Launch ModelPractice on Streamlit](https://modelpractice.streamlit.app/)**

## Try a first project

1. **Choose a prediction problem.** Create a project and upload a CSV or Excel file. To try the [simulated shipments dataset](data/regression_shipments.csv), select `shipping_cost` as the target and **Regression** as the task.
2. **Prepare the data.** Choose a random or sequential split, explore the training data, and configure missing values, scaling, and encoding for each feature. For a prediction made before shipping, exclude `observed_transit_days` because it won’t be known yet.
3. **Compare models.** Train benchmarks and candidate models. Compare validation or cross-validation scores, then inspect residuals, SHAP feature importance, and partial dependence plots.
4. **Test and predict.** Lock your chosen model, compare its held-out test score with earlier results, and predict for one observation or a batch.

**Download project ZIP before leaving or refreshing.** Cloud sessions are temporary. The ZIP includes your data, preprocessing code, and an Excel report. Choose **Load project** and upload the ZIP to resume. Use only public or synthetic data on shared deployments.

## Deploy on Streamlit Community Cloud

1. In [Community Cloud](https://share.streamlit.io/), create an app from GitHub.
2. Select `ymac344/ModelPractice` (or your fork), branch `main`, and entry point `app.py`.
3. In **Advanced settings**, choose Python 3.14, then deploy. No secrets are required. Leave `ML_LAB_PROJECTS_DIR` unset to keep sessions separate.

## Run locally

From the repository folder, use Python 3.14 and run these commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, use `python` instead of `python3` and activate with `.venv\Scripts\activate.bat` in Command Prompt.

See the [detailed guide](GUIDE.md) for local storage, feature engineering, model tuning, and exports.

## License

The [MIT License](LICENSE) covers the original code and documentation. The university logo is excluded. [Inter](static/Inter-LICENSE.txt) and other third-party components retain their own licenses.
