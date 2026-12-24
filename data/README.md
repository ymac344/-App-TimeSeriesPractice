# Datasets

## Daily demand

`daily_demand.csv` contains 365 simulated days in 2025. Units combine a rising trend, day-of-week effects, three-day promotional lifts and random noise. The promotion flag represents a plan known in advance for SARIMAX. The default forecasts use only date and units.

## Airline passengers

`airline_passengers.csv` contains 144 monthly totals of international airline passengers, in thousands, from January 1949 to December 1960. Source: Box and Jenkins, series G. It is the example in Lecture 3, with a clear trend and yearly seasonality.

## Scikit-learn bundled datasets

These CSVs contain the six datasets bundled with scikit-learn. Original feature names, numeric class codes, row order, and values are preserved, with no CSV index column, sampling, or feature removal.

| File | Rows | Predictors | Target column(s) | Task | Current app support |
|---|---:|---:|---|---|---|
| `sklearn_iris.csv` | 150 | 4 | `target` | Classification | Ready to upload |
| `sklearn_wine.csv` | 178 | 13 | `target` | Classification | Ready to upload |
| `sklearn_breast_cancer.csv` | 569 | 30 | `target` | Classification | Ready to upload |
| `sklearn_diabetes.csv` | 442 | 10 | `target` | Regression | Ready to upload |
| `sklearn_digits.csv` | 1,797 | 64 | `target` | Classification | 65 total columns exceed the app's 60-column limit |
| `sklearn_linnerud.csv` | 20 | 3 | `Weight`, `Waist`, `Pulse` | Multi-output regression | Below the 40-row minimum; multiple targets are not supported |

For the first four files, choose **Upload CSV or Excel**, select the file, set **Target column** to `target`, and choose the task shown above. Numeric class codes still require **Classification**. No group identifier is needed.

Class codes:

- Iris: 0 = setosa, 1 = versicolor, 2 = virginica.
- Wine: 0 = class_0, 1 = class_1, 2 = class_2 (the loader's cultivar labels).
- Breast cancer: 0 = malignant, 1 = benign.
- Digits: 0–9 identify the handwritten digit. Predictors are the pixels of a flattened 8 × 8 image.

Diabetes uses the loader's default scaled features; its target is a quantitative measure of disease progression one year after baseline. Linnerud retains all three original outcomes for use outside this single-target app. Do not duplicate its rows to bypass the minimum sample requirement.

Source: [scikit-learn bundled dataset documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html). The `sklearn_sources/` folder preserves each loader's dataset description, references, and any supplied license information. `sklearn_sources/catalog.json` records the export version, loader links, targets, and class mappings. External datasets requiring `fetch_*` downloads are not included.

Regenerate from the project directory with `.venv/bin/python scripts/export_sklearn_datasets.py`. The script checks every exported numeric value against the loader output after re-reading the CSVs. Upload, split, and linear/logistic training were also checked for the four app-compatible files.

## Legacy shipping-cost case: data through deployment and monitoring

These files are **synthetic**, generated reproducibly by `ml_lab/demo.py`. They describe individual shipments, not a time series or an actual company. Synthetic data lets the exercise include known information timing, controlled missingness, a useful feature interaction and reproducible changes in later batches. The later batches represent lifecycle stages, not a chronological forecasting dataset.

| File | Rows | Role |
|---|---:|---|
| `regression_shipments.csv` | 900 | Required regression case: target shipping_cost; excludes delivery_status |
| `classification_shipments.csv` | 900 | Required classification case: target delivery_status; excludes shipping_cost |
| `teaching_shipments.csv` | 900 | Historical labeled data for train/validation/test; seed 2026 |
| `new_shipments_inputs.csv` | 250 | Fresh dispatch-time inputs without outcomes; seed 7601 |
| `new_shipments_outcomes.csv` | 250 | Later-observed bills/status, joined using shipment_id |
| `shifted_shipments_inputs.csv` | 250 | Changed inputs, greater missingness and a new carrier category |
| `shifted_shipments_outcomes.csv` | 250 | Later outcomes for the changed batch |
| `new_shipments.csv`, `shifted_shipments.csv` | 250 each | Combined inputs/outcomes for retrospective ML Lab monitoring |
| `data_dictionary.csv` | 12 fields | Availability and meaning of the historical columns |

At dispatch, the manager knows planned distance, shipment weight (sometimes missing), pallet count, carrier, region, service level and a congestion estimate. The manager estimates the final shipping charge for budgeting and exception review. Currency is expressed as generic **cost units**; mass is kg and distance is km. Supplier and shipment IDs are identifiers. Actual transit days, the final late/on-time label and the final charge are known only afterward.

Historical files intentionally include a post-outcome transit measurement to support a leakage discussion. Exclude `observed_transit_days`, the other outcome, and identifiers when modeling. The input-only deployment files omit all outcomes/post-outcome measurements. Use shipment IDs only to connect predictions to later labels.

The cost-generating mechanism combines distance, weight, pallets, carrier/service effects, distance × weight and random noise; the label for lateness thresholds simulated transit days. Missingness is introduced after outcomes are generated, so imputation cannot completely recover the lost information. The shifted batch increases distance by 35%, raises missingness from about 7% to about 18%, and replaces some carrier labels with a new category. Its new carrier labels are a simple input perturbation, not an independently estimated carrier process. No systematic supplier effect is encoded; the supplier extension teaches grouped evaluation mechanics.

The fresh and shifted batches use a common random seed for controlled comparison, so do not interpret their difference as evidence from independent real-world trials. Monitoring thresholds are classroom heuristics. A change in inputs does not itself prove worse predictive accuracy; later observed bills allow that claim to be checked.

Suggested lifecycle:
1. Train and select a model using the historical file and the assignment's fixed split.
2. Finalize it once, export the pipeline ZIP, and launch it in Shipment Cost Desk (`localhost:8502`).
3. Predict an input-only batch and save the prediction log before receiving labels.
4. Attach its separate outcomes file; inspect labeled error and input monitoring.
5. Re-launch the same model for a clean log and repeat with the shifted pair.

No external dataset license or personal data is involved. The generator and all synthetic CSVs are supplied with the project.

The two assignment CSVs describe the same simulated population, with one task target per file. Regression evaluation uses MAE (primary), RMSE and R². Classification evaluation uses balanced accuracy (primary), accuracy, macro F1, binary ROC AUC, log loss and confusion matrices. Classification predictions and labeled-batch monitoring are available in ML Lab; Shipment Cost Desk is regression only.
