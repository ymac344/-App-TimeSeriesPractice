# ModelPractice

A hands-on machine learning studio for students and instructors. Upload a CSV or Excel file, build a preprocessing pipeline, compare regression or classification models, and evaluate the selected model on a held-out test set. Download a project ZIP with a readable Excel report, datasets, Python preprocessing code and reload files.

The interface draws on the University of Rochester [color system](https://brand.rochester.edu/visual-identity/color-system/) and [typography guidance](https://brand.rochester.edu/visual-identity/typography/). ModelPractice uses an original header illustration and serves [Inter](https://github.com/rsms/inter) locally under the [SIL Open Font License](static/Inter-LICENSE.txt).

The sidebar uses the white University of Rochester and Simon Business School logo from the [school’s website](https://simon.rochester.edu/). The MIT License does not cover the university logo.

## License

ModelPractice was developed for OMG411 Supply Chain Analytics at the University of Rochester’s Simon Business School. The [MIT License](LICENSE) covers the original software and documentation, including the preprocessing code distributed in project ZIPs. It permits commercial use. Uploaded datasets and third-party components retain their own terms.

## Deploy on Streamlit Community Cloud

In [Community Cloud](https://share.streamlit.io/), create an app from GitHub. Choose `ymac344/ModelPractice`, branch `main`, file `app.py`, and Python 3.14 under Advanced settings. Dependencies install from `requirements.txt`. No secrets are required.

Leave `ML_LAB_PROJECTS_DIR` unset on shared deployments. Each browser session gets its own temporary project folder. Refreshing, disconnecting or restarting the server can lose work. Download the project ZIP before leaving. Use synthetic or public data only. Project ZIPs include the uploaded data. Start with [the simulated regression dataset](data/regression_shipments.csv) and select `shipping_cost` as the target.

## Run locally

Use Python 3.12–3.14 (tested locally on 3.14). From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://localhost:8501. On Windows, activate with `.venv\Scripts\activate` instead. `./run_local.sh` starts the app using the local `.venv` when available.

## Optional legacy Prediction Desk

In a second terminal run `./run_deployment.sh`, or:

```bash
streamlit run serve_model.py --server.address 127.0.0.1 --server.port 8502
```

The main workflow uses project persistence and CSV predictions; the sidebar offers a reloadable ZIP. The separate legacy Prediction Desk at http://localhost:8502 can still open existing compatible model ZIPs through **Launch uploaded model**. Its single-row form uses the model's feature names, numeric types, and categorical reference values. It also accepts CSV/XLSX batches and records predictions with unique prediction IDs.

## Project details

Choose **Create new project** or **Load project**. To resume from a different browser session, select the complete exported ZIP. **Project details** retains the active name and description. **Reset and start a new project** clears the active workspace. Save a ZIP first. A project contains its imported dataset, split/evaluation plan, missing-value rules, graph drafts, generated sklearn pipelines, fitted previews, EDA results, model searches, and final model. Meaningful actions save new workflow snapshots automatically; **Save workflow now** creates a manual snapshot. A green ✓ confirms the save and an amber ↻ indicates changes since the last manual save or ZIP download. Sidebar times use EST (UTC−05:00) year-round. Switching screens saves edited settings as drafts. Apply a pipeline or create a study explicitly to use those changes. Final-test consent resets when you leave that screen. On Streamlit Community Cloud, drafts share the temporary lifetime of the session.

For persistent single-user storage, launch with `./run_local.sh` or set `ML_LAB_PROJECTS_DIR` to a private directory. The launcher defaults to `projects/` beside `app.py`, excluded from Git. Direct Streamlit launches default to temporary storage. The repository shows the selected project's full folder path.

```text
projects/
  <project-id>/
    project.json                         # name, timestamps, latest workflow, test locks
    datasets/<content-hash>.parquet       # original and derived tables; identical tables reused
    workflows/<timestamp>_<id>/
      snapshot.json                      # object inventory and versions
      state.json                         # workflow definitions and references
      objects/*.skops                    # generated pipelines and fitted estimators
```

In local storage mode, expand **Saved local projects** and use **Saved workflow** to select a prior snapshot. Reopening a study whose final test was already revealed restores its committed final workflow rather than reopening model selection. Each new study is tracked separately. **Delete selected project** permanently removes its folder, including datasets, workflow snapshots, models, and activity log. There is no Trash or restore step.

Datasets are stored as Parquet; definitions and metadata use JSON; estimators use checked skops serialization. Project loading checks the sklearn version and supported estimator types. Keep the `ml_lab` package and matching requirements with saved projects. Copy an entire project directory, including `datasets/`, when backing it up.

## Modeling workflow

1. **Dataset selection:** upload CSV/XLSX or reuse the current project's dataset. There are no built-in sample choices. Files in `data/` can still be uploaded manually.
2. **Split & evaluation:** choose the target/task, validation-set evaluation or cross-validation, and random or sequential splitting. Reserve an untouched final test in both modes. Random splits can optionally keep entity groups separate.
3. **Explore:** summary statistics, single-variable distributions, target-colored pairs, class-separation suggestions, and PCA/t-SNE/UMAP embeddings. All views use training rows only.
4. **Preprocessing:** open **By feature** to set a type, missing-value rule and processing steps for each predictor. Apply the pipeline before training.
5. **Train & compare:** Baseline lists all benchmarks for the task, checked by default. Inspect Baseline to compare their scores. Its best result enters the leaderboard. Other models have their own tuning and search controls. Compare the resulting selection scores and best settings.
6. **Model inspection** lets you select a trained experiment, examine its errors, rank features by estimated mean absolute SHAP value and plot partial dependence. Validation studies use validation rows. For cross-validation, the fold scores measure held-out performance and the plots describe the candidate fitted on all development rows.
7. **Final test:** commit one model, refit it on all development rows, and evaluate once on the reserved test. This freezes the study. Compare the original training and validation scores (or the cross-validation mean) with the refitted model and a reference baseline on the test set.
8. **Predict:** enter a single observation, load a raw row for editing, or upload a batch for CSV predictions.

The sidebar shows completed screens and the next available step. **Use dataset & configure evaluation** reveals Split & evaluation. **Create study** reveals Explore. Use **Continue to preprocessing** to complete exploration, then apply or generate a pipeline to unlock training. Training unlocks Model inspection. Reviewing a model unlocks Final test. Final evaluation unlocks Predict, the last screen. A loaded project opens at the first unfinished step. You can save a ZIP at any point in the sidebar using **Download project ZIP** below **Save workflow now**.

Workflow navigation shows ✓ for completed steps and ↻ for a draft or a completed step that needs review after an upstream change. Undoing a draft restores prior checkmarks. Applying a change leaves affected steps marked until you complete them again. Progress is stored with each workflow.

Selecting a changed dataset saves the prior workflow, clears the active study and its downstream objects, and restarts progress after Dataset selection. Resplitting also resets downstream progress. Changing missing-value rules preserves valid partition membership but invalidates exploration and subsequent progress. Pipeline edits invalidate subsequent completion without deleting earlier experiment records.

## Build a pipeline by feature

Predictors start checked. Uncheck a name to exclude that input. The target is checked and locked as the outcome, and is excluded from predictors. Hover over **Histogram** for a training-only distribution. Missing counts appear separately for training, validation and test rows. Cross-validation uses folds of the training set instead of a separate validation set.

The score beside **Histogram** uses complete training pairs before imputation. Hover for the sample size and encoding. Pearson’s r shows signed correlation for numbers, dates and binary values, including a two-class target. A dash appears for nominal categories, multiclass outcomes and columns without enough variation. Applied custom formulas show scores after processing.

- **Exclude column** removes the whole input from the model and prediction template. **Exclude row** skips rows missing the selected input in each split and in new batches, without moving observations between splits. Exclusions are checked before imputation, including undefined custom formulas. Compare models on equivalent samples. Batch drift still describes the whole uploaded file.
- **Date** accepts dates such as `2024-12-31`. Invalid values count as missing. Year, month, day of week (Monday = 1) and day of month each start **Ignored**. **Numerical** produces one calendar number. **Binary** produces 0/1 digits starting at the least significant bit, using 14, 4, 3 and 5 bits respectively. For example, month 5 produces 1, 0, 1, 0. A fully ignored date is omitted from the model and template.
- For numbers, fill gaps with a median, mean, most frequent value or zero, or leave them missing. Select transformations and scalers in the order you want them applied. For example, choose **Signed log** then **Standard** to compress extremes before standardizing.
- **Binary** converts two distinct nonmissing training values to one 0/1 column. Choose which value becomes 1. The other becomes 0. Formulas use these numbers, and future uploads must use the original labels. Unexpected labels raise an error.
- For categories, keep gaps, fill with the most frequent value or use a missing label. One-hot encoding is the default. Ordinal encoding assigns numeric codes in sorted order.
- Under **Custom features**, increase the count, name each new column and enter a formula. A formula uses the filled numeric inputs in their original units, before transformations and scaling. It can also use earlier formulas before their transformations. Undefined results become missing, so each formula has its own missing-value rule.

For example, with the simulated shipment data, enter `\frac{[weight_kg]}{[pallets]}` for weight per pallet. Use brackets for names containing spaces. Supported syntax includes `+`, `-`, `*`, `/`, `^`, parentheses, `\times`, `\cdot`, `\frac{a}{b}`, `\sqrt{x}`, `log` (natural), `ln`, `log1p`, `exp`, `abs`, `sin` and `cos`. Only numeric inputs and arithmetic are allowed.

**Apply pipeline** checks the settings and previews transformed training rows. Models learn missing-value replacements, encodings and scales separately in every training fold. Prediction files need only the selected raw predictors. The fitted pipeline recreates the custom features.

### Lagged features

This section appears only for a **Sequential** row split. Choose the time column first in **Sort columns** and use increasing order for chronological splits.

Choose a date or numeric period under **Temporal feature** and select one or more identifiers under **Match observations by**. For example, select SKU and store if the same SKU appears at multiple stores. Leave the matching list empty only when there is one row per period. Each combination of time and IDs must be complete and unique after row exclusions. Duplicate combinations block application.

Check a source such as `price` and set **Periods back** to 2 to add both `price_lag_1` and `price_lag_2`. Any depth includes every lag from 1 through that depth. **Exclude row** is the default for missing lag values. A row with any missing required lag is excluded from fitting or scoring, but its source values still supply history for later rows. Choose another missing-value rule to retain early rows. Uncheck its main feature box to omit its current value from the model. The temporal and ID fields can also be used solely for matching. Keep these fields and the lag source in prediction uploads. Targets cannot serve as lag sources.

**Apply pipeline** shows a chronological training preview, matched periods and match counts. Periods are distinct sorted times from the available history and current batch. If February exists for other products but SKU A has no February row, SKU A’s March one-period lag is missing. A calendar month absent from the entire history does not add a period. Leading rows without earlier periods also have missing lags. The preview shows values before applying the selected missing-value rule.

Each fit stores time, IDs and source values from its fitting rows. During prediction, a submitted row with the same time and IDs replaces its history entry for that batch. Separate batches do not update saved history.

For forecasting, select **Sequential** in Split & evaluation and order by time first. The lag operation itself preserves partition membership and restores input row order. Avoid random splits for evaluating future periods.

## Quick settings and graph builder

**Quick settings** applies shared preprocessing across groups of predictors. **Graph builder** supports branching and merging. Switching views leaves the applied pipeline unchanged until you apply or generate another one. Before any pipeline is applied, the input graph passes predictors through unchanged.

The graph uses node controls and a directed visual diagram. Select a node below the graph, then choose **Duplicate**, **Filter columns**, or **Transform**. Duplicate asks only for the number of copies; Filter columns chooses a subset; Transform adds one configured transformation. Nodes receive automatic names, with **Rename** available afterward. **Delete** removes the node and all downstream nodes, including dependent merges. **Select as final node** chooses the pipeline output, marked gold. If deleted, the output resets to all predictors. Branches can be copied, filtered, or transformed again. **Merge branches** concatenates columns in the selected parent order, aligns rows, and prefixes output column names with branch IDs. It does not join different datasets or change rows.

Supported operations:

- Simple imputation (mean, median, most frequent, constant), KNN imputation, and missing indicators.
- Standard, min–max, max-absolute, and robust scaling; row normalization.
- One-hot and ordinal categorical encoding; explicit numeric/text conversion.
- Polynomial and interaction features; spline basis functions; power and quantile transforms.
- Multiplication, division, signed log, log1p, square, square root, reciprocal, sine, cosine, and absolute-value features.
- Binning, threshold binarization, variance filtering, training-quantile clipping, PCA, RBF features, and Nyström basis features.

Invalid mathematical domains and division by zero produce missing values; add an imputation node downstream if needed. Learned operations fit only on their evaluation training rows. The graph rejects cycles and incompatible schemas. Limits are 40 nodes, 2,000 output features per node, and bounded intermediate cell counts to prevent excessive expansion.

Select the desired node, choose **Select as final node**, click **Use as final node**, then **Generate scikit-learn pipeline**. This creates an unfitted `sklearn.pipeline.Pipeline` containing the cloneable `ml_lab.graph.GraphTransformer`, applies the definition to future training runs, and separately fits a training-only preview. Each CV/search fit creates fresh learned transformers. The saved preview is never reused to fit a candidate model. Download the generated `.skops` object or graph JSON; both are also included in project snapshots. Filtering automatically inspects the selected node’s output schema using training rows, so generated feature names are available for selection.

The graph uses actual sklearn transformers. See the [preprocessing reference](https://scikit-learn.org/stable/api/sklearn.preprocessing.html) for the underlying operations.

## Evaluation and hyperparameter tuning

**Sequential order** lets you pick one or more sort columns in priority order. Use the arrows to reorder them and choose increasing (default) or decreasing separately for each column. For example, sort by date first and then by SKU within each date. Use four-digit years in dates, preferably YYYY-MM-DD. Missing values sort last and exact ties keep their original order. Leave the list empty to keep uploaded order. Splits are row-based, so equal dates can span partitions.

**Validation set:** defaults to 60% training, 20% validation, and 20% final test. Every candidate is fitted only on training rows and scored on the fixed validation partition. The selected candidate is refitted on training plus validation only when committing to the final test.

**Cross-validation** reserves 20% for final testing by default. Sequential splitting takes the final test from the end of the selected order. Random splitting samples the test rows randomly. Both shuffle the remaining rows into 3, 5 or 10 folds and allow 1–3 repeats. Classification folds are stratified. For time-ordered validation, select **Sequential** and **Validation set**. Shuffled folds can train on later rows than those they score.

Model cards cover baseline, Ridge/logistic regression, decision trees, random forests, gradient boosting, nearest neighbors, support vector machines, and multilayer perceptrons (MLP). Each predictive model exposes 3–5 common hyperparameters; the baseline has one meaningful strategy setting. Newly selected cards expose all their suggested parameters. Grid inputs start with singleton lists containing this app’s actual estimator defaults. Edit `[100]` to `[50, 100, 200]` to try three values. Unselected parameters retain their fixed defaults.

Choose the search method first. **Grid search** evaluates the Cartesian product of explicit JSON value lists. **Randomized search** defaults to suggested numeric intervals or categorical choices. Numeric fields use `[minimum, maximum]` with a labeled sampler: integer (both endpoints included), uniform (continuous), or log-uniform (positive, sampled across orders of magnitude). **Values** samples only listed choices, including `null` for an unlimited depth. A single-value list fixes a parameter. Network layer layouts use nested lists such as `[[50], [100, 50]]`. Switching search methods keeps separate input fields so grid lists are not silently interpreted as intervals.

Random searches are reproducible using the study seed. With no parameters selected, one fixed configuration is evaluated. Limits remain 200 candidates and 1,000 evaluation fits per model search, and 30 completed searches per study. Scaling often helps SVMs, MLPs and nearest neighbors; it remains an explicit pipeline choice. MLP convergence warnings appear with the run so users can adjust scaling or iteration limits. SVM classification uses decision scores for binary ROC AUC and does not report probabilities or log loss.

The objective is MAE for regression (lower is better) and balanced accuracy for classification (higher is better). Results include all candidate scores, the selected values, and fold variability where applicable. Training diagnostics are explicitly labeled in-sample in CV mode. Hyperparameter searches never access the final test. Classification uses the estimator's standard prediction rule; no threshold tuning is performed.

## Inspecting a model

Select an experiment in **6 · Model inspection**. The screen uses the pipeline and fitted model from that run, even if you have changed your pipeline since training. The final test stays sealed.

- For regression, compare predictions with actual outcomes. A positive residual means the model underpredicted. Use the residual histogram to spot large errors and the scatter plots to look for patterns.
- For classification, inspect the confusion matrix. Binary tasks also show ROC and precision–recall curves. Choose a class for the feature explanations. These explain predicted probability when available and the decision score otherwise.
- **Compute SHAP importance** ranks features by their average absolute contribution. Permutation SHAP samples up to 24 observations and uses up to 12 training rows as a reference. The bars show magnitude. A high rank alone cannot tell you whether a feature raises or lowers a prediction.
- **Feature to vary** plots partial dependence over up to 200 rows. The model predicts each row at the same chosen feature value, then the plot shows the average. Correlated features can create unrealistic combinations. Interpret these patterns as model behavior, without assuming causation.

Lagged models use prepared inputs for both explanations to preserve time and ID matches. Baselines ignore the input fields, so the screen shows benchmark scores and diagnostics and skips feature explanations.

## Teaching datasets

- `data/regression_shipments.csv`: required shipping-cost regression dataset (900 rows).
- `data/classification_shipments.csv`: required late-delivery classification dataset (900 rows from the same simulation).
- `data/teaching_shipments.csv`: combined historical source, seed 2026.
- `data/new_shipments.csv` / `shifted_shipments.csv`: 250-row batch examples.
- `data/data_dictionary.csv`: field availability and meaning.
- `ml_lab/demo.py`: transparent, reproducible generator. This is simulated data, not empirical evidence about actual carriers. The shifted batch is an illustration of changing inputs, not a calibrated drift benchmark.

Predictor defaults follow imported column types and exclude only the chosen target. No domain-specific column names are selected or excluded automatically. Review the pipeline and remove identifiers, other outcomes, and measurements unavailable at prediction time. You may change numeric/categorical roles before training. Training-only EDA and fitted preprocessing prevent procedural leakage; domain judgment remains necessary.

## Custom missing-value markers

In **Explore → Summary statistics → Data quality → Custom missing-value markers**, select **All columns** or an individual column. Enter one marker per line (for example `-999`, `unknown`, and `?`), review matching-cell counts from training rows, and click **Apply missing-value markers**. Global and column-specific rules are additive. Text comparisons are case-sensitive and trim surrounding whitespace. Numeric columns also match equivalent numeric representations.

Rules update statistics, plots, embeddings, and training data. They are saved with model preprocessing and used for future predictions and drift monitoring. Numeric imputers and category imputers still learn their replacement values inside training folds. Clear the marker field and apply to remove rules for that scope. Removing rules restores values from the original imported study; it cannot recover values already parsed as missing during CSV/Excel import.

Changes clear existing experiments, loaded models, batch results, and cached EDA views. Row assignments remain in their original training/validation/test partitions. Rows with newly missing targets are removed without reshuffling; changes are rejected if too few labeled rows or incomplete class coverage remain. Rules cannot change after the final test has been revealed.

## EDA feature pairs and embeddings

Explore has four tabs: **Summary statistics** (descriptive statistics, data quality, and a training-row preview), **Single variables** (histograms, box plots, and category counts), **Pairs of variables** (target-colored scatter plots, suggested pairs, correlations, and target-by-category comparisons), and **Dimensionality reduction** (PCA, t-SNE, and UMAP).

Under **Explore → Pairs of variables**, choose two numeric predictors to plot. Classification uses one color per class; regression uses a continuous target color scale. **Suggest feature pairs** ranks eligible pairs using class-balanced separation between class centers relative to within-class spread, after standardizing the coordinates. Inspect any of the top five pairs. The score is an exploratory heuristic, not validation accuracy, and may miss nonlinear separation. Missing/nonfinite rows are omitted per pair, with row counts shown.

Under **Explore → Dimensionality reduction**, select numeric predictors and one of three methods:

- **PCA:** full or randomized solver, optional whitening, and explained variance on both axes.
- **t-SNE:** perplexity, learning rate (including automatic), iterations, early exaggeration, initialization, and distance metric.
- **UMAP:** neighbors, minimum distance, spread, distance metric, epochs (including automatic), and learning rate.

All methods produce two coordinates colored by the target. Select standardization, random seed, and maximum plotted rows (default 1,000, capped at 2,000). Larger training partitions use a reproducible random sample without consulting target labels. Empty/constant selected predictors are omitted; missing and nonfinite feature values are filled with sample medians. Preprocessing and embeddings are fitted only on the displayed training sample. The target cannot be an embedding input, and no validation/test rows are used.

Click **Compute embedding** to apply settings. Results persist when switching methods; each new study clears them. Download coordinates with the target and study row IDs. These views do not add transformations to the modeling pipeline. Nonlinear axes have no original units, and apparent clusters or distances can change with settings. Visual separation is not evidence of predictive accuracy on new data.

UMAP requires the `umap-learn` dependency in `requirements.txt`. Its first run can take longer while numerical routines compile. Parameter reference: [UMAP documentation](https://umap-learn.readthedocs.io/en/latest/parameters.html).

## Evaluation and reproducibility

The default seed is 42. Selection metrics are MAE for regression and balanced accuracy for classification. Fold SD is descriptive variability, not a confidence interval. Classification uses the estimator's default prediction rule; there is no threshold optimizer.

When enabled, imputation, clipping thresholds, scaling and categorical encoding are learned only from the fitting rows of each evaluation split. After selecting a model, all fitted steps are retrained on development data (training + validation), with test excluded. Resetting a study does not restore the scientific independence of a test previously examined. Exported split IDs refer to zero-based row positions after missing labels are removed. New studies retain duplicate rows.

Model bundles contain a skops pipeline and JSON metadata, including input schema, software versions, configuration, metrics and a development-data monitoring reference. The loader checks the format, size, sklearn version and supported custom types. Keep the matching environment and `ml_lab` code with the bundle. Load only bundles whose provenance you know; format checks are not an authentication mechanism. Models, category vocabularies and reference statistics can contain information about training data.

Applied workflows are saved in the local project repository and can be resumed after refresh/restart. The separate Prediction Desk keeps its deployment log in session memory; download that log before closing. If hosted remotely, project storage and processing occur on the server, so use a persistent storage volume for projects. Input limits are 20 MB, 10,000 rows, 60 columns and 2–20 classification classes. XLSX uses the first sheet. Explicit numeric conversion treats invalid/nonfinite inputs as missing; passthrough pipelines do not automatically convert values. Empty targets are removed. No automatic outlier deletion, row joins or arbitrary user Python expressions are supported.

Monitoring flags are simple teaching heuristics: numeric mean shift > 0.5 reference SD, category total variation > 0.2, or missingness increase > 10 percentage points; a constant numeric reference flags any meaningful mean change. They are not statistical significance tests and do not establish concept drift or worse accuracy.

## Batch inference outside Streamlit

```bash
python predict.py --model ml_lab_model.zip --input new_rows.csv --output predictions.csv --monitor monitoring.csv
```

The same pipeline checks and transforms raw columns. Extra columns are ignored by the model and retained in output. Missing required columns produce an error; missing cell values use fitted imputers only if the workflow explicitly includes imputation. The CLI writes the requested outputs without changing the model.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover holdout exclusion, fold-local preprocessing, group separation, all model families for both tasks, export/reload prediction equality, edge inputs, Streamlit workflow/locking, and the deployment interface with delayed outcomes.

Implementation references: [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [model persistence](https://scikit-learn.org/stable/model_persistence.html), and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).

### Predict one observation or a batch

In **8 · Predict**, use **Single observation** to enter the raw model inputs or expand **Browse raw observations**. Choose the original row number, starting at 1 after the header, and select **Load observation**. Edit any field and click **Predict observation**. The target is excluded. The model handles derived features, imputation, encoding and scaling. Classification shows probabilities when supported.

Numeric and date histograms compare the current value with eligible training rows. The gold line marks the value, clipped to the nearest edge for outliers. The percentage counts valid training values at or below the input. Category and binary charts highlight the selected category and show its share of training rows. The lower panel shows the average observed target and average frozen-model prediction for the same training rows in each bin or category. These are in-sample group averages. Unlike partial dependence, groups can also differ in other features. For classification, select a class to compare its observed share with its mean predicted probability or predicted share.

The training target distribution marks the prediction with a dashed line and shows its percentile or class frequency. Changing the inputs hides the previous prediction until those values are scored.

**Batch prediction** accepts raw CSV or XLSX files. Download the input template if needed. The ZIP includes the last single prediction in the report and the last batch in a CSV when available. Monitoring code remains available in `ml_lab/monitoring.py` for future use.

### Project activity log

ModelPractice records saved workflow actions in the background. Dataset selection, split setup, applied preprocessing, graph changes, training, final evaluation, and batch predictions are recorded. Unapplied widget edits are not recorded as completed actions. Open `activity.log` in the project ZIP or read `projects/<project-id>/activity.log`. This UTF-8 file is updated with successful saves and retained when the project is reopened or an older snapshot is selected. Permanently deleting a project also deletes its activity log. Existing projects recover history from their saved snapshot descriptions.

### Fully connected neural networks

Enable **Neural network (MLP)** under Train & compare. Set the number of hidden layers (1–8), units in each layer (1–512), shared hidden-layer activation (ReLU, tanh, sigmoid, or linear), and initial learning rate. These settings are applied directly using Adam optimization for regression or classification. Regularization and iteration limits remain available for tuning. To search alternative architectures, activations, or learning rates, enable **Tune architecture, activation, or learning rate** and select the corresponding parameters. Search candidates override those direct settings only for the parameters explicitly selected. Network controls persist with the project’s training settings.

### Project ZIP

Choose **Download project ZIP** in the sidebar. One click saves the workflow and downloads the current archive. Keep the complete archive to reopen it. Extract a separate copy for reading or working in Python. The archive contains the dataset and any reserved test labels, even before model selection ends. Opening those labels early compromises an independent test.

| File or directory | Contents |
|---|---|
| `activity.log` | Full timestamped project history |
| `report.xlsx` | Linked overview, partitions, transformations, training statistics, run settings, model parameters, selection and final scores, charts and activity when available |
| `data/raw/` | Imported source table and study partitions before fitted preprocessing |
| `data/preprocessed/` | Transformed train, optional validation, test and combined eligible rows |
| `preprocess.py`, `pipeline.json`, `requirements.txt`, `ml_lab/` | Reproducible preprocessing and supporting Python modules |
| `plots/` | PNG copies of plots viewed during the study |
| `project/` | Versioned JSON containing project details, data, settings, split membership, drafts and saved results |

A project can be exported before training. Sections appear as work becomes available. Cross-validation produces training and test files. The study row ID links raw and processed files. Only eligible rows appear in the processed files. Preprocessing uses the current applied configuration, or the committed run for a frozen study. It fits on training rows only. The final evaluation separately refits on all development rows.

To reproduce the CSVs, run these commands in the extracted directory using Python 3.12 or newer.

```bash
python -m pip install -r requirements.txt
python preprocess.py
```

**Load project** reads the reload data, checks the project format and refits estimators from the recorded settings. It preserves the original scores, activity and final-test lock. It does not execute Python files from the archive. A ZIP captures the current project state. Earlier local snapshots remain in local storage. Use only trusted projects. Archives and their reload data are limited to 200 MB each.

To include plot images, local servers need Chrome or Chromium. Streamlit Community Cloud installs Chromium from `packages.txt`. The ZIP’s README.txt lists any unavailable images or preprocessing files.
