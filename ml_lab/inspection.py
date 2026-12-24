"""Explain a selected fitted candidate without using its final test partition."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ml_lab.visuals import BLUE

from ml_lab.display import dataframe, plot
from ml_lab.feature_steps import lag_requests


def response(model, frame, index):
    if index is None:
        return model.predict(frame)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(frame)[:, index]
    scores = model.decision_function(frame)
    if scores.ndim == 1:
        return scores if index == 1 else -scores
    return scores[:, index]


def shap_importance(model, train, sample, index, seed):
    """Mask raw fields independently, preserving strings, dates and nulls through SHAP."""
    import shap

    background = train.sample(min(12, len(train)), random_state=seed)
    rows = sample.sample(min(24, len(sample)), random_state=seed)
    values = pd.concat([background, rows], ignore_index=True)
    # SHAP's independent masker needs numeric data. Each code selects a value
    # from its own column, so masking never interpolates or retypes inputs.
    codes = np.repeat(np.arange(len(values))[:, None], values.shape[1], axis=1)

    def score(masked):
        frame = pd.DataFrame(
            {
                name: values[name].array.take(masked[:, j].astype(int))
                for j, name in enumerate(values)
            }
        )
        return response(model, frame, index)

    explainer = shap.PermutationExplainer(score, codes[: len(background)], seed=seed)
    result = explainer(
        codes[len(background) :],
        max_evals=2 * (2 * len(values.columns) + 1),
        silent=True,
    )
    return pd.DataFrame(
        {
            "Feature": list(values),
            "Mean absolute SHAP": np.abs(result.values).mean(axis=0),
        }
    ).sort_values("Mean absolute SHAP", ascending=False)


def dependence(model, sample, feature, index, numeric):
    values = sample[feature].dropna()
    if numeric:
        values = pd.to_numeric(values, errors="coerce").dropna()
        values = values[np.isfinite(values)]
        grid = np.unique(
            values.quantile(np.linspace(0, 1, 21), interpolation="nearest")
        )
    else:
        grid = values.value_counts().head(15).index
    frame = sample.copy()
    means = []
    for point in grid:
        frame[feature] = point
        means.append(float(np.mean(response(model, frame, index))))
    return pd.DataFrame(
        {"Value": grid if numeric else list(map(str, grid)), "Average output": means}
    )


def explain_model(run, study, diagnostic):
    st.subheader(
        "Feature effects",
        help="These plots describe how the model uses inputs. Correlated features can make some combinations unrealistic. The effects do not establish causation.",
    )
    model = run["pipeline"]
    if run["name"] == "Baseline":
        st.caption(
            "Benchmarks ignore the input features. Their feature contributions are zero and their expected predictions are constant."
        )
        return
    cfg = run["config"]
    seed = study["seed"]
    train = study["data"].iloc[study["train"]]
    prepared = bool(lag_requests(cfg.get("feature_rules", {})))
    if prepared:
        train = model[:-1].transform(train)
        diagnostic = model[:-1].transform(diagnostic)
        model = model.named_steps["model"]
        st.caption(
            "Lagged model · Plots use prepared columns in model units to preserve date and ID matches."
        )
    else:
        columns = cfg["numeric"] + cfg["categorical"]
        train, diagnostic = train[columns], diagnostic[columns]
    sample = diagnostic.sample(min(len(diagnostic), 200), random_state=seed)
    index = None
    output = "Prediction"
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        index = st.selectbox(
            "Class to explain",
            list(range(len(classes))),
            index=len(classes) - 1,
            format_func=lambda i: str(classes[i]),
            key="compare_class_" + run["id"],
            help="Both plots explain the output for this class.",
        )
        output = (
            ("Probability" if hasattr(model, "predict_proba") else "Decision score")
            + " for "
            + str(classes[index])
        )
    st.caption(f"{output} · {'Validation' if len(study['val']) else 'Training'} rows")
    st.markdown(
        "**SHAP feature importance**",
        help="Larger bars mean the feature changes the model output more on average. Absolute values include both increases and decreases.",
    )
    st.caption(
        f"Permutation SHAP estimates contributions for {min(len(sample), 24)} observations relative to {min(len(train), 12)} sampled training rows. Small differences in rank may vary with sampling."
    )
    state = st.session_state
    cache = state.get("_inspection_shap")
    if st.button(
        "Compute SHAP importance",
        help="Estimate each feature’s contribution by changing the order in which features are introduced. Larger models can take longer.",
    ):
        try:
            with st.spinner("Estimating SHAP values…"):
                importance = shap_importance(model, train, sample, index, seed)
            state["_inspection_shap"] = cache = (model, index, importance)
        except (ValueError, TypeError, RuntimeError, ImportError) as error:
            st.warning(f"SHAP could not explain this model. {error}")
    if cache and cache[0] is model and cache[1] == index:
        importance = cache[2]
        top = importance.head(20).iloc[::-1]
        fig = px.bar(
            top,
            x="Mean absolute SHAP",
            y="Feature",
            orientation="h",
            color_discrete_sequence=[BLUE],
        )
        fig.update_yaxes(type="category")
        fig.update_layout(height=max(260, 100 + 28 * len(top)))
        plot(
            fig,
            report_title="SHAP importance · " + output,
            alt=f"{importance.iloc[0]['Feature']} ranks first by mean absolute SHAP for {output}.",
        )
        with st.expander("All feature contributions"):
            dataframe(importance, hide_index=True, width="stretch")
    st.markdown(
        "**Partial dependence**",
        help="Set the selected feature to each displayed value for every sampled row and average the outputs. A flat profile suggests little average effect.",
    )
    feature = st.selectbox(
        "Feature to vary",
        list(sample),
        key="compare_feature_" + run["id"],
        help="Choose a predictor to see how its values change the average model output.",
    )
    numeric = prepared or feature in cfg["numeric"]
    st.caption(
        f"Average over {len(sample)} rows at up to "
        + ("21 observed quantiles." if numeric else "15 of the most common values.")
    )
    cached = state.get("_inspection_curve")
    try:
        if cached and cached[0] is model and cached[1:3] == (index, feature):
            curve = cached[3]
        else:
            curve = dependence(model, sample, feature, index, numeric)
            state["_inspection_curve"] = (model, index, feature, curve)
    except (ValueError, TypeError) as error:
        st.warning(f"Unable to vary this feature. {error}")
        return
    if len(curve) < 2:
        st.info("Choose a feature with at least two distinct observed values.")
        return
    opts = {
        "x": "Value",
        "y": "Average output",
        "labels": {
            "Value": feature,
            "Average output": "Average " + output[0].lower() + output[1:],
        },
        "color_discrete_sequence": [BLUE],
    }
    fig = px.line(curve, markers=True, **opts) if numeric else px.bar(curve, **opts)
    if not numeric:
        fig.update_xaxes(type="category")
    plot(
        fig,
        report_title=f"Partial dependence · {feature} · {output}",
        alt=f"Average {output} across values of {feature} ranges from {curve['Average output'].min():.3f} to {curve['Average output'].max():.3f}.",
    )
