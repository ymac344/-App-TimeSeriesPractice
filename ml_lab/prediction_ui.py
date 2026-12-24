"""Inspect raw input values and score a single observation with the frozen model."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml_lab.artifacts import predict_batch
from ml_lab.display import dataframe, display_value, plot
from ml_lab.feature_steps import (
    binary_labels,
    filtered_study,
    lag_requests,
    parse_dates,
)
from ml_lab.missing import replace_markers
from ml_lab.progress import complete

TEAL = "#00868f"
ORANGE = "#d36818"


def input_kind(name, cfg):
    rule = cfg.get("feature_rules", {}).get(name, {})
    if "date_parts" in rule or rule.get("kind") == "Date":
        return "Date"
    if rule.get("kind") == "Binary":
        return "Binary"
    return "Numeric" if name in cfg["numeric"] else "Categorical"


def comparison_chart(series, value, kind, outcomes=None, *, rates=False):
    """Aggregate the training distribution without sending individual rows to the chart."""
    fig = go.Figure()
    marker = None
    if kind in ("Categorical", "Binary"):
        labels = binary_labels(series) if kind == "Binary" else series.astype("string").str.strip()
        current = binary_labels(pd.Series([value])).iloc[0] if kind == "Binary" else value
        current = None if pd.isna(current) else str(current).strip()
        counts = labels.value_counts()
        shown = counts.head(7).to_dict()
        if current is not None:
            shown[current] = int(counts.get(current, 0))
        names = list(shown)
        heights = list(shown.values())
        colors = ["#f8c69d" if k == current else TEAL for k in names]
        groups = labels.map({name: i for i, name in enumerate(names)})
        if counts.sum() > sum(heights):
            groups = groups.mask(labels.notna() & groups.isna(), len(names))
            names.append("Other categories")
            heights.append(int(counts.sum() - sum(heights)))
            colors.append("#abc5c8")
        if current is not None:
            share = 100 * shown[current] / len(series)
            summary = (
                f"{share:.3f}% of training rows have this value."
                if shown[current]
                else "This value was absent from training."
            )
        else:
            summary = f"{labels.isna().mean():.3%} of training rows are missing."
        fig.add_bar(
            x=list(range(len(names))),
            y=heights,
            marker_color=colors,
            customdata=names,
            hovertemplate="%{customdata} · %{y} rows<extra></extra>",
        )
        fig.update_xaxes(tickmode="array", tickvals=list(range(len(names))), ticktext=names)
        if current is not None:
            marker = names.index(current)
            fig.add_scatter(
                x=[names.index(current)],
                y=[shown[current]],
                mode="markers",
                marker=dict(color=ORANGE, size=10, symbol="diamond"),
                hoverinfo="skip",
            )
    else:
        dates = kind == "Date"

        def convert(values):
            if dates:
                return parse_dates(values)
            return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)

        parsed = convert(series)
        valid = parsed.dropna()
        point = convert(pd.Series([value])).iloc[0]
        if valid.empty:
            return None, "No valid training values to compare."
        numbers = valid.map(lambda x: x.timestamp()).to_numpy() if dates else valid.to_numpy(dtype=float)
        counts, edges = np.histogram(numbers, bins=min(18, valid.nunique()))
        groups = pd.Series(np.searchsorted(edges[1:-1], numbers, side="right"), index=valid.index)
        centers = (edges[:-1] + edges[1:]) / 2
        x = pd.to_datetime(centers, unit="s", utc=True) if dates else centers
        fig.add_bar(
            x=x,
            y=counts,
            width=np.diff(edges) * (1000 if dates else 1) * 0.95,
            marker_color=TEAL,
            hovertemplate="%{y} training rows<extra></extra>",
        )
        if pd.isna(point):
            summary = f"Missing or invalid · {parsed.isna().mean():.3%} of training rows."
        else:
            fraction = (valid <= point).mean()
            summary = f"{fraction:.3%} of valid training values are at or below this value."
            if point < valid.min() or point > valid.max():
                summary += " Outside the training range."
            position = point.timestamp() if dates else float(point)
            # Keep the distribution readable even for far-outside observations.
            marker = float(np.clip(position, edges[0], edges[-1]))
            if dates:
                marker = pd.to_datetime(marker, unit="s", utc=True).isoformat()
        if dates:
            fig.update_xaxes(type="date")
    fig.update_layout(
        height=182,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        yaxis=dict(title="Rows", rangemode="tozero"),
        xaxis=dict(automargin=True),
        dragmode=False,
    )
    if outcomes is not None:
        add_averages(fig, groups, outcomes, rates)
    if marker is not None:
        fig.add_shape(
            type="line",
            xref="x",
            x0=marker,
            x1=marker,
            yref="paper",
            y0=0,
            y1=1,
            line=dict(color=ORANGE, width=2, dash="dash"),
        )
    return fig, summary


def add_averages(fig, groups, outcomes, rates):
    """Both panels share a single x axis and exactly the same bin assignments."""
    bars = fig.data[0]
    for trace in fig.data:
        trace.showlegend = False
    averages = outcomes.groupby(groups).mean().reindex(range(len(bars.x)))
    categorical = bars.customdata is not None
    for i, (name, values) in enumerate(averages.items()):
        # Points alone avoid implying an order between categories.
        fig.add_scatter(
            x=bars.x,
            y=values,
            yaxis="y2",
            name=name,
            showlegend=True,
            mode="markers" if categorical else "lines+markers",
            line=dict(color=["#007881", "#8252ba"][i], width=2, dash=["solid", "dot"][i]),
            marker=dict(symbol=["circle-open", "diamond"][i], size=[10, 6][i], line_width=2),
            customdata=bars.customdata,
            hovertemplate=("%{customdata} · " if categorical else "") + name + " %{y:.3f}<extra></extra>",
        )
    fig.update_layout(
        height=335,
        showlegend=True,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, font_size=11),
        yaxis=dict(domain=[0.61, 1]),
        yaxis2=dict(
            domain=[0, 0.52],
            title="Share" if rates else "Mean",
            range=[-0.04, 1.04] if rates else None,
            automargin=True,
        ),
        xaxis=dict(anchor="y2"),
    )


def training_outcomes(model, train, target, label=None):
    """Use a frozen model's in-sample outputs on eligible training rows only."""
    inputs = train.drop(columns=target)
    if label is None:
        return pd.DataFrame(
            {
                "Observed": train[target].astype(float),
                "Predicted": model.predict(inputs),
            },
            index=train.index,
        )
    actual = train[target].eq(label).astype(float)
    if hasattr(model, "predict_proba"):
        predictions = model.predict_proba(inputs)[:, list(model.classes_).index(label)]
        return pd.DataFrame(
            {"Observed share": actual, "Mean probability": predictions},
            index=train.index,
        )
    return pd.DataFrame(
        {
            "Observed share": actual,
            "Predicted share": (model.predict(inputs) == label).astype(float),
        },
        index=train.index,
    )


def show_target(train, target, current, classification):
    st.markdown(
        "**Training target distribution**",
        help="Compare the prediction with the outcomes observed in training. The dashed line marks the prediction, clipped to the nearest edge if outside the range.",
    )
    fig, summary = comparison_chart(train[target], current, "Categorical" if classification else "Numeric")
    if fig is None:
        st.caption(summary)
        return
    if current is not None:
        st.caption(summary)
    else:
        st.caption("Predict the observation to mark its result here.")
    fig.update_layout(height=208)
    plot(
        fig,
        key="pred_target_chart",
        width="stretch",
        config={"displayModeBar": False},
        report_title=f"Training target · {target}",
        record=current is not None,
        alt=f"Training distribution of {target}. "
        + (
            f"Prediction {display_value(current)}. {summary}" if current is not None else "No prediction yet."
        ),
    )


def field_value(value, kind):
    if pd.isna(value):
        return "" if kind == "Date" else None
    if kind == "Numeric":
        numeric = pd.to_numeric(value, errors="coerce")
        return float(numeric) if np.isfinite(numeric) else None
    if kind == "Binary":
        return str(binary_labels(pd.Series([value])).iloc[0])
    return str(value)


def input_field(name, kind, source, key):
    if kind == "Numeric":
        return st.number_input(
            name,
            value=None,
            format="%.3f",
            key=key,
            help="Enter the raw measurement in its original units. Leave blank for missing.",
        )
    if kind == "Date":
        return st.text_input(
            name,
            key=key,
            placeholder="YYYY-MM-DD",
            help="Enter the original date or timestamp. Leave blank for missing.",
        )
    labels = binary_labels(source) if kind == "Binary" else source.astype("string")
    options = labels.dropna().unique().tolist()
    return st.selectbox(
        name,
        options,
        index=None,
        accept_new_options=kind != "Binary",
        key=key,
        placeholder="Choose a value" if kind == "Binary" else "Choose or enter a value",
        help="Choose a raw category. Clear the selection to use a missing value.",
    )


def single_prediction(study, model, meta, save):
    state = st.session_state
    cfg = meta["config"]
    source = state.get("source_data")
    if source is None:
        source = study["data"]
    names = meta["features"]
    train = study["data"].iloc[filtered_study(study, cfg, ("train",))["train"]]
    fields = [(name, input_kind(name, cfg), f"pred_one_field_{i}") for i, name in enumerate(names)]
    st.caption(
        "Enter raw values or load a row and edit it. The model calculates transformed features automatically."
    )
    with st.expander("Browse raw observations"):
        st.caption(
            "Use the row number on the left to load the original inputs. Sorting this table does not change row numbers."
        )
        preview = source[names].copy()
        preview.index = pd.RangeIndex(1, len(preview) + 1, name="Row")
        dataframe(preview, width="stretch", height=250)
    if lag_requests(cfg.get("feature_rules", {})):
        st.caption(
            "Single predictions use the fitted history for lagged features. Upload a batch to include additional earlier periods."
        )
    a, b, c = st.columns([3, 1.4, 1], vertical_alignment="bottom")
    row = a.number_input(
        "Raw data row",
        1,
        len(source),
        1,
        key="pred_one_row",
        help="Rows follow the original upload order, starting at 1 after the header, before splitting.",
    )
    load = b.button(
        "Load observation",
        help="Copy the input values from this row, without the target.",
        width="stretch",
    )
    clear = c.button(
        "Clear inputs",
        help="Clear every value to start a new observation.",
        width="stretch",
    )
    if load or clear:
        draft = state.draft_controls.setdefault("predict", {})
        for name, kind, key in fields:
            value = field_value(source[name].iloc[row - 1], kind) if load else field_value(None, kind)
            state[key] = draft[key] = value
        state["_resave_needed"] = state["_draft_dirty"] = True
    submit = st.button(
        "Predict observation",
        type="primary",
        help="Apply the frozen pipeline to the values below.",
    )
    output = st.container()
    classification = study["task"] == "Classification"
    target = meta["target"]
    st.markdown(
        "**Feature distributions and averages**",
        help="Each group includes training rows with the same category or values in the same interval. Differences can reflect other features that vary across groups.",
    )
    st.caption(
        "Bars count training rows. The lower chart compares their observed and predicted averages. The orange dashed line marks your input, clipped at the nearest edge for outliers."
    )
    label = None
    if classification:
        classes = list(model.classes_)
        label = st.selectbox(
            "Class for feature charts",
            classes,
            index=len(classes) - 1,
            key="pred_one_class",
            help="Compare the share of actual outcomes in this class with the model’s average probability or predicted share. This choice does not change the prediction.",
        )
    cached = state.get("pred_training_averages")
    if cached is None or cached[0] is not model or cached[1] != label:
        cached = (model, label, training_outcomes(model, train, target, label))
        state["pred_training_averages"] = cached
    outcomes = cached[2]
    cols = st.columns(min(2, len(fields)))
    entries = {}
    for i, (name, kind, key) in enumerate(fields):
        with cols[i % len(cols)].container(border=True):
            entries[name] = input_field(name, kind, source[name], key)
            current = entries[name]
            if current == "" or current is None:
                current = np.nan
            current = replace_markers(pd.DataFrame({name: [current]}), cfg.get("missing_rules"))[name].iloc[0]
            fig, summary = comparison_chart(train[name], current, kind, outcomes, rates=classification)
            st.caption(summary)
            if fig is not None:
                plot(
                    fig,
                    key=f"pred_chart_{i}",
                    width="stretch",
                    config={"displayModeBar": False},
                    report_title=f"Observation · {name}" + (f" · class {label}" if classification else ""),
                    alt=f"Training distribution of {name} with observed and predicted group averages. {summary}",
                    record=pd.notna(current),
                )
    if submit:
        try:
            values = {}
            for name, kind, key in fields:
                value = entries[name]
                if value is None or value == "":
                    value = np.nan
                elif kind == "Date" and pd.isna(parse_dates(pd.Series([value])).iloc[0]):
                    raise ValueError(f"{name}: enter a valid date or leave it blank.")
                elif (
                    pd.api.types.is_integer_dtype(source[name])
                    and kind == "Numeric"
                    and float(value).is_integer()
                ):
                    value = int(value)
                elif kind == "Categorical" and pd.api.types.is_bool_dtype(source[name]):
                    value = {"False": False, "True": True}.get(value, value)
                elif kind == "Categorical" and pd.api.types.is_numeric_dtype(source[name]):
                    value = pd.to_numeric(value)
                values[name] = value
            scored = predict_batch(model, meta, pd.DataFrame([values]))
            if scored.empty:
                raise ValueError("The pipeline excludes this row. Fill the required missing values.")
            state.single_result = {
                "inputs": entries,
                "prediction": scored["prediction"].iloc[0],
                "probabilities": {
                    str(label): float(scored["probability__" + str(label)].iloc[0])
                    for label in model.classes_
                }
                if hasattr(model, "predict_proba")
                else {},
            }
            complete(state, "predict")
            save("Single observation predicted")
        except (ValueError, TypeError, OverflowError) as error:
            output.error(f"Could not predict this observation. {error}")
    last = state.get("single_result")
    active = last if last and last["inputs"] == entries else None
    with output:
        result, distribution = st.columns([1, 2]) if active else (None, st.container())
        with distribution:
            show_target(train, target, active["prediction"] if active else None, classification)
    if active:
        result.metric("Predicted " + target, display_value(active["prediction"]))
        if active["probabilities"]:
            with result:
                dataframe(
                    pd.DataFrame(active["probabilities"].items(), columns=["Class", "Probability"]),
                    hide_index=True,
                    width="stretch",
                )
