"""Default feature-by-feature pipeline editor."""
from html import escape
import re

import numpy as np
import pandas as pd
import streamlit as st

from ml_lab.display import dataframe
from ml_lab.engine import default_config, validate_config
from ml_lab.feature_steps import DATE_PARTS, FeatureSteps, MATH, SCALERS, binary_labels, filtered_study, parse_dates, lag_preview, lag_specs
from ml_lab.progress import complete, invalidate_from


def histogram_html(series, kind):
    """Send only aggregated training counts and escaped labels to the browser."""
    valid = series.dropna()
    chart = "No nonmissing training values"
    if len(valid):
        if kind in ("Categorical", "Binary"):
            counts = valid.astype(str).value_counts().head(6)
            rows = []
            for value, count in counts.items():
                rows.append(f'<div class="mp-category"><span>{escape(value)}</span>'
                            f'<i style="width:{100*count/counts.max():.2f}%"></i><b>{count}</b></div>')
            chart = "Most frequent categories" + "".join(rows)
        else:
            dates = kind == "Date"
            values = valid.astype("int64") if dates else valid.astype(float)
            counts, _ = np.histogram(values, bins=min(16, valid.nunique()))
            bars = "".join(f'<i style="height:{100*n/counts.max():.2f}%"></i>' for n in counts)
            ends = [v.strftime("%Y-%m-%d") if dates else f"{v:.3f}" for v in (valid.min(), valid.max())]
            chart = (f'<div class="mp-bars">{bars}</div><div class="mp-range">'
                     f'<span>{ends[0]}</span><span>{ends[1]}</span></div>')
    return f"""<div class="mp-hist" tabindex="0">Histogram
    <div role="tooltip"><strong>Training data · {len(valid):,} values</strong>{chart}</div></div>"""


HISTOGRAM_STYLE = """
<style>
.mp-association {display:inline-block; margin-left:12px; font-size:.85rem;
                 cursor:help; font-variant-numeric:tabular-nums; text-decoration:underline dotted}
.mp-hist {position:relative; display:inline-block; color:#021bc3; font-size:.85rem;
          cursor:help; text-decoration:underline dotted; text-underline-offset:3px}
.mp-hist [role=tooltip] {display:none; position:absolute; left:0; bottom:100%; width:min(260px,72vw);
    padding:12px; background:white; color:#001e5f; border:1px solid #bac9e4; border-radius:9px;
    box-shadow:0 4px 16px #001e5f24; font-size:12px; z-index:100; pointer-events:none}
.mp-hist:hover [role=tooltip], .mp-hist:focus-visible [role=tooltip] {display:block}
.mp-hist strong {display:block; margin-bottom:6px}
.mp-bars {display:flex; gap:2px; align-items:end; height:78px; border-bottom:1px solid #bac9e4}
.mp-hist i {display:block; background:#021bc3; border-radius:2px 2px 0 0}
.mp-bars i {flex:1}
.mp-range {display:flex; justify-content:space-between}
.mp-category {display:grid; grid-template-columns:42% 40% auto; gap:4px; align-items:center}
.mp-category span {overflow:hidden; text-overflow:ellipsis; white-space:nowrap}
.mp-category i {height:9px}
</style>
"""


def target_association(x, y, kind, task, levels=None):
    """Compare complete training pairs without imposing an order on nominal labels."""
    classes = sorted(y.dropna().unique()) if task == "Classification" else []
    valid = x.notna() & y.notna()
    x, y = x[valid], y[valid]
    if len(x) < 2 or x.nunique() < 2 or y.nunique() < 2:
        return "—", "Need two or more complete training pairs with variation in both columns."
    note = f"{len(x):,} complete training pairs. "
    if kind == "Date":
        x = x.astype("int64")
        note += "Dates use chronological order and elapsed time. "
    elif kind == "Binary":
        levels = levels or sorted(x.unique())
        if len(levels) != 2:
            return "—", "Binary features require two distinct training values."
        x = x.eq(levels[1]).astype(float)
        note += f"Input 1 = {levels[1]}. "
    if kind == "Categorical":
        return "—", "Pearson correlation requires numbers. Choose Binary for two labels."
    if task == "Classification":
        if len(classes) != 2:
            return "—", "Pearson correlation is unavailable for a multiclass target."
        positive = classes[-1]
        y = y.eq(positive).astype(float)
        note += f"Target 1 = {positive}. "
    score = x.astype(float).corr(y.astype(float))
    if not np.isfinite(score):
        return "—", "No measurable variation in the paired values."
    return f"r = {score:.3f}", note + "Pearson correlation with the target, from −1 to +1. The sign indicates direction."


def association_html(x, y, kind, task, levels=None):
    text, explanation = target_association(x, y, kind, task, levels)
    return f'<span class="mp-association" title="{escape(explanation)}">{text}</span>'


def distribution(label, study, name, kind, levels=None):
    values = study["data"][name]
    if kind == "Date":
        values = parse_dates(values)
    elif kind == "Binary":
        values = binary_labels(values)
    elif kind == "Numeric":
        values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        values = values.replace(r"^\s*$", np.nan, regex=True)
    counts = {part: int(values.iloc[study[part]].isna().sum()) for part in ("train", "val", "test")}
    val = counts["val"] if len(study["val"]) else "CV folds"
    label.caption(f"Missing: Train {counts['train']} · Val {val} · Test {counts['test']}")
    training = values.iloc[study["train"]]
    html = histogram_html(training, kind)
    if name != study["target"]:
        target = study["data"][study["target"]].iloc[study["train"]]
        html += association_html(training, target, kind, study["task"], levels)
    label.html(html)


def controls(left, right, kind, saved, key, locked, training_column=None):
    categorical = kind == "Categorical"
    date = kind == "Date"
    missing = ["Keep missing", "Most frequent"]
    if categorical:
        missing.append("Missing label")
    elif kind == "Binary":
        missing.append("Zero")
    elif not date:
        missing.extend(["Median", "Mean", "Zero"])
    missing.extend(["Exclude row", "Exclude column"])
    selected = saved.get("missing", "Keep missing")
    fill = left.selectbox(
        "Missing values", missing, index=missing.index(selected) if selected in missing else 0,
        key=key + "_fill", disabled=locked,
        help="Exclude row skips observations missing this value before imputation, including new predictions. Exclude column removes the entire feature. Replacement statistics use training rows only.")
    if fill == "Exclude column":
        right.caption("This column will be left out of the model.")
        return {"missing": fill, "steps": []}
    if kind == "Binary":
        levels = sorted(binary_labels(training_column).dropna().unique().tolist())
        if len(levels) != 2:
            right.warning(f"Found {len(levels)} distinct training values. Binary needs exactly two.")
        else:
            positive = next((v for v in levels if v.lower() in ("1", "yes", "true", "y", "on")), levels[-1])
            if set(saved.get("levels", [])) == set(levels):
                positive = saved["levels"][1]
            one = right.selectbox("Value coded as 1", levels, index=levels.index(positive),
                key=key + "_one", disabled=locked,
                help="The other value becomes 0. This mapping is saved with the pipeline. Zero imputation uses the value coded as 0.")
            levels = [v for v in levels if v != one] + [one]
            right.text(f"0 = {levels[0]} · 1 = {one}")
        return {"kind": "Binary", "levels": levels, "missing": fill, "steps": []}
    if date:
        right.markdown("**Encoding**")
        choices = ["Ignored", "Numerical", "Binary"]
        parts = {}
        columns = right.columns(2)
        for i, part in enumerate(DATE_PARTS):
            initial = saved.get("date_parts", {}).get(part, "Ignored")
            parts[part] = columns[i % 2].selectbox(
                part, choices, index=choices.index(initial), key=key + str(i), disabled=locked,
                help="Numerical produces one number. Binary produces one 0/1 column per bit, starting at bit 0. Weekdays run from Monday (1) through Sunday (7). Ignored produces no columns.")
        right.caption("Use YYYY-MM-DD. Invalid dates count as missing. Monday = 1, Sunday = 7.")
        return {"missing": fill, "steps": [], "date_parts": parts}
    if categorical:
        choices = ["One-hot", "Ordinal"]
        steps = [right.selectbox("Encoding", choices, index=1 if saved.get("steps") == ["Ordinal"] else 0,
                 key=key + "_encoding", disabled=locked,
                 help="One-hot creates binary columns for categories. Ordinal assigns integer codes in sorted order, which can imply an ordering.")]
    else:
        options = list(MATH) + list(SCALERS)
        steps = right.multiselect(
            "Transformations & scaling", options, default=[s for s in saved.get("steps", []) if s in options],
            placeholder="No transformation", key=key + "_steps", disabled=locked,
            help="Steps run in selection order and replace this column. Standard uses the mean and standard deviation, Robust uses the median and interquartile range, Min–max maps to 0–1, and Max absolute divides by the largest magnitude.")
    return {"missing": fill, "steps": steps}


def lag_editor(study, cfg, saved, kinds, locked):
    st.subheader("Lagged features")
    st.caption("Choose a time column and the identifiers that define one series, then check the features to lag.")
    prior = {name: spec["lag"] for name, spec in saved.items() if "lag" in spec}
    choices = [None, *kinds]
    previous = next((lag["time"] for lag in prior.values()), None)
    time = st.selectbox("Temporal feature", choices, index=choices.index(previous) if previous in choices else 0,
                        format_func=lambda c: "Select a date or period column" if c is None else c,
                        key="cfg_lag_time", disabled=locked,
                        help="Use a complete numeric period or date. Uncheck the input above if it should only determine sort order. Time and matching columns must identify a unique row.")
    if time is None:
        return {}
    options = [c for c in study["data"] if c not in (time, study["target"])]
    default_match = next((lag.get("match", []) for lag in prior.values()), [])
    match = st.multiselect("Match observations by", options,
        default=[c for c in default_match if c in options], key=f"cfg_lag_match_{choices.index(time)}",
        placeholder="Choose SKU, store or other IDs",
        disabled=locked, help="Select all columns that identify the same item across periods. Leave empty only for one series with unique times. Uncheck these inputs above to use them only for matching.")
    st.caption("Each time and ID combination must be unique. A lag of 1 looks for the same IDs in the preceding distinct period. Choosing 2 periods creates both lag 1 and lag 2. Missing matches follow the selected missing-value rule.")
    if not (set(kinds) - set(match) - {time}):
        st.info("Leave at least one column available as a lag source.")
    def require_input(name):
        if name not in cfg["feature_rules"]:
            kind = kinds.get(name, "Categorical")
            cfg["numeric" if kind == "Numeric" else "categorical"].append(name)
            cfg["feature_rules"][name] = {"input_only": True, "kind": kind, "missing": "Keep missing", "steps": []}
        return cfg["feature_rules"][name]

    scores = {}
    first_source = True
    for i, (source, kind) in enumerate(kinds.items()):
        if source == time or source in match:
            continue
        if not first_source:
            st.html('<hr style="border:0;border-top:1px dashed #8296b8;margin:4px 0">')
        first_source = False
        key = f"cfg_lag_{i}"
        original = prior.get(source, {})
        check, number, fill = st.columns([1.5, 1, 1.5], vertical_alignment="center")
        title = re.sub(r"([\\`*_{}\[\]()#+.!|$<>~])", r"\\\1", source)
        if not check.checkbox(title, value=bool(original), key=key + "_use", disabled=locked,
                              help="Create one predictor for each earlier period. The checkbox above controls whether the current value is also included."):
            continue
        periods = number.number_input("Periods back", min_value=1, max_value=len(study["train"])-1,
                                      value=original.get("periods", 1), step=1, key=key + "_periods", disabled=locked,
                                      help="Choose 2 to add both the previous period and the period before it for the same IDs.")
        require_input(time)
        for column in match:
            require_input(column)
        rule = require_input(source)
        name = f"{source}_lag_{periods}"
        lag = dict(name=name, time=time, match=match, periods=periods, kind=kind, steps=[])
        if not locked or original.get("cumulative"):
            lag["cumulative"] = True
        fills = ["Exclude row", "Keep missing", "Most frequent"]
        if kind == "Numeric":
            fills += ["Median", "Mean", "Zero"]
        elif kind == "Binary":
            lag["levels"] = rule.get("levels") or sorted(binary_labels(study["data"][source].iloc[study["train"]]).dropna().unique().tolist())
            fills.append("Zero")
        elif kind == "Date":
            lag["date_parts"] = rule.get("date_parts", {})
            if not any(mode != "Ignored" for mode in lag["date_parts"].values()):
                lag["date_parts"] = dict.fromkeys(DATE_PARTS, "Numerical")
                check.caption("Lag uses all four calendar parts.")
        else:
            lag["steps"] = ["One-hot"]
            fills.append("Missing label")
        default = original.get("missing")
        lag["missing"] = fill.selectbox(
            "Missing lag values", fills, index=fills.index(default) if default in fills else 0,
            key=key + "_fill", disabled=locked,
            help="Exclude a row if any requested lag is missing, or choose how to fill the gaps. Earlier observations still supply history.")
        rule["lag"] = lag
        for _, spec in lag_specs({source: rule}):
            check.text(spec["name"])
            scores[spec["name"]] = check.empty()
    return scores


def feature_editor(study, save_project, go_stage):
    feature_kinds = {}
    state = st.session_state
    locked = state.final is not None
    applied = state.config
    saved = applied.get("feature_rules", {})
    train = study["data"].iloc[study["train"]]
    cfg = default_config(study)
    cfg.update(numeric=[], categorical=[], graph=None, feature_rules={}, formulas=[])
    legacy = "feature_rules" not in applied and "pipeline" in state.completed_steps
    if legacy and locked:
        st.info("This study uses an older pipeline. The feature settings below do not represent its saved transformations.")
    elif legacy:
        st.info("An existing pipeline is active. The rows below are a new draft. Apply them only if you want to replace that pipeline.")
    st.caption("Check the features to include. Hover over Histogram for training data. Missing counts show training, validation (Val) and test rows separately.")
    st.caption("Pearson r uses complete training pairs only. Hover for details. A dash means correlation is unavailable.")
    st.html(HISTOGRAM_STYLE)
    for i, name in enumerate(train.columns):
        if name == study["group"]:
            continue
        key = f"cfg_feature_{i}"
        target = name == study["target"]
        prior = applied.get("inactive_features", {}).get(name, saved.get(name, {}))
        with st.container(border=True):
            label, role, fill, steps = st.columns([1.55, 1, 1.15, 2], vertical_alignment="top")
            label = label.container(gap=None)
            # Column names are user data, not Markdown links or formatting.
            title = re.sub(r"([\\`*_{}\[\]()#+.!|$<>~])", r"\\\1", name)
            included = label.checkbox(title, value=target or (not saved.get(name, {}).get("input_only") and (bool(prior) or name in applied["numeric"] + applied["categorical"])),
                key=key+"_include", disabled=target or locked,
                help="The target is required for training and is never a predictor." if target else "Uncheck to omit this column from training and future prediction inputs.")
            if target:
                role.badge("Target", color="blue")
                steps.caption("Required outcome · never used as a predictor.")
                kind = "Numeric" if study["task"] == "Regression" else "Categorical"
                distribution(label, study, name, kind)
                continue
            kinds = ["Numeric", "Categorical", "Binary", "Date"]
            initial = prior.get("kind", "Date" if "date_parts" in prior else
                                "Numeric" if name in applied["numeric"] or
                                (name not in applied["categorical"] and pd.api.types.is_numeric_dtype(train[name])) else "Categorical")
            kind = role.selectbox("Feature type", kinds, index=kinds.index(initial), key=key + "_type",
                                  disabled=locked or not included,
                                  help="Use Numeric for measurements, Categorical for labels, Binary for two values, or Date for calendar features.")
            feature_kinds[name] = kind
            if not included:
                distribution(label, study, name, kind, prior.get("levels"))
                steps.caption("Excluded from the model.")
                continue
            spec = controls(fill, steps, kind, prior, key + kind, locked, train[name])
            distribution(label, study, name, kind, spec.get("levels"))
            if spec["missing"] == "Exclude column" or (kind == "Date" and all(v == "Ignored" for v in spec["date_parts"].values())):
                cfg.setdefault("inactive_features", {})[name] = dict(spec, kind=kind)
                if "date_parts" in spec:
                    steps.caption("Select a date part to include this feature.")
                continue
            cfg["numeric" if kind == "Numeric" else "categorical"].append(name)
            cfg["feature_rules"][name] = spec

    lag_scores = {}
    if study.get("split_strategy") == "Sequential":
        lag_scores = lag_editor(study, cfg, saved, feature_kinds, locked)
        lag_placeholder = st.empty()
    elif not locked and any("lag" in rule for rule in saved.values()):
        st.warning("This older pipeline uses lags with a random split. Applying these settings will remove the lags. Existing experiments keep their original settings.")

    st.subheader("Custom features")
    st.caption("Use numeric inputs after filling gaps and before scaling. Each formula adds a column and can reference earlier formulas. Row exclusions are checked before filling gaps.")
    with st.expander("Formula examples and available inputs"):
        inputs = [c for c, rule in cfg["feature_rules"].items() if not rule.get("input_only") and (c in cfg["numeric"] or rule.get("kind") == "Binary")]
        st.text("Numeric and binary inputs: " + ", ".join(f"[{c}]" for c in inputs))
        for source, math in [
            (r"\frac{[distance_km]}{[weight_kg]}", r"\frac{\text{distance\_km}}{\text{weight\_kg}}"),
            (r"\sqrt{[order value]} + [units]^2", r"\sqrt{\text{order value}} + \text{units}^{2}"),
            (r"\log{1 + [distance_km]} \times [weight_kg]", r"\log(1 + \text{distance\_km}) \times \text{weight\_kg}"),
        ]:
            code, rendered = st.columns(2, vertical_alignment="center")
            code.code(source, language=None)
            rendered.latex(math)
        st.caption("Replace the example names with your columns. Use +, −, *, /, ^, parentheses, fractions, sqrt, log (natural), log1p, exp, abs, sin or cos. Undefined results such as division by zero become missing.")
    formulas = applied.get("formula_draft", applied.get("formulas", []))
    count = st.number_input("Number of custom features", 0, 30, len(formulas), key="cfg_formula_count",
                            disabled=locked, help="Increase to add a formula. Decrease to remove formulas from the bottom. Changes take effect when you apply the pipeline.")
    formula_scores = {}
    for i in range(count):
        entry = formulas[i] if i < len(formulas) else {}
        key = f"cfg_formula_{i}"
        with st.container(border=True):
            a, b = st.columns([1, 2])
            name = a.text_input("New feature name", entry.get("name", ""), key=key + "_name", disabled=locked,
                                help="Choose a unique name that does not already appear in the dataset.").strip()
            formula = b.text_input("Formula", entry.get("formula", ""), key=key + "_text", disabled=locked,
                                   placeholder=r"\frac{[distance_km]}{[weight_kg]}", max_chars=500,
                                   help="Wrap column names in square brackets. Use * for multiplication and ^ for powers. Only included numeric or binary predictors and earlier formulas are allowed.")
            formula_scores[name] = st.empty()
            left, right = st.columns([1, 2])
            cfg["formulas"].append(dict(name=name, formula=formula,
                **controls(left, right, "Numeric", entry, key, locked)))

    if any(item["missing"] == "Exclude column" for item in cfg["formulas"]):
        cfg["formula_draft"] = cfg["formulas"]
        cfg["formulas"] = [item for item in cfg["formulas"] if item["missing"] != "Exclude column"]
    changed = cfg != applied
    apply = st.button("Apply pipeline", type="primary", disabled=locked)
    restore_preview = not changed and (cfg["formulas"] or lag_scores) and "cfg_feature_preview" not in state
    if apply or restore_preview:
        try:
            validate_config(study, cfg)
            builder = FeatureSteps(cfg["numeric"], cfg["categorical"], cfg["feature_rules"],
                                   cfg["formulas"], cfg["missing_rules"])
            selected = filtered_study(study, cfg, ("train", "val", "test"))
            preview = builder.fit_transform(selected["data"].iloc[selected["train"]])
        except (ValueError, TypeError, OverflowError) as error:
            st.error(f"Pipeline unchanged. {error}")
            return
        if lag_scores:
            state.cfg_lag_preview, state.cfg_lag_counts = lag_preview(selected.get("lag_histories", {}).get("train", builder.fitted_), cfg["feature_rules"])
        state.cfg_formula_scores = {
            item["name"]: association_html(preview[item["name"]], train.loc[preview.index, study["target"]], "Numeric", study["task"])
            for item in cfg["formulas"]}
        for name in lag_scores:
            if name in preview:
                state.cfg_formula_scores[name] = association_html(preview[name], train.loc[preview.index, study["target"]], "Numeric", study["task"])
        state.cfg_feature_preview = preview.head(12)
        state.cfg_dropped = [len(study[p]) - len(selected[p]) for p in ("train", "val", "test")]
        state.cfg_unfilled = preview.columns[preview.isna().any()].tolist()
        if apply:
            state.config = cfg
            state.pending_edits.pop("pipeline", None)
            if changed:
                invalidate_from(state, "train")
            complete(state, "pipeline")
            message = "Applied feature settings and formulas"
            if lag_scores:
                first = next(rule["lag"] for rule in cfg["feature_rules"].values() if "lag" in rule)
                keys = [first["time"], *first["match"]]
                message += " with lags " + ", ".join(lag_scores) + " matched by " + ", ".join(keys)
            save_project(message)
            changed = False
            st.success(f"Pipeline applied with {preview.shape[1]} output features.")
    if changed and not locked:
        st.caption("Apply these settings to replace the current pipeline. Earlier experiments keep their original settings.")
    elif not changed and "cfg_feature_preview" in state:
        if lag_scores and "cfg_lag_preview" in state:
            with lag_placeholder.container():
                st.success("Time and matching columns uniquely identify all retained rows.")
                for column, matched in state.cfg_lag_counts.items():
                    st.text(f"{column} · {matched:,} matched · {len(state.cfg_lag_preview) - matched:,} unmatched training rows")
                st.caption("Training rows before lag exclusions and imputation. A blank matched period means there was no earlier row for these IDs. A matched period with a blank value means the source itself was missing.")
                dataframe(state.cfg_lag_preview, hide_index=True, width="stretch", height=260)
        for name, score in state.get("cfg_formula_scores", {}).items():
            if name in lag_scores:
                lag_scores[name].html(score)
            if name in formula_scores:
                formula_scores[name].html("After processing " + score)
        if any(state.get("cfg_dropped", [])):
            a, b, c = state.cfg_dropped
            st.info(f"Rows excluded · Training {a} · Validation {b} · Test {c}")
        if state.get("cfg_unfilled"):
            st.warning("Some models require complete inputs. Missing values remain in " + ", ".join(state.cfg_unfilled))
        st.caption("Transformed training rows · first 12")
        dataframe(state.cfg_feature_preview, hide_index=True, width="stretch")
    if st.button("Continue to model training", disabled="pipeline" not in state.completed_steps or
                 (changed and not locked and not legacy),
                 help="Continue with the currently applied pipeline. Unapplied edits remain drafts."):
        go_stage(3)
