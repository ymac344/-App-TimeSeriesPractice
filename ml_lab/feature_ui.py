"""Default feature-by-feature pipeline editor."""
import streamlit as st

from ml_lab.display import dataframe
from ml_lab.engine import default_config, validate_config
from ml_lab.feature_steps import FeatureSteps, MATH, SCALERS
from ml_lab.progress import complete, invalidate_from


def controls(left, right, kind, saved, key, locked):
    categorical = kind == "Categorical"
    missing = (["Most frequent", "Missing label", "Keep missing"] if categorical else
               ["Keep missing", "Median", "Mean", "Most frequent", "Zero"])
    selected = saved.get("missing", "Keep missing")
    fill = left.selectbox(
        "Missing values", missing, index=missing.index(selected) if selected in missing else 0,
        key=key + "_fill", disabled=locked,
        help=("Use the most common training category, add a separate missing label, or keep gaps for the encoder."
              if categorical else "Fill gaps before transformations. Statistics are learned separately in each training fold. Some models cannot accept remaining gaps."))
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


def feature_editor(study, save_project, go_stage):
    state = st.session_state
    locked = state.final is not None
    applied = state.config
    saved = applied.get("feature_rules", {})
    train = study["data"].iloc[study["train"]]
    cfg = default_config(study)
    cfg.update(numeric=[], categorical=[], graph=None, feature_rules={}, formulas=[])
    if not saved and (applied.get("graph") is None or applied["graph"]["nodes"]):
        st.info("An existing pipeline is active. The rows below are a new draft. Apply them only if you want to replace that pipeline.")
    st.caption("Choose a type or exclude a feature. Missing counts use training rows only. Steps run from left to right.")
    for i, name in enumerate(train.columns):
        if name in (study["target"], study["group"]):
            continue
        key = f"cfg_feature_{i}"
        with st.container(border=True):
            label, role, fill, steps = st.columns([1.2, 1, 1.15, 2], vertical_alignment="center")
            label.text(name)
            label.caption(f"{train[name].isna().sum():,} missing")
            kinds = ["Numeric", "Categorical", "Exclude"]
            initial = 0 if name in applied["numeric"] else 1 if name in applied["categorical"] else 2
            kind = role.selectbox("Feature type", kinds, index=initial, key=key + "_type", disabled=locked,
                                  help="Use Numeric for measurements and Categorical for labels. Exclude identifiers and information unavailable at prediction time.")
            if kind == "Exclude":
                continue
            cfg[kind.lower()].append(name)
            cfg["feature_rules"][name] = controls(fill, steps, kind, saved.get(name, {}), key + kind, locked)

    st.subheader("Custom features")
    st.caption("Use numeric inputs after filling gaps and before scaling. Each formula adds a column and can reference earlier formulas.")
    with st.expander("Formula examples and available inputs"):
        st.text("Numeric inputs: " + ", ".join(f"[{c}]" for c in cfg["numeric"]))
        st.code(r"""\frac{[distance_km]}{[weight_kg]}
\sqrt{[order value]} + [units]^2
\log{1 + [distance_km]} \times [weight_kg]""", language=None)
        st.caption("Replace the example names with your columns. Use +, −, *, /, ^, parentheses, fractions, sqrt, log (natural), log1p, exp, abs, sin or cos. Undefined results such as division by zero become missing.")
    formulas = applied.get("formulas", [])
    count = st.number_input("Number of custom features", 0, 30, len(formulas), key="cfg_formula_count",
                            disabled=locked, help="Increase to add a formula. Decrease to remove formulas from the bottom. Changes take effect when you apply the pipeline.")
    for i in range(count):
        entry = formulas[i] if i < len(formulas) else {}
        key = f"cfg_formula_{i}"
        with st.container(border=True):
            a, b = st.columns([1, 2])
            name = a.text_input("New feature name", entry.get("name", ""), key=key + "_name", disabled=locked,
                                help="Choose a unique name that does not already appear in the dataset.").strip()
            formula = b.text_input("Formula", entry.get("formula", ""), key=key + "_text", disabled=locked,
                                   placeholder=r"\frac{[distance_km]}{[weight_kg]}", max_chars=500,
                                   help="Wrap column names in square brackets. Use * for multiplication and ^ for powers. Only included numeric predictors and earlier formulas are allowed.")
            left, right = st.columns([1, 2])
            cfg["formulas"].append(dict(name=name, formula=formula,
                **controls(left, right, "Numeric", entry, key, locked)))

    changed = cfg != applied
    if st.button("Apply pipeline", type="primary", disabled=locked):
        try:
            validate_config(study, cfg)
            builder = FeatureSteps(cfg["numeric"], cfg["categorical"], cfg["feature_rules"],
                                   cfg["formulas"], cfg["missing_rules"])
            preview = builder.fit_transform(train)
        except (ValueError, TypeError, OverflowError) as error:
            st.error(f"Pipeline unchanged. {error}")
            return
        state.config = cfg
        state.cfg_feature_preview = preview.head(12)
        state.cfg_unfilled = preview.columns[preview.isna().any()].tolist()
        invalidate_from(state, "train")
        complete(state, "pipeline")
        save_project("Applied feature settings and formulas")
        changed = False
        st.success(f"Pipeline applied with {preview.shape[1]} output features.")
    if changed:
        st.caption("Apply these settings to replace the current pipeline. Earlier experiments keep their original settings.")
    elif "cfg_feature_preview" in state:
        if state.get("cfg_unfilled"):
            st.warning("Some models require complete inputs. Missing values remain in " + ", ".join(state.cfg_unfilled))
        st.caption("Transformed training rows · first 12")
        dataframe(state.cfg_feature_preview, hide_index=True, width="stretch")
    if st.button("Continue to model training", disabled=changed and not locked):
        go_stage(3)
