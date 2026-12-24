"""Per-column operations and a small arithmetic language for row-wise features."""
import re

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (MaxAbsScaler, MinMaxScaler, OneHotEncoder,
                                   OrdinalEncoder, RobustScaler, StandardScaler)
from ml_lab.features import FeatureBuilder

TOKEN = re.compile(r'\[[^\]]+\]|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|\\?[a-zA-Z_]\w*|\S')
FUNCTIONS = {"sqrt": np.sqrt, "ln": np.log, "log": np.log, "exp": np.exp,
             "abs": np.abs, "sin": np.sin, "cos": np.cos, "log1p": np.log1p}
BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "^": np.power}
SCALERS = {"Standard": StandardScaler, "Min–max": MinMaxScaler,
           "Robust": RobustScaler, "Max absolute": MaxAbsScaler}
MATH = {"Signed log": lambda x: np.sign(x) * np.log1p(np.abs(x)),
        "Square": np.square, "Square root": np.sqrt, "Absolute": np.abs,
        "Natural log": np.log, "Reciprocal": np.reciprocal}
FILL = {"Keep missing": None, "Exclude row": None, "Mean": "mean", "Median": "median",
        "Most frequent": "most_frequent", "Zero": "constant", "Missing label": "constant"}


def formula_values(text, inputs):
    """Parse directly into NumPy operations. Only named numeric inputs are visible."""
    if not text.strip() or len(text) > 500:
        raise ValueError("Enter a formula of 1–500 characters.")
    tokens = TOKEN.findall(text)
    if len(tokens) > 128:
        raise ValueError("Simplify this formula or split it into smaller features.")
    aliases = {r"\times": "*", r"\cdot": "*", r"\div": "/", "×": "*", "÷": "/", "−": "-"}
    tokens = [aliases.get(t, t) for t in tokens if t not in (r"\left", r"\right")] + [""]
    pos = 0
    used = set()

    def group():
        nonlocal pos
        end = {"(": ")", "{": "}"}.get(tokens[pos])
        if not end:
            raise ValueError("Enclose each argument in parentheses or braces.")
        pos += 1
        value = expression()
        if tokens[pos] != end:
            raise ValueError(f"Expected {end} to close the expression.")
        pos += 1
        return value

    def expression(minimum=0):
        nonlocal pos
        token = tokens[pos]
        if not token:
            raise ValueError("Expected a number or a numeric feature.")
        if token in ("(", "{"):
            value = group()
        else:
            pos += 1
            function = token.removeprefix("\\")
            if token in ("+", "-"):
                value = expression(3)
                if token == "-":
                    value = -value
            elif token == r"\frac":
                value = np.divide(group(), group())
            elif function in FUNCTIONS and tokens[pos] in ("(", "{"):
                value = FUNCTIONS[function](group())
            elif token[0].isdigit() or token.startswith("."):
                value = np.float64(token)
            else:
                name = token[1:-1] if token.startswith("[") else token
                if name not in inputs:
                    raise ValueError(f"Unknown input {name!r}. Use an included numeric feature or an earlier formula.")
                used.add(name)
                value = inputs[name]
        precedence = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}
        while precedence.get(tokens[pos], -1) >= minimum:
            op = tokens[pos]
            pos += 1
            value = BINARY[op](value, expression(precedence[op] + (op != "^")))
        return value

    with np.errstate(all="ignore"):
        result = expression()
    if tokens[pos]:
        raise ValueError(f"Unexpected {tokens[pos]!r}. Use * for multiplication.")
    if not used:
        raise ValueError("Reference at least one numeric feature.")
    return np.where(np.isfinite(result), result, np.nan)


DATE_PARTS = {"Year": ("year", 14), "Month": ("month", 4),
              "Day of week": ("day_of_week", 3), "Day of month": ("day", 5)}


def parse_dates(series):
    # Parse separately by value so a batch's first row cannot change the format.
    return pd.to_datetime(series.astype("string"), format="mixed", errors="coerce", utc=True)


def date_outputs(name, spec, raw, fitted, fitting):
    dates = parse_dates(raw)
    if spec["missing"] == "Most frequent":
        key = "date:" + name
        if fitting:
            modes = dates.mode()
            if modes.empty:
                raise ValueError(f"{name}: no valid dates for imputation.")
            fitted[key] = modes.iloc[0].isoformat()
        dates = dates.fillna(pd.Timestamp(fitted[key]))
    for part, (attribute, width) in DATE_PARTS.items():
        mode = spec["date_parts"].get(part, "Ignored")
        if mode == "Ignored":
            continue
        values = getattr(dates.dt, attribute).to_numpy(dtype=float, na_value=np.nan)
        if part == "Day of week":
            values += 1
        prefix = name + "_" + part.lower().replace(" ", "_")
        if mode == "Numerical":
            yield prefix, values
        elif mode == "Binary":
            for bit in range(width):
                yield f"{prefix}_bit{bit}", (values // (2 ** bit)) % 2
        else:
            raise ValueError(f"Invalid date encoding for {name}.")


def binary_labels(series):
    # CSV readers can return 0.0/1.0 instead of 0/1 when blanks are present.
    return (series.astype("string").str.strip().replace("", pd.NA)
            .str.replace(r"^([+-]?\d+)\.0+$", r"\1", regex=True))


def binary_values(series, spec):
    levels = spec["levels"]
    if len(levels) != 2 or len(set(levels)) != 2:
        raise ValueError(f"{series.name}: Binary requires exactly two distinct nonmissing training values.")
    labels = binary_labels(series)
    if (labels.notna() & ~labels.isin(levels)).any():
        raise ValueError(f"{series.name}: unexpected binary value. Expected {levels[0]!r} or {levels[1]!r}.")
    return labels.map({levels[0]: 0., levels[1]: 1.}).to_numpy(dtype=float, na_value=np.nan)


def eligible_rows(frame, cfg):
    """A deterministic pre-fit mask shared by training, scoring and batch prediction."""
    keep = np.ones(len(frame), dtype=bool)
    rules = cfg.get("feature_rules", {})
    formulas = cfg.get("formulas", [])
    if not any(s["missing"] == "Exclude row" for s in [*rules.values(), *formulas]):
        return keep
    base = FeatureBuilder(cfg["numeric"], cfg["categorical"],
                          missing_rules=cfg.get("missing_rules"))._base(frame)
    for name, spec in rules.items():
        if spec["missing"] == "Exclude row":
            series = parse_dates(base[name]) if "date_parts" in spec else base[name]
            keep &= series.notna().to_numpy()
    if any(s["missing"] == "Exclude row" for s in formulas):
        inputs = {c: base[c].to_numpy(dtype=float) for c in cfg["numeric"]}
        for name, rule in rules.items():
            if rule.get("kind") == "Binary" and not rule.get("input_only"):
                inputs[name] = binary_values(base[name], rule)
        for spec in formulas:
            values = formula_values(spec["formula"], inputs)
            inputs[spec["name"]] = values
            if spec["missing"] == "Exclude row":
                keep &= np.isfinite(values)
    return keep


def lag_specs(rules):
    """Expand a depth into individual lag columns. Legacy runs keep their single offset."""
    for source, request in lag_requests(rules).items():
        depth = request["periods"]
        if not isinstance(depth, int) or not 1 <= depth <= 10000:
            raise ValueError("Periods back must be a positive integer within the dataset size.")
        if request.get("cumulative"):
            for offset in range(1, depth + 1):
                yield source, dict(request, periods=offset, name=f"{source}_lag_{offset}")
        else:
            yield source, request


def excludes_lags(rules):
    return any(spec["missing"] == "Exclude row" for spec in lag_requests(rules).values())


def prepare_rows(frame, cfg, history=None, *, batch=False):
    """Calculate raw lags before dropping rows. Excluded rows can still provide history."""
    frame = frame.iloc[eligible_rows(frame, cfg)]
    rules = cfg.get("feature_rules", {})
    if frame.empty or not excludes_lags(rules):
        return frame, history
    base = FeatureBuilder(cfg["numeric"], cfg["categorical"],
                          missing_rules=cfg.get("missing_rules"))._base(frame)
    if batch:
        values = ordered_lags(base, rules, history, False)
    else:
        if history:
            previous = pd.DataFrame(history["lag_history"])
            base = pd.concat([previous, base[list(previous.columns)]], ignore_index=True)
        history = {}
        values = ordered_lags(base, rules, history, True)
    keep = np.ones(len(frame), dtype=bool)
    columns = {}
    for _, spec in lag_specs(rules):
        name = spec["name"]
        raw = values[name].iloc[-len(frame):].set_axis(frame.index)
        columns[name] = raw
        if spec["missing"] == "Exclude row":
            valid = parse_dates(raw) if "date_parts" in spec else raw
            keep &= valid.notna().to_numpy()
    enriched = pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
    return enriched.iloc[keep], history


def remember_history(model, study, development=False):
    """Retain raw predecessor inputs even when those rows could not be scored."""
    histories = study.get("lag_histories", {})
    history = histories.get("val") if development else None
    history = history or histories.get("train")
    if history:
        model.named_steps["features"].fitted_.update(history)
    return model


def filtered_study(study, cfg, parts=("train", "val")):
    """Keep the original positions and split membership for each experiment."""
    result = study.copy()
    history = None
    enriched = []
    for part in parts:
        ids = np.asarray(study[part], dtype=int)
        if not len(ids):
            continue
        rows, history = prepare_rows(study["data"].iloc[ids], cfg, history)
        if rows.empty:
            raise ValueError(f"Missing-value rules exclude every row in {part}.")
        result[part] = rows.index.to_numpy(dtype=int)
        if history:
            enriched.append(rows.iloc[:, len(study["data"].columns):])
            if part != "test":
                result.setdefault("lag_histories", {})[part] = history
    if enriched:
        lags = pd.concat(enriched).reindex(study["data"].index)
        result["data"] = pd.concat([study["data"], lags], axis=1)
    return result


def lag_keys(frame, time, match, order_kind=None):
    """Normalize and validate one observation per combination of identifiers and period."""
    numeric = pd.to_numeric(frame[time], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if order_kind is None:
        order_kind = "numeric" if numeric.notna().all() else "date"
    order = numeric if order_kind == "numeric" else parse_dates(frame[time])
    if order.isna().any():
        raise ValueError(f"{time}: provide a valid date or numeric period on every retained row.")
    keys = pd.DataFrame({time: order.reset_index(drop=True)})
    for column in match:
        values = frame[column].astype("string").str.strip().reset_index(drop=True)
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"{column}: missing matching values. Fill them or exclude those rows.")
        keys[column] = values
    duplicate = keys.duplicated(keep=False)
    if duplicate.any():
        count = len(keys[duplicate].drop_duplicates())
        raise ValueError(f"{int(duplicate.sum())} rows share {count} duplicate combinations of "
                         f"{', '.join(keys.columns)}. Add matching columns or resolve duplicates.")
    return keys, order_kind


def lag_positions(keys, periods):
    """Return the source position or -1 for an absent key, never a different series."""
    time = keys.columns[0]
    ordinal = pd.factorize(keys[time], sort=True)[0]
    current = keys.copy()
    current[time] = ordinal
    earlier = current.copy()
    earlier[time] -= periods
    return pd.MultiIndex.from_frame(current).get_indexer(pd.MultiIndex.from_frame(earlier))


def lag_requests(rules):
    return {name: rule["lag"] for name, rule in rules.items() if "lag" in rule}


def ordered_lags(base, rules, fitted, fitting):
    """Look up earlier raw predictors across training history and the current batch."""
    requests = lag_requests(rules)
    if not requests:
        return {}
    first = next(iter(requests.values()))
    time, match = first["time"], first.get("match", [])
    keys, order_kind = lag_keys(base, time, match, fitted.get("lag_order"))
    if fitting:
        fitted["lag_order"] = order_kind
        fitted["lag_history"] = {c: base[c].tolist() for c in [time, *match, *requests]}
        combined = base.reset_index(drop=True)
    else:
        history = pd.DataFrame(fitted["lag_history"])
        previous, _ = lag_keys(history, time, match, order_kind)
        # Replaying a fitted row must not double-count it or overwrite another SKU.
        keep = ~pd.MultiIndex.from_frame(previous).isin(pd.MultiIndex.from_frame(keys))
        keys = pd.concat([previous.loc[keep], keys], ignore_index=True)
        combined = pd.concat([history.loc[keep], base[list(history)]], ignore_index=True)
    if sum(r["periods"] if r.get("cumulative") else 1 for r in requests.values()) * len(keys) > 5_000_000:
        raise ValueError("Too many lagged values. Choose fewer periods or features.")
    lagged, positions = {}, {}
    for source, request in lag_specs(rules):
        periods = request["periods"]
        if not isinstance(periods, int) or periods < 1:
            raise ValueError("Periods back must be a positive integer.")
        if periods not in positions:
            positions[periods] = lag_positions(keys, periods)[len(keys)-len(base):]
        index = positions[periods]
        if fitting and (index < 0).all():
            raise ValueError(f"{source}: no matching training rows {periods} period(s) back. Check the matching columns or choose a shorter lag.")
        # A RangeIndex has no -1 label, so reindex leaves unmatched observations missing.
        lagged[request["name"]] = combined[source].reindex(index).set_axis(base.index)
    return lagged


def lag_preview(fitted, rules):
    history = pd.DataFrame(fitted["lag_history"])
    requests = lag_requests(rules)
    first = next(iter(requests.values()))
    time = first["time"]
    keys, _ = lag_keys(history, time, first.get("match", []), fitted["lag_order"])
    counts = {}
    for source, request in lag_specs(rules):
        index = lag_positions(keys, request["periods"])
        counts[request["name"]] = int((index >= 0).sum())
        label = f"Matched period (lag {request['periods']})"
        if label not in history:
            history[label] = history[time].reindex(index).to_numpy()
        history[request["name"]] = history[source].reindex(index).to_numpy()
    order = keys.sort_values(list(keys.columns), kind="stable").index
    return history.iloc[order].reset_index(drop=True), counts


class FeatureSteps(FeatureBuilder):
    """Fit each imputer and each ordered processing step on the current fold."""
    def __init__(self, numeric, categorical, rules, formulas, missing_rules=None):
        super().__init__(numeric=numeric, categorical=categorical, missing_rules=missing_rules)
        self.rules = rules
        self.formulas = formulas

    def _run(self, X, fitting):
        base = self._base(X)
        if fitting:
            self.fitted_ = {}
        inputs, outputs = {}, {}
        specs = [(c, self.rules[c]) for c in self.numeric + self.categorical]
        lags = list(lag_specs(self.rules))
        prepared = excludes_lags(self.rules) and all(spec["name"] in X for _, spec in lags)
        if prepared:
            # These raw values were matched before exclusion and fold assignment.
            if fitting:
                first = lags[0][1]
                columns = [first["time"], *first.get("match", []), *lag_requests(self.rules)]
                _, self.fitted_["lag_order"] = lag_keys(base, first["time"], first.get("match", []))
                self.fitted_["lag_history"] = base[columns].to_dict("list")
            lagged = X
        else:
            lagged = ordered_lags(base, self.rules, self.fitted_, fitting)
        for _, lag in lags:
            base[lag["name"]] = lagged[lag["name"]]
            specs.append((lag["name"], lag))
        for name, spec in specs + [(f["name"], f) for f in self.formulas]:
            if spec.get("input_only"):
                continue
            categorical = name in self.categorical or spec.get("kind") == "Categorical"
            if "date_parts" in spec:
                for label, column in date_outputs(name, spec, base[name], self.fitted_, fitting):
                    if label in outputs:
                        raise ValueError(f"Duplicate output {label}. Rename a feature.")
                    outputs[label] = column
                continue
            if spec.get("kind") == "Binary":
                raw = binary_values(base[name], spec)
                categorical = False
            elif "formula" in spec:
                try:
                    raw = formula_values(spec["formula"], inputs)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
                if fitting and np.isnan(raw).all():
                    raise ValueError(f"{name}: formula produced no valid training values.")
            else:
                raw = base[name].to_numpy(dtype=object if categorical else float, na_value=np.nan)
            values = raw.reshape(-1, 1)
            strategy = FILL[spec["missing"]]
            if strategy:
                key = f"fill:{name}"
                if fitting:
                    fill = "(missing)" if categorical else 0.
                    self.fitted_[key] = SimpleImputer(strategy=strategy, fill_value=fill,
                                                     keep_empty_features=True).fit(values)
                values = self.fitted_[key].transform(values)
            if not categorical:
                inputs[name] = values[:, 0]
            labels = [name]
            for index, step in enumerate(spec["steps"]):
                if step in MATH:
                    with np.errstate(all="ignore"):
                        values = MATH[step](values)
                    if np.isinf(values).any() or np.isnan(values).sum() > np.isnan(inputs[name]).sum():
                        raise ValueError(f"{name}: {step} is undefined for some values. Check the domain or use a formula with imputation.")
                    continue
                key = f"{index}:{name}"
                if fitting:
                    if step == "One-hot":
                        transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=25)
                    elif step == "Ordinal":
                        transformer = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
                    else:
                        transformer = SCALERS[step]()
                    self.fitted_[key] = transformer.fit(values)
                transformer = self.fitted_[key]
                values = transformer.transform(values)
                if step == "One-hot":
                    labels = transformer.get_feature_names_out([name])
            if len(X) * (len(outputs) + len(labels)) > 5_000_000:
                raise ValueError("Too many output cells. Exclude high-cardinality features.")
            for label, column in zip(labels, values.T):
                if label in outputs:
                    raise ValueError(f"Duplicate output {label}. Rename a feature.")
                outputs[str(label)] = column
        if not outputs:
            raise ValueError("Select at least one predictor or date part.")
        if len(outputs) * len(X) > 5_000_000:
            raise ValueError("Too many output cells. Choose fewer encodings.")
        return pd.DataFrame(outputs, index=X.index)

    def fit_transform(self, X, y=None):
        result = self._run(X, True)
        self.output_names_ = list(result)
        return result

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        return self._run(X, False)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.output_names_, dtype=object)
