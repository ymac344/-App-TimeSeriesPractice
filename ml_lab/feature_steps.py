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
FILL = {"Keep missing": None, "Mean": "mean", "Median": "median",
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
        for name, spec in specs + [(f["name"], f) for f in self.formulas]:
            categorical = name in self.categorical
            if "formula" in spec:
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
