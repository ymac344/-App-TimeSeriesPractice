"""Deterministic features and training-only clipping, persisted with the pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from ml_lab.missing import replace_markers

class FeatureBuilder(TransformerMixin, BaseEstimator):
    # Bundles exported before marker support do not have this instance attribute.
    missing_rules = None
    convert_types = True

    def __init__(self, numeric=(), categorical=(), logs=(), squares=(), interactions=(), ratios=(), clip=0.0, missing_rules=None, convert_types=True):
        self.numeric = numeric
        self.categorical = categorical
        self.logs = logs
        self.squares = squares
        self.interactions = interactions
        self.ratios = ratios
        self.clip = clip
        self.missing_rules = missing_rules
        self.convert_types = convert_types

    def _base(self, X):
        X = replace_markers(X, getattr(self, 'missing_rules', None))
        required = list(self.numeric) + list(self.categorical)
        missing = set(required) - set(X.columns)
        if missing:
            raise ValueError('Missing input columns: ' + ', '.join(sorted(missing)))
        if not getattr(self,'convert_types',True):
            return X[required].copy()
        out = pd.DataFrame(index=X.index)
        for c in self.numeric:
            numeric = pd.to_numeric(X[c], errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
            out[c] = replace_markers(numeric.to_frame(c), getattr(self, 'missing_rules', None))[c]
        for c in self.categorical:
            s = X[c].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
            out[c] = s.replace('', np.nan).astype(object)
        return out

    def fit(self, X, y=None):
        frame = self._base(X)
        self.bounds_ = {c: (float(frame[c].quantile(self.clip)), float(frame[c].quantile(1-self.clip)))
                        for c in self.numeric} if self.clip else {}
        self.feature_names_in_ = np.asarray(list(self.numeric) + list(self.categorical), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        out = self._base(X)
        for c, (low, high) in self.bounds_.items():
            out[c] = out[c].clip(low, high)
        for c in self.logs:
            out['log__'+c] = np.sign(out[c]) * np.log1p(np.abs(out[c]))
        for c in self.squares:
            out['square__'+c] = out[c] ** 2
        for a,b in self.interactions:
            out['product__'+a+'__'+b] = out[a] * out[b]
        for a,b in self.ratios:
            out['ratio__'+a+'__'+b] = out[a] / out[b].replace(0, np.nan)
        if getattr(self,'convert_types',True) or self.logs or self.squares or self.interactions or self.ratios:
            return out.replace([np.inf, -np.inf], np.nan)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.numeric)+list(self.categorical)+['log__'+c for c in self.logs]
                          +['square__'+c for c in self.squares]
                          +['product__'+a+'__'+b for a,b in self.interactions]
                          +['ratio__'+a+'__'+b for a,b in self.ratios], dtype=object)
