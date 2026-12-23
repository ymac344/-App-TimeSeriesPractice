"""Explicit missing-value markers shared by EDA and saved pipelines."""
import numpy as np
import pandas as pd


def normalize_rules(rules):
    return {'all': list(dict.fromkeys(str(v).strip() for v in rules.get('all', []) if str(v).strip())),
            'columns': {c: list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))
                        for c, values in rules.get('columns', {}).items() if values}}


def replace_markers(frame, rules):
    out = frame.copy()
    rules = normalize_rules(rules or {})
    for column in out:
        markers = rules['all'] + rules['columns'].get(column, [])
        if not markers:
            continue
        values = out[column]
        mask = values.astype('string').str.strip().isin(markers) & values.notna()
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            numeric = pd.to_numeric(pd.Series(markers), errors='coerce').dropna()
            mask |= values.isin(numeric)
        out[column] = values.mask(mask, np.nan)
    return out


def apply_study_markers(study, rules):
    # Rebuild from the original post-split table so rules can be removed reversibly.
    from ml_lab.engine import fingerprint
    rules = normalize_rules(rules)
    original = study.get('missing_original_data', study['data'])
    splits = study.get('missing_original_splits', {p: study[p].copy() for p in ('train','val','test')})
    clean = replace_markers(original, rules)
    keep = clean[study['target']].notna().to_numpy()
    if study['group'] and clean.loc[keep, study['group']].isna().any():
        raise ValueError('These markers would remove group identifiers. Use a column-specific rule that preserves the grouping column.')
    remap = np.full(len(clean), -1, dtype=int)
    remap[keep] = np.arange(keep.sum())
    updated_splits = {p: remap[ids][remap[ids] >= 0] for p, ids in splits.items()}
    clean = clean.loc[keep].reset_index(drop=True)
    if len(clean) < 40 or min(len(ids) for p,ids in updated_splits.items() if p!='val' or len(splits['val'])) < 5:
        raise ValueError('Removing missing targets must leave at least 40 labeled rows and 5 rows in each partition.')
    if study['task'] == 'Classification':
        classes = set(clean[study['target']])
        if len(classes) < 2 or any(set(clean.iloc[ids][study['target']]) != classes for ids in updated_splits.values() if len(ids)):
            raise ValueError('After removing missing targets, every partition must still contain every class, with at least two classes.')
    initial_dropped = study.get('missing_initial_dropped_target', study['dropped_target'])
    return {**study, **updated_splits, 'data': clean, 'missing_rules': rules,
            'missing_original_data': original, 'missing_original_splits': splits,
            'missing_initial_dropped_target': initial_dropped,
            'dropped_target': initial_dropped + int((~keep).sum()), 'fingerprint': fingerprint(clean)}
