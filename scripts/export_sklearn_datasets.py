"""Export the six bundled scikit-learn tabular datasets without downloading data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn import datasets


ROOT = Path(__file__).resolve().parents[1]


def main():
    destination = ROOT / 'data'
    descriptions = destination / 'sklearn_sources'
    descriptions.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, task in [
        ('iris', 'Classification'), ('wine', 'Classification'),
        ('breast_cancer', 'Classification'), ('diabetes', 'Regression'),
        ('digits', 'Classification'), ('linnerud', 'Multi-output regression'),
    ]:
        bunch = getattr(datasets, 'load_' + name)(as_frame=True)
        frame = bunch.frame.copy()
        # Keep the original numeric labels, column names, values, and row order.
        filename = f'sklearn_{name}.csv'
        frame.to_csv(destination / filename, index=False)
        restored = pd.read_csv(destination / filename)
        assert list(restored.columns) == list(frame.columns)
        np.testing.assert_allclose(restored.to_numpy(), frame.to_numpy(), rtol=1e-12, atol=1e-14)
        targets = list(bunch.target.columns) if isinstance(bunch.target, pd.DataFrame) else [bunch.target.name]
        entry = {
            'file': filename, 'rows': len(frame), 'predictors': len(bunch.feature_names),
            'targets': targets, 'task': task,
            'loader': 'sklearn.datasets.load_' + name,
            'documentation': f'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_{name}.html',
        }
        if task == 'Classification':
            entry['class_labels'] = {str(i): str(label) for i, label in enumerate(bunch.target_names)}
        if name == 'diabetes':
            entry['note'] = 'Default scaled=True: features are mean-centered and scaled by standard deviation times sqrt(n_samples).'
        if name == 'digits':
            entry['note'] = '64 pixel predictors plus target exceed the app limit of 60 columns. Original data retained.'
        if name == 'linnerud':
            entry['note'] = '20 rows fall below the app minimum of 40. Three targets require multi-output regression, which the app does not support.'
        entries.append(entry)
        (descriptions / f'{name}.rst').write_text(bunch.DESCR, encoding='utf-8')
        print(f'{filename}: {len(frame)} rows, {len(frame.columns)} columns, targets={targets}')
    (descriptions / 'catalog.json').write_text(
        json.dumps({'scikit_learn_version': sklearn.__version__, 'datasets': entries}, indent=2) + '\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
