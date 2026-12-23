"""Domain-neutral sample tables for trying the upload-driven workflow."""
import numpy as np
import pandas as pd


def sample_data(n=900, seed=2026, task='Regression'):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    category = rng.choice(['A', 'B', 'C'], n)
    signal = 3*x + 2*y + x*y + (category == 'B') + rng.normal(0, .5, n)
    target = np.where(signal > 0, 'Yes', 'No') if task == 'Classification' else signal
    return pd.DataFrame({'feature_1': x, 'feature_2': y, 'category': category, 'target': target})
