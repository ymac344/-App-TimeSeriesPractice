"""Training-only feature-pair exploration."""
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def numeric_predictors(study):
    return [c for c in study['data'].select_dtypes(include='number').columns
            if c not in (study['target'], study['group'])]


def pair_scatter(study, x, y):
    frame = study['data'].iloc[study['train']][[x, y, study['target']]].copy()
    frame[[x, y]] = frame[[x, y]].replace([np.inf, -np.inf], np.nan)
    clean = frame.dropna(subset=[x, y])
    if study['task'] == 'Classification':
        clean = clean.copy()
        clean[study['target']] = clean[study['target']].astype(str)
        options = dict(color_discrete_sequence=px.colors.qualitative.Dark24)
    else:
        options = dict(color_continuous_scale='Viridis')
    figure = px.scatter(clean, x=x, y=y, color=study['target'], opacity=.7,
                        title=f'{x} vs {y}', **options)
    figure.update_layout(legend_title_text=study['target'], height=460)
    return figure, len(frame)-len(clean)


def rank_class_pairs(study):
    """Class-balanced centroid separation, normalized to [0, 1].

    Each pair uses complete finite training rows and equal weight per class.
    Standardizing each coordinate makes the score invariant to feature units.
    This is a descriptive linear-separation heuristic, not model accuracy.
    """
    columns = ['X', 'Y', 'Separation score', 'Rows used']
    if study['task'] != 'Classification':
        return pd.DataFrame(columns=columns)
    train = study['data'].iloc[study['train']]
    labels = train[study['target']].astype(str).to_numpy()
    classes = np.unique(labels)
    results = []
    for x, y in combinations(numeric_predictors(study), 2):
        values = train[[x, y]].to_numpy(dtype=float)
        valid = np.isfinite(values).all(axis=1)
        values, pair_labels = values[valid], labels[valid]
        if len(values) < 2:
            continue
        scale = values.std(axis=0)
        if np.any(scale == 0):
            continue
        values = (values-values.mean(axis=0))/scale
        groups = [values[pair_labels == label] for label in classes]
        if any(len(group) < 2 for group in groups):
            continue
        centers = np.array([group.mean(axis=0) for group in groups])
        between = np.mean(np.sum((centers-centers.mean(axis=0))**2, axis=1))
        within = np.mean([np.mean(np.sum((group-center)**2, axis=1))
                          for group, center in zip(groups, centers)])
        score = between/(between+within) if between+within > 0 else 0.
        results.append([x, y, float(score), int(valid.sum())])
    return pd.DataFrame(results, columns=columns).sort_values(
        'Separation score', ascending=False, kind='stable').reset_index(drop=True)


def compute_embedding(study, features, method, settings):
    """Fit an unsupervised 2D embedding on training predictors, never on labels."""
    if len(features) < 2 or len(set(features)) != len(features):
        raise ValueError('Select at least two distinct numeric predictors.')
    if not set(features).issubset(numeric_predictors(study)):
        raise ValueError('Select numeric predictors only; target and group columns are excluded.')
    if method not in ('PCA', 't-SNE', 'UMAP'):
        raise ValueError('Unknown embedding method.')
    seed = int(settings['seed'])
    limit = int(settings['max_rows'])
    if not 4 <= limit <= 2000:
        raise ValueError('Use between 4 and 2,000 embedding rows.')
    ids = np.asarray(study['train'])
    if len(ids) > limit:
        ids = np.sort(np.random.default_rng(seed).choice(ids, limit, replace=False))
    frame = study['data'].iloc[ids]
    raw = frame[features].replace([np.inf, -np.inf], np.nan)
    usable = [c for c in features if raw[c].nunique() > 1]
    dropped = [c for c in features if c not in usable]
    if len(usable) < 2 or len(frame) < 4:
        raise ValueError('The selected training sample needs at least four rows and two nonconstant numeric predictors.')
    matrix = SimpleImputer(strategy='median').fit_transform(raw[usable])
    if settings['standardize']:
        matrix = StandardScaler().fit_transform(matrix)
    params = dict(settings['parameters'])
    if method == 'PCA':
        estimator = PCA(n_components=2, random_state=seed, **params)
    elif method == 't-SNE':
        if not 0 < params['perplexity'] < len(matrix):
            raise ValueError('t-SNE perplexity must be positive and smaller than the number of plotted rows.')
        estimator = TSNE(n_components=2, random_state=seed, n_jobs=1, **params)
    else:
        if not 2 <= params['n_neighbors'] < len(matrix):
            raise ValueError('UMAP neighbors must be at least 2 and smaller than the number of plotted rows.')
        if params['min_dist'] > params['spread']:
            raise ValueError('UMAP minimum distance must not exceed spread.')
        try:
            from umap import UMAP
        except ImportError as error:
            raise ValueError('UMAP requires umap-learn. Install the project requirements and restart the app.') from error
        estimator = UMAP(n_components=2, random_state=seed, n_jobs=1, **params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        coordinates = estimator.fit_transform(matrix)
    if not np.isfinite(coordinates).all():
        raise ValueError('This configuration produced nonfinite coordinates. Try a different metric or sample.')
    points = pd.DataFrame({'Embedding 1': coordinates[:,0], 'Embedding 2': coordinates[:,1],
                           'Target': frame[study['target']].to_numpy(), 'Row ID': ids})
    if study['task'] == 'Classification':
        points['Target'] = points['Target'].astype(str)
    return {'points': points, 'features': usable, 'dropped': dropped,
            'imputed_cells': int(raw[usable].isna().sum().sum()),
            'explained_variance': estimator.explained_variance_ratio_.tolist() if method == 'PCA' else None,
            'warnings': sorted(set(str(w.message) for w in caught))}


def embedding_scatter(study, method, result):
    options = dict(color_discrete_sequence=px.colors.qualitative.Dark24) if study['task']=='Classification' else dict(color_continuous_scale='Viridis')
    labels = {'Target': study['target']}
    if result['explained_variance'] is not None:
        for index, variance in enumerate(result['explained_variance'], 1):
            labels[f'Embedding {index}'] = f'PC {index} ({variance:.1%} variance)'
    figure = px.scatter(result['points'], x='Embedding 1', y='Embedding 2', color='Target',
                        hover_data=['Row ID'], labels=labels, title=f'{method} · training sample',
                        opacity=.75, **options)
    figure.update_layout(height=550)
    return figure
