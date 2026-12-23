import copy

import numpy as np
import pandas as pd

from ml_lab.eda import numeric_predictors, pair_scatter, rank_class_pairs
from ml_lab.engine import split_study


def test_pair_ranking_and_plot_use_training_only():
    rng = np.random.default_rng(42)
    label = np.repeat([0, 1], 100)
    data = pd.DataFrame({'signal_a': label*10+rng.normal(0,.1,200),
                         'signal_b': label*8+rng.normal(0,.1,200),
                         'noise': rng.normal(size=200), 'constant': 1,
                         'target': label})
    study = split_study(data, 'target', 'Classification')
    ranking = rank_class_pairs(study)
    assert set(ranking.iloc[0][['X','Y']]) == {'signal_a','signal_b'}
    assert not {'target','constant'} & set(ranking.X.tolist()+ranking.Y.tolist())
    altered = copy.deepcopy(study)
    heldout = np.concatenate([study['val'],study['test']])
    altered['data'].loc[heldout,'signal_a'] = 1e12
    altered['data'].loc[heldout,'target'] = 'unseen'
    pd.testing.assert_frame_equal(ranking,rank_class_pairs(altered))
    fig, omitted = pair_scatter(altered,'signal_a','signal_b')
    assert omitted == 0
    assert {trace.name for trace in fig.data} == {'0','1'}
    assert sum(len(trace.x) for trace in fig.data) == len(study['train'])
    rescaled = copy.deepcopy(study)
    rescaled['data']['signal_a'] *= 1000
    np.testing.assert_allclose(ranking['Separation score'],rank_class_pairs(rescaled)['Separation score'])


def test_missing_constant_and_group_columns():
    data = pd.DataFrame({'x':np.arange(100,dtype=float),'y':np.arange(100,dtype=float),
                         'group_id':np.repeat(np.arange(20),5),'target':np.tile([0,1],50)})
    study = split_study(data,'target','Classification',group='group_id')
    assert numeric_predictors(study) == ['x','y']
    train = study['train']
    study['data'].loc[train[0],'x'] = np.inf
    study['data'].loc[train[1],'y'] = np.nan
    fig, omitted = pair_scatter(study,'x','y')
    assert omitted == 2
    assert sum(len(trace.x) for trace in fig.data) == len(train)-2
    assert rank_class_pairs(study).iloc[0]['Rows used'] == len(train)-2
    study['data']['x'] = 1.
    assert rank_class_pairs(study).empty


def test_regression_uses_continuous_color():
    data = pd.DataFrame({'x':np.arange(100),'y':np.arange(100)**2,'target':np.arange(100)*.5})
    study = split_study(data,'target','Regression')
    fig, omitted = pair_scatter(study,'x','y')
    assert omitted == 0
    assert fig.data[0].marker.coloraxis == 'coloraxis'
    np.testing.assert_array_equal(fig.data[0].marker.color,data.iloc[study['train']].target)


import pytest
from sklearn.datasets import load_iris
from ml_lab.eda import compute_embedding, embedding_scatter


@pytest.mark.parametrize('method,params',[
    ('PCA',{'svd_solver':'full','whiten':False}),
    ('t-SNE',{'perplexity':10.,'max_iter':300,'learning_rate':'auto','init':'pca'}),
    ('UMAP',{'n_neighbors':10,'min_dist':.1,'spread':1.,'metric':'euclidean','n_epochs':50,'learning_rate':1.}),
])
def test_embeddings_are_unsupervised_and_training_only(method,params):
    study=split_study(load_iris(as_frame=True).frame,'target','Classification')
    settings={'seed':42,'standardize':True,'max_rows':50,'parameters':params}
    features=numeric_predictors(study)
    result=compute_embedding(study,features,method,settings)
    assert result['points'].shape==(50,4)
    assert set(result['points']['Row ID']).issubset(set(study['train']))
    assert np.isfinite(result['points'][['Embedding 1','Embedding 2']]).all().all()
    changed=copy.deepcopy(study)
    changed['data'].loc[np.concatenate([study['val'],study['test']]),features]=1e8
    changed['data']['target']='replacement label'
    other=compute_embedding(changed,features,method,settings)
    np.testing.assert_allclose(result['points'][['Embedding 1','Embedding 2']],other['points'][['Embedding 1','Embedding 2']])
    fig=embedding_scatter(study,method,result)
    assert sum(len(t.x) for t in fig.data)==50
    if method=='PCA':assert 0<sum(result['explained_variance'])<=1


def test_embedding_preprocessing_and_validation():
    study=split_study(load_iris(as_frame=True).frame,'target','Classification')
    features=numeric_predictors(study)
    study['data'].loc[study['train'][0],features[0]]=np.nan
    study['data']['constant']=1.
    settings={'seed':42,'standardize':True,'max_rows':200,'parameters':{'whiten':True,'svd_solver':'full'}}
    result=compute_embedding(study,features+['constant'],'PCA',settings)
    assert result['dropped']==['constant']
    assert result['imputed_cells']==1
    with pytest.raises(ValueError,match='target and group'):
        compute_embedding(study,features+['target'],'PCA',settings)
    with pytest.raises(ValueError,match='perplexity'):
        compute_embedding(study,features,'t-SNE',{**settings,'parameters':{'perplexity':1000}})
    with pytest.raises(ValueError,match='minimum distance'):
        compute_embedding(study,features,'UMAP',{**settings,'parameters':{'n_neighbors':10,'min_dist':1.,'spread':.1}})
