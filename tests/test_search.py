import copy
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from ml_lab.engine import split_study,default_config,cv_splits,final_fit
from ml_lab.search import train_search


@pytest.mark.parametrize('evaluation',['Validation set','Cross-validation'])
@pytest.mark.parametrize('strategy',['Random','Sequential'])
@pytest.mark.parametrize('search',['Grid search','Randomized search'])
def test_search_respects_evaluation_and_untouched_test(evaluation,strategy,search):
    rng=np.random.default_rng(3)
    x=rng.normal(size=120)
    data=pd.DataFrame({'x':x,'z':rng.normal(size=120),'target':3*x+rng.normal(size=120)})
    study=split_study(data,'target','Regression',evaluation=evaluation,split_strategy=strategy,folds=3)
    if strategy=='Sequential':
        assert max(study['train'])<min(study['test'])
        if len(study['val']):assert max(study['train'])<min(study['val'])<min(study['test'])
    if evaluation=='Cross-validation':
        assert not len(study['val'])
        if strategy=='Sequential':
            for a,b in cv_splits(study,3):
                assert len(a)==64 and len(b)==32
                assert not set(a).intersection(b)
                assert a.max()>b.min()
    cfg=default_config(study)
    run=train_search(study,cfg,'Linear / logistic',{'alpha':[.1,1.,10.]},search,2)
    assert run['search_candidates']==(3 if search=='Grid search' else 2)
    assert len(run['cv_scores'])==(3 if evaluation=='Cross-validation' else 1)
    assert bool(run['val_metrics'])==(evaluation=='Validation set')
    changed=copy.deepcopy(study)
    changed['data'].loc[study['test'],'target']=1e9
    changed['data'].loc[study['test'],'x']=-1e9
    other=train_search(changed,cfg,'Linear / logistic',{'alpha':[.1,1.,10.]},search,2)
    assert run['params']==other['params']
    np.testing.assert_allclose(run['cv_scores'],other['cv_scores'])
    final=final_fit(study,run);assert len(final['predictions'])==len(study['test'])


def test_grouped_cv_and_classification_search():
    frame=load_iris(as_frame=True).frame
    study=split_study(frame,'target','Classification',evaluation='Cross-validation',folds=3)
    run=train_search(study,default_config(study),'Linear / logistic',{'C':[.1,1.]})
    assert run['cv_metric']=='Balanced accuracy' and run['val_metrics']=={}
    frame['group']=np.arange(len(frame))%20
    grouped=split_study(frame,'target','Classification',group='group',evaluation='Cross-validation',folds=3)
    train=grouped['data'].iloc[grouped['train']]
    for a,b in cv_splits(grouped,3):assert not set(train.iloc[a].group)&set(train.iloc[b].group)


def test_numeric_ranges_and_discrete_choices():
    from ml_lab.search import search_space
    space=search_space('Regression','Random forest',{'n_estimators':[3,5],'max_depth':[None,4],'max_features':[.2,.8]},
        {'n_estimators':'Integer range','max_depth':'Values','max_features':'Uniform range'})
    draws=space['n_estimators'].rvs(size=100,random_state=3)
    assert set(draws)=={3,4,5}
    assert space['max_depth']==[None,4]
    assert np.all((space['max_features'].rvs(size=100,random_state=3)>=.2)&(space['max_features'].rvs(size=100,random_state=3)<.8))
    for values,mode in [([4,2],'Integer range'),([2.5,4],'Integer range'),([1,2,3],'Integer range'),([True,4],'Integer range')]:
        with pytest.raises(ValueError):search_space('Regression','Random forest',{'n_estimators':values},{'n_estimators':mode})
    with pytest.raises(ValueError):search_space('Regression','Linear / logistic',{'alpha':[0,1]},{'alpha':'Log-uniform range'})
    assert search_space('Regression','Random forest',{'n_estimators':[4,4]},{'n_estimators':'Integer range'})['n_estimators']==[4]


@pytest.mark.parametrize('task',['Regression','Classification'])
@pytest.mark.parametrize('name',['Extra trees','Support vector machine','Neural network (MLP)'])
def test_added_models_random_ranges_and_portable_results(task,name):
    import json
    from ml_lab.artifacts import manifest,export_bundle,load_bundle
    rng=np.random.default_rng(9);x=rng.normal(size=90)
    frame=pd.DataFrame({'x':x,'z':rng.normal(size=90),'target':(x>0).astype(str) if task=='Classification' else x*3})
    study=split_study(frame,'target',task)
    if name=='Extra trees':grid={'n_estimators':[5,8],'max_depth':[2,4]};sampling={key:'Integer range' for key in grid}
    elif name=='Support vector machine':grid={'C':[.01,2.]};sampling={'C':'Log-uniform range'}
    else:grid={'max_iter':[10,12],'hidden_layer_sizes':[[5],[8]]};sampling={'max_iter':'Integer range','hidden_layer_sizes':'Values'}
    run=train_search(study,default_config(study),name,grid,'Randomized search',2,sampling)
    assert run['search_candidates']==2 and run['tuning_sampling']==sampling
    repeat=train_search(study,default_config(study),name,grid,'Randomized search',2,sampling)
    assert run['params']==repeat['params']
    json.dumps(run['params'],allow_nan=False)
    final=final_fit(study,run)
    restored,_=load_bundle(export_bundle(final['pipeline'],manifest(study,final)))
    np.testing.assert_array_equal(restored.predict(frame),final['pipeline'].predict(frame))


@pytest.mark.parametrize('evaluation', ['Validation set','Cross-validation'])
def test_sequential_mixed_sort_with_dates_ties_and_missing(evaluation):
    frame = pd.DataFrame({'day':['12/31/2024','01/02/2025',None,'02/03/2024']*20,
                          'sku':np.arange(80)%3,'target':np.arange(80)})
    order=[{'column':'day','ascending':True},{'column':'sku','ascending':False}]
    study=split_study(frame,'target','Regression',split_strategy='Sequential',evaluation=evaluation,sort_order=order)
    expected=frame.assign(day=pd.to_datetime(frame.day)).sort_values(['day','sku'],ascending=[True,False]).index
    np.testing.assert_array_equal(np.concatenate([study[k] for k in ('train','val','test')]),expected)
    assert study['data']['day'].equals(frame.day)
    assert study['sort_order']==order
    if evaluation=='Cross-validation':
        for fit,score in cv_splits(study,3):
            np.testing.assert_array_equal(study['train'][fit],expected[fit])
            np.testing.assert_array_equal(study['train'][score],expected[score])
            assert fit.max()>score.min()


def test_sequential_classification_shuffles_only_development_rows():
    frame = pd.DataFrame({"period": np.arange(120)[::-1], "target": ["a", "b"] * 60})
    study = split_study(frame, "target", "Classification", evaluation="Cross-validation",
                        split_strategy="Sequential", folds=3, repeats=2,
                        sort_order=[{"column": "period", "ascending": True}])
    assert study["evaluation_repeats"] == 2
    assert list(frame.iloc[study["test"]].period) == list(range(96, 120))
    splits = cv_splits(study, 3, 2)
    assert len(splits) == 6
    for start in (0, 3):
        scored = []
        for fit, score in splits[start:start + 3]:
            ids = study["train"][score]
            assert not np.intersect1d(ids, study["test"]).size
            assert frame.iloc[ids].target.value_counts().tolist() == [16, 16]
            assert len(fit) == 64
            scored.extend(ids)
        assert sorted(scored) == sorted(study["train"])
    assert not np.array_equal(splits[0][1], splits[3][1])
