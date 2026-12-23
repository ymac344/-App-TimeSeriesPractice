import copy
import io
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from ml_lab.demo import shipment_data
from ml_lab.engine import split_study, default_config, train_candidate, final_fit, cv_splits, make_pipeline, read_table, MODEL_NAMES
from ml_lab.artifacts import manifest,export_bundle,load_bundle,predict_batch,drift_report

@pytest.fixture
def study():
    return split_study(shipment_data(n=240),'shipping_cost','Regression')

def config(study):
    cfg=default_config(study)
    cfg.update(graph=None,imputation='median',categorical_imputation='most_frequent',scaling='Standard',indicator=True,encoding='One-hot',convert_types=True)
    cfg['numeric']=[c for c in cfg['numeric'] if c!='shipping_cost']
    cfg['categorical']=[c for c in cfg['categorical'] if c!='delivery_status']
    return cfg

def test_partitions_and_group_cv():
    s=split_study(shipment_data(n=600),'shipping_cost','Regression',group='supplier_id')
    sets=[set(s['data'].iloc[s[p]].supplier_id) for p in ['train','val','test']]
    assert all(not sets[a]&sets[b] for a,b in [(0,1),(0,2),(1,2)])
    tr=s['data'].iloc[s['train']]
    for a,b in cv_splits(s,3):assert not set(tr.iloc[a].supplier_id)&set(tr.iloc[b].supplier_id)
    assert set(np.concatenate([s[p] for p in ['train','val','test']]))==set(range(600))

def test_holdout_values_cannot_change_fitted_candidate(study):
    cfg=config(study)
    a=train_candidate(study,cfg,'Linear / logistic',{},folds=3)
    altered=copy.deepcopy(study)
    altered['data'].loc[altered['test'],'shipping_cost']=1e9
    altered['data'].loc[altered['test'],'weight_kg']=1e9
    b=train_candidate(altered,cfg,'Linear / logistic',{},folds=3)
    np.testing.assert_allclose(a['cv_scores'],b['cv_scores'])
    np.testing.assert_allclose(a['pipeline'].predict(study['data']),b['pipeline'].predict(study['data']))
    np.testing.assert_allclose(a['pipeline'].named_steps['prepare'].named_transformers_['numeric'].named_steps['impute'].statistics_,
                               study['data'].iloc[study['train']][cfg['numeric']].median().values)

def test_cv_preprocessing_is_fold_local(study):
    cfg=config(study);cfg['clip']=.05
    tr=study['data'].iloc[study['train']]
    for a,b in cv_splits(study,3):
        m=make_pipeline(cfg,'Regression','Linear / logistic',{},42).fit(tr.iloc[a],tr.iloc[a].shipping_cost)
        fb=m.named_steps['features']
        expected=fb.transform(tr.iloc[a])[cfg['numeric']].median().values
        np.testing.assert_allclose(m.named_steps['prepare'].named_transformers_['numeric'].named_steps['impute'].statistics_,expected)
        assert len(a)+len(b)==len(tr)

@pytest.mark.parametrize('task,target',[('Regression','shipping_cost'),('Classification','delivery_status')])
@pytest.mark.parametrize('name',MODEL_NAMES)
def test_families_and_bundle_roundtrip(task,target,name):
    s=split_study(shipment_data(n=180),target,task);cfg=config(s)
    cfg['interactions']=[('distance_km','weight_kg')];cfg['ratios']=[('weight_kg','pallets')]
    r=train_candidate(s,cfg,name,{'trees':10},folds=3);r['id']='R01'
    f=final_fit(s,r);meta=manifest(s,f)
    loaded,metadata=load_bundle(export_bundle(f['pipeline'],meta))
    batch=shipment_data(n=25,seed=5,shift=True)
    expected=f['pipeline'].predict(batch)
    np.testing.assert_array_equal(expected,loaded.predict(batch))
    assert len(predict_batch(loaded,metadata,batch))==25
    assert len(drift_report(metadata,batch))==len(meta['features'])
    with pytest.raises(ValueError,match='Missing required'):predict_batch(loaded,metadata,batch.drop(columns=meta['features'][0]))

def test_missing_and_unknown_inputs(study):
    for numeric,categorical in [(['weight_kg'],[]),([],['carrier'])]:
        cfg=config(study);cfg.update(numeric=numeric,categorical=categorical)
        data=study['data'].copy()
        if numeric:data['weight_kg']=np.nan
        model=make_pipeline(cfg,'Regression','Linear / logistic',{},42).fit(data,data.shipping_cost)
        batch=data.head(3).copy();batch['carrier']='Never seen'
        assert np.isfinite(model.predict(batch)).all()

def test_bundle_mismatch_rejected(study):
    cfg=config(study);r=train_candidate(study,cfg,'Baseline',{},3);f=final_fit(study,r);meta=manifest(study,f)
    meta['versions']['sklearn']='0.0'
    with pytest.raises(ValueError,match='version differs'):load_bundle(export_bundle(f['pipeline'],meta))
    with pytest.raises((ValueError,zipfile.BadZipFile)):load_bundle(b'not a model')

def test_data_validation():
    with pytest.raises(ValueError,match='at least 40'):split_study(shipment_data(n=20),'shipping_cost','Regression')
    df=read_table(b'x,y\n1,2\n3,4\n','x.csv');assert df.shape==(2,2)
    with pytest.raises(ValueError,match='unique'):read_table(b' x,x \n1,2\n','x.csv')


@pytest.mark.parametrize('task',['Regression','Classification'])
@pytest.mark.parametrize('name',MODEL_NAMES)
def test_domain_neutral_models_and_bundle_roundtrip(task,name):
    from ml_lab.sample import sample_data
    data=sample_data(120,task=task).rename(columns={
        'feature_1':'observed_measurement','feature_2':'sensor_id','target':'custom_outcome'})
    study=split_study(data,'custom_outcome',task)
    cfg=default_config(study)
    cfg.update(graph=None,imputation='median',categorical_imputation='most_frequent',scaling='Standard',indicator=True,encoding='One-hot',convert_types=True)
    assert set(cfg['numeric'])=={'observed_measurement','sensor_id'}
    candidate=train_candidate(study,cfg,name,{'trees':10},folds=3)
    final=final_fit(study,candidate)
    model,meta=load_bundle(export_bundle(final['pipeline'],manifest(study,final)))
    inputs=data.drop(columns='custom_outcome')
    np.testing.assert_array_equal(final['pipeline'].predict(inputs),model.predict(inputs))
    assert len(predict_batch(model,meta,inputs))==len(inputs)
