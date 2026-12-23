import numpy as np
import pandas as pd
import pytest
from ml_lab.missing import replace_markers, apply_study_markers
from ml_lab.sample import sample_data
from ml_lab.engine import split_study, default_config, train_candidate, final_fit
from ml_lab.artifacts import export_bundle, load_bundle, manifest, drift_report


def test_global_and_column_rules_are_combined_without_mutating_source():
    data=pd.DataFrame({'x':[-999.,1.,2.],'a':[' unknown ','?', 'Unknown'],'b':['unknown','?','ok']})
    result=replace_markers(data,{'all':['unknown'],'columns':{'x':['-999'],'a':['?']}})
    assert result.isna().sum().to_dict()=={'x':1,'a':2,'b':1}
    assert result.loc[2,'a']=='Unknown'
    assert result.loc[1,'b']=='?'
    assert data.loc[0,'x']==-999


def test_target_removal_and_rule_undo_preserve_split_membership():
    data=sample_data(150)
    data.loc[0,'target']=-999
    study=split_study(data,'target','Regression')
    rules={'all':['-999'],'columns':{}}
    clean=apply_study_markers(study,rules)
    assert len(clean['data'])==149
    for part in ['train','val','test']:
        expected=study['data'].iloc[study[part]]
        expected=expected[expected.target!=-999]
        np.testing.assert_array_equal(clean['data'].iloc[clean[part]].feature_1,expected.feature_1)
    restored=apply_study_markers(clean,{})
    pd.testing.assert_frame_equal(restored['data'],study['data'])
    for part in ['train','val','test']:np.testing.assert_array_equal(restored[part],study[part])
    with pytest.raises(ValueError,match='40 labeled'):
        apply_study_markers(study,{'columns':{'target':study['data'].target.astype(str).tolist()}})


def test_rules_survive_model_export_and_monitoring():
    data=sample_data(150)
    data.loc[:10,'feature_1']=-999
    data.loc[:10,'category']='unknown'
    study=apply_study_markers(split_study(data,'target','Regression'),{'all':['unknown'],'columns':{'feature_1':['-999']}})
    cfg=default_config(study)
    cfg.update(graph=None,imputation='median',categorical_imputation='most_frequent',encoding='One-hot',convert_types=True)
    run=train_candidate(study,cfg,'Linear / logistic',{},3)
    final=final_fit(study,run)
    model,meta=load_bundle(export_bundle(final['pipeline'],manifest(study,final)))
    batch=data.head(10).copy()
    expected=batch.copy();expected['feature_1']=np.nan;expected['category']=np.nan
    np.testing.assert_allclose(model.predict(batch),model.predict(expected))
    batch['feature_1']='-999.0'
    np.testing.assert_allclose(model.predict(batch),model.predict(expected))
    report=drift_report(meta,batch).set_index('Feature')
    assert report.loc['feature_1','Batch missing']==1
    assert report.loc['category','Batch missing']==1
