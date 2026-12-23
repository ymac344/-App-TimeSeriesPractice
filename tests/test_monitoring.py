import numpy as np
import pandas as pd
from ml_lab.artifacts import profile
from ml_lab.monitoring import distribution_report, performance_comparison


def test_distributions_detect_shape_shift_without_mean_shift():
    reference=pd.DataFrame({'x':np.tile([-2.,-1.,1.,2.],100),'category':['a','b']*200})
    cfg={'numeric':['x'],'categorical':['category']}
    meta={'config':cfg,'reference_profile':profile(reference,cfg)}
    same=distribution_report(meta,reference)
    assert np.allclose(same['Reference proportion'],same['Batch proportion'])
    shifted=pd.DataFrame({'x':[-3.,3.]*200,'category':['new']*400})
    report=distribution_report(meta,shifted)
    numeric=report[report['Feature']=='x']
    assert (numeric['Reference proportion']-numeric['Batch proportion']).abs().sum()/2>0.4
    assert report.loc[report['Bin / category']=='new','Reference proportion'].iloc[0]==0
    assert np.isclose(numeric['Batch proportion'].sum(),1)


def test_task_metrics_directions_and_cv_reference():
    meta={'task':'Regression','training_metrics':{'MAE':1.,'R²':.9,'Accuracy':.99},'validation_metrics':{'MAE':2.},'test_metrics':{'MAE':3.},'evaluation':'Cross-validation','cv_scores':[2.,4.],'cv_metric':'MAE'}
    result=performance_comparison(meta,{'MAE':4.,'R²':.8,'Accuracy':.5})
    assert set(result['Metric'])=={'MAE','R²'}
    assert set(result['Change'])=={'Worse'}
    assert 'Cross-validation mean (candidate)' in set(result['Reference set'])
    meta={'task':'Classification','test_metrics':{'Balanced accuracy':.7,'Log loss':.5,'MAE':1.}}
    result=performance_comparison(meta,{'Balanced accuracy':.8,'Log loss':.4,'MAE':2.})
    assert set(result['Metric'])=={'Balanced accuracy','Log loss'}
    assert set(result['Change'])=={'Better'}
    assert performance_comparison(meta,{}).empty


def test_legacy_numeric_profile_without_bins():
    meta={'config':{'numeric':['x'],'categorical':[]},'reference_profile':{'x':{'kind':'numeric','mean':0.,'std':1.}}}
    assert distribution_report(meta,pd.DataFrame({'x':[1.,2.]})).empty
