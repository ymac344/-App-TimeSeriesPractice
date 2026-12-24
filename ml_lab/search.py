"""Per-model searches that obey the project's fixed evaluation protocol."""
import copy
import json
import time
import warnings
import numpy as np
from ml_lab.feature_steps import filtered_study, remember_history
import pandas as pd
from sklearn.base import clone
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, ParameterGrid
from ml_lab.engine import make_pipeline, validate_config, cv_splits, metrics


def parameter_specs(task,name):
    """Each parameter has an explicit random sampling mode and suggested values."""
    regression=task=='Regression'
    specs={
        'Baseline':{'strategy':('Values',['mean','median'] if regression else ['prior','most_frequent','stratified'])},
        'Linear / logistic':{
            'alpha':('Log-uniform range',[.0001,100.]),'fit_intercept':('Values',[True,False]),
            'solver':('Values',['auto','lsqr','sag']),'tol':('Log-uniform range',[1e-6,.01])} if regression else {
            'C':('Log-uniform range',[.001,100.]),'class_weight':('Values',[None,'balanced']),
            'fit_intercept':('Values',[True,False]),'max_iter':('Integer range',[500,2000]),'tol':('Log-uniform range',[1e-6,.01])},
        'Decision tree':{'max_depth':('Integer range',[2,20]),'min_samples_split':('Integer range',[2,20]),
            'min_samples_leaf':('Integer range',[1,10]),'criterion':('Values',['squared_error','friedman_mse'] if regression else ['gini','entropy','log_loss'])},
        'Random forest':{'n_estimators':('Integer range',[50,200]),'max_depth':('Integer range',[3,20]),
            'min_samples_split':('Integer range',[2,20]),'min_samples_leaf':('Integer range',[1,10]),'max_features':('Uniform range',[.3,1.])},
        'Extra trees':{'n_estimators':('Integer range',[50,200]),'max_depth':('Integer range',[3,20]),
            'min_samples_split':('Integer range',[2,20]),'min_samples_leaf':('Integer range',[1,10]),'max_features':('Uniform range',[.3,1.])},
        'Gradient boosting':{'n_estimators':('Integer range',[50,200]),'learning_rate':('Log-uniform range',[.01,.3]),
            'max_depth':('Integer range',[2,5]),'min_samples_leaf':('Integer range',[1,10]),'subsample':('Uniform range',[.5,1.])},
        'Nearest neighbors':{'n_neighbors':('Integer range',[1,21]),'weights':('Values',['uniform','distance']),
            'p':('Values',[1,2]),'leaf_size':('Integer range',[10,60])},
        'Support vector machine':{'C':('Log-uniform range',[.01,100.]),'kernel':('Values',['rbf','linear','poly']),
            'gamma':('Values',['scale','auto']),'degree':('Integer range',[2,4]),
            **({'epsilon':('Log-uniform range',[.001,1.])} if regression else {'class_weight':('Values',[None,'balanced'])})},
        'Neural network (MLP)':{'hidden_layer_sizes':('Values',[[50],[100],[50,25]]),
            'alpha':('Log-uniform range',[1e-6,.1]),'learning_rate_init':('Log-uniform range',[.0001,.01]),
            'activation':('Values',['relu','tanh','logistic','identity']),'max_iter':('Integer range',[200,600])},
    }
    if name not in specs:raise ValueError('Unknown model family.')
    return specs[name]


def parameter_options(task,name):
    return {key:values for key,(_,values) in parameter_specs(task,name).items()}


def search_space(task,name,values,sampling=None):
    """Convert serializable bracket inputs to distributions only at fit time."""
    specs=parameter_specs(task,name);sampling=sampling or {};result={}
    if set(values)-set(specs) or set(sampling)-set(values):raise ValueError('Unknown tuning parameter for this model.')
    for key,items in values.items():
        if not isinstance(items,list) or not items:raise ValueError(key+': enter a nonempty list in square brackets.')
        mode=sampling.get(key,'Values')
        if mode=='Values':
            result[key]=[tuple(item) if key=='hidden_layer_sizes' and isinstance(item,list) else item for item in items]
            continue
        if mode not in ('Integer range','Uniform range','Log-uniform range'):raise ValueError('Unknown sampling mode.')
        if specs[key][0]=='Values' and key!='gamma':raise ValueError(key+': use a list of choices, not a numeric range.')
        if len(items)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) for x in items):
            raise ValueError(key+': a range requires two finite numbers [minimum, maximum].')
        lo,hi=items
        if lo>hi:raise ValueError(key+': minimum must not exceed maximum.')
        integer=specs[key][0]=='Integer range'
        if integer and mode!='Integer range':raise ValueError(key+': use integer sampling for this parameter.')
        if mode=='Integer range' and (int(lo)!=lo or int(hi)!=hi):raise ValueError(key+': integer bounds are required.')
        if mode=='Log-uniform range' and lo<=0:raise ValueError(key+': logarithmic bounds must be positive.')
        if lo==hi:result[key]=[int(lo) if mode=='Integer range' else lo]
        elif mode=='Integer range':result[key]=randint(int(lo),int(hi)+1)
        elif mode=='Uniform range':result[key]=uniform(lo,hi-lo)
        else:result[key]=loguniform(lo,hi)
    return result


def plain_values(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:plain_values(v) for key,v in value.items()}
    if isinstance(value,tuple):return tuple(plain_values(v) for v in value)
    if isinstance(value,list):return [plain_values(v) for v in value]
    return value


def train_search(study,cfg,name,grid,method='Grid search',n_iter=10,sampling=None,fixed_params=None):
    validate_config(study,cfg)
    study=filtered_study(study,cfg)
    if method not in ('Grid search','Randomized search'):raise ValueError('Choose grid or randomized search.')
    if not 1<=int(n_iter)<=200:raise ValueError('Randomized search iterations must be 1–200.')
    if method=='Grid search' and sampling and any(mode!='Values' for mode in sampling.values()):raise ValueError('Grid search requires explicit value lists.')
    fixed_params=copy.deepcopy(fixed_params or {})
    if set(fixed_params)-set(parameter_specs(study['task'],name)):raise ValueError('Unknown fixed parameter for this model.')
    space=search_space(study['task'],name,grid,sampling)
    distributions=any(hasattr(value,'rvs') for value in space.values())
    candidates=int(n_iter) if distributions else len(ParameterGrid(space))
    count=candidates if method=='Grid search' else min(candidates,int(n_iter))
    if count>200:raise ValueError('Grid search supports up to 200 combinations per model. Reduce the grid or use randomized search.')
    task=study['task'];target=study['target'];mode=study.get('evaluation','Validation set')
    train=study['data'].iloc[study['train']]
    if mode=='Cross-validation':
        fit_frame=train
        folds=study.get('evaluation_folds',5);repeats=study.get('evaluation_repeats',1)
        splits=cv_splits(study,folds,repeats)
    else:
        val=study['data'].iloc[study['val']]
        if val.empty:raise ValueError('A validation-set study needs validation rows.')
        fit_frame=pd.concat([train,val],axis=0)
        splits=[(np.arange(len(train)),np.arange(len(train),len(fit_frame)))]
        folds=1;repeats=1
    if count*len(splits)>1000:raise ValueError('This search would exceed 1,000 fits. Reduce candidates, folds, or repeats.')
    scoring='neg_mean_absolute_error' if task=='Regression' else 'balanced_accuracy'
    pipeline=make_pipeline(cfg,task,name,{},study['seed'])
    pipeline.set_params(**{'model__'+key:value for key,value in fixed_params.items()})
    prefixed={'model__'+key:values for key,values in space.items()}
    kwargs=dict(estimator=pipeline,scoring=scoring,cv=splits,refit=False,n_jobs=1,error_score=np.nan,return_train_score=False)
    search=GridSearchCV(param_grid=prefixed,**kwargs) if method=='Grid search' else RandomizedSearchCV(param_distributions=prefixed,n_iter=min(count,int(n_iter)),random_state=study['seed'],**kwargs)
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        search.fit(fit_frame,fit_frame[target])
        if not np.isfinite(search.best_score_):raise ValueError('No candidate produced a valid evaluation score. Review parameter values and preprocessing.')
        best_params=plain_values(search.best_params_)
        model=clone(pipeline).set_params(**best_params).fit(train,train[target])
    remember_history(model, study)
    results=search.cv_results_;best=int(search.best_index_);sign=-1 if task=='Regression' else 1
    records=[]
    for i,params in enumerate(results['params']):
        records.append({'Parameters':json.dumps({k.removeprefix('model__'):plain_values(v) for k,v in params.items()}),
                        'Selection score':float(results['mean_test_score'][i]*sign) if np.isfinite(results['mean_test_score'][i]) else None,
                        'Score SD':float(results['std_test_score'][i]) if np.isfinite(results['std_test_score'][i]) else None,'Rank':int(results['rank_test_score'][i])})
    validation=metrics(model,study['data'].iloc[study['val']],study['data'].iloc[study['val']][target],task) if len(study['val']) else {}
    return dict(name=name,params={**fixed_params,**{k.removeprefix('model__'):v for k,v in best_params.items()}},
                model_parameters=model.named_steps['model'].get_params(),config=copy.deepcopy(cfg),pipeline=model,
                train_metrics=metrics(model,train,train[target],task),val_metrics=validation,
                fold_sizes=[(len(a),len(b)) for a,b in splits],
                cv_scores=[float(results[f'split{i}_test_score'][best]*sign) for i in range(len(splits))],
                cv_metric='MAE' if task=='Regression' else 'Balanced accuracy',folds=folds,repeats=repeats,
                evaluation=mode,search_method=method,search_results=records,search_candidates=count,
                fixed_parameters=fixed_params,tuning_grid=copy.deepcopy(grid),tuning_sampling=copy.deepcopy(sampling or {}),seconds=time.perf_counter()-start,
                warnings=sorted(set(str(w.message) for w in caught)),fingerprint=study['fingerprint'])
