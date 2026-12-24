import hashlib
import io
import json
import time
import warnings
import numpy as np
from ml_lab.feature_steps import filtered_study, lag_keys, lag_requests, parse_dates
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split, GroupShuffleSplit, KFold, StratifiedKFold, GroupKFold, cross_validate, TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from ml_lab.features import FeatureBuilder
from ml_lab.feature_steps import FeatureSteps
from ml_lab.graph import default_graph, validate_graph, GraphTransformer

MODEL_NAMES = ['Baseline', 'Linear / logistic', 'Decision tree', 'Random forest', 'Gradient boosting', 'Nearest neighbors', 'Support vector machine', 'Neural network (MLP)']
MAX_ROWS, MAX_COLUMNS = 10000, 60

def read_table(data, filename):
    if len(data) > 20*1024*1024:
        raise ValueError('Use a file smaller than 20 MB.')
    if filename.lower().endswith('.xlsx'):
        df = pd.read_excel(io.BytesIO(data), nrows=MAX_ROWS+1)
    else:
        df = pd.read_csv(io.BytesIO(data), nrows=MAX_ROWS+1)
    if len(df) > MAX_ROWS or len(df.columns) > MAX_COLUMNS:
        raise ValueError(f'This app supports up to {MAX_ROWS:,} rows and {MAX_COLUMNS} columns.')
    df.columns = [str(c).strip() for c in df.columns]
    if not df.columns.is_unique or any(not c for c in df.columns):
        raise ValueError('Column names must be nonempty and unique after trimming spaces.')
    if df.empty:
        raise ValueError('The file has no data rows.')
    return df

def fingerprint(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df.astype(str), index=True).values.tobytes()
                          +json.dumps(list(df.columns)).encode()).hexdigest()[:16]

def sequential_sort_key(series):
    """Sort CSV date strings chronologically without changing model inputs."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype("string").str.strip()
    present = text.dropna()
    if not present.empty and present.str.contains(r"\d{4}").all():
        dates = parse_dates(text)
        if dates.notna().sum() == len(present):
            return dates
    return text


def sequential_indices(data, target, sort_order):
    """Keep study row IDs stable and order only the partition indices."""
    columns = [item["column"] for item in sort_order]
    ascending = [item["ascending"] for item in sort_order]
    if len(set(columns)) != len(columns) or any(c == target or c not in data for c in columns):
        raise ValueError("Choose distinct sort columns other than the target.")
    if not all(isinstance(direction, bool) for direction in ascending):
        raise ValueError("Choose increasing or decreasing order for each column.")
    return data[columns].sort_values(
        columns, ascending=ascending, key=sequential_sort_key, kind="stable", na_position="last"
    ).index.to_numpy()


def split_study(df, target, task, test_size=.2, val_size=.2, seed=42, group=None, deduplicate=False,
                evaluation='Validation set', split_strategy='Random', folds=5, repeats=1, sort_order=None):
    if evaluation not in ('Validation set','Cross-validation'):raise ValueError('Choose a supported evaluation method.')
    if split_strategy not in ('Random','Sequential'):raise ValueError('Choose random or sequential splitting.')
    if split_strategy=='Sequential' and group:raise ValueError('Sequential splitting cannot also group entities. Choose one split strategy.')
    if evaluation=='Cross-validation':val_size=0.
    if target not in df:
        raise ValueError('Select an existing target.')
    if group == target:
        raise ValueError('The target cannot also be the group identifier.')
    data = df.copy()
    dropped_target = int(data[target].isna().sum())
    data = data.dropna(subset=[target])
    if task == 'Regression':
        numeric = pd.to_numeric(data[target], errors='coerce')
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError('Regression requires a finite numeric target. Clean invalid labels or select classification.')
        data[target] = numeric.astype(float)
    else:
        data[target] = data[target].astype(str)
        counts = data[target].value_counts()
        if not 2 <= len(counts) <= 20:
            raise ValueError('Classification needs between 2 and 20 classes.')
    before = len(data)
    if deduplicate:
        data = data.drop_duplicates()
    duplicates_removed = before-len(data)
    data = data.reset_index(drop=True)
    if len(data) < 40:
        raise ValueError('Use at least 40 labeled rows after removing exact duplicates.')
    if not .05 <= test_size <= .4 or (evaluation=='Validation set' and not .05 <= val_size <= .4) or test_size+val_size > .6:
        raise ValueError('Validation and test must each be 5–40%, with at least 40% left for training.')
    sort_order = list(sort_order or []) if split_strategy == 'Sequential' else []
    idx = sequential_indices(data, target, sort_order) if sort_order else np.arange(len(data))
    if split_strategy=='Sequential':
        n_test=int(np.ceil(len(data)*test_size));n_val=int(np.ceil(len(data)*val_size))
        train=idx[:len(data)-n_test-n_val]
        val=idx[len(data)-n_test-n_val:len(data)-n_test]
        test=idx[len(data)-n_test:]
    elif group:
        if data[group].isna().any():
            raise ValueError('Group identifiers cannot be missing. Choose a complete grouping column.')
        groups = data[group].astype(str)
        if groups.nunique() < 10:
            raise ValueError('Use at least 10 distinct groups for a three-way grouped split.')
        remain, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(idx, groups=groups))
        if evaluation=='Cross-validation':train,val=remain,np.array([],dtype=int)
        else:
            tr, va = next(GroupShuffleSplit(n_splits=1, test_size=val_size/(1-test_size), random_state=seed+1).split(remain, groups=groups.iloc[remain]))
            train, val = remain[tr], remain[va]
    else:
        strat = data[target] if task == 'Classification' else None
        remain, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
        if evaluation=='Cross-validation':train,val=remain,np.array([],dtype=int)
        else:
            strat = data.iloc[remain][target] if task == 'Classification' else None
            train, val = train_test_split(remain, test_size=val_size/(1-test_size), random_state=seed+1, stratify=strat)
    if min([len(train),len(test)]+([len(val)] if evaluation=='Validation set' else [])) < 5:
        raise ValueError('Each partition needs at least 5 rows. Adjust split sizes.')
    if task == 'Classification':
        expected = set(data[target])
        if split_strategy=='Sequential':
            if len(set(data.iloc[train][target]))<2 or not expected.issubset(set(data.iloc[train][target])):
                raise ValueError('Sequential classification needs all classes represented in the training prefix. Choose another dataset or split sizes.')
        elif any(set(data.iloc[ids][target]) != expected for ids in [train,val,test] if len(ids)):
            raise ValueError('Every partition must contain every class. Use more data, fewer classes or another group/seed.')
    return dict(data=data, target=target, task=task, train=train, val=val, test=test, seed=seed, group=group,
                fingerprint=fingerprint(data), dropped_target=dropped_target, duplicates_removed=duplicates_removed,
                evaluation=evaluation,split_strategy=split_strategy,sort_order=sort_order,evaluation_folds=int(folds),evaluation_repeats=1 if group or split_strategy=='Sequential' else int(repeats))

def default_config(study):
    data, target, group = study['data'], study['target'], study['group']
    excluded = {target, group}
    cols = [c for c in data if c not in excluded]
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(data[c])]
    return dict(numeric=numeric, categorical=[c for c in cols if c not in numeric], logs=[], squares=[], interactions=[], ratios=[],
                clip=0.0, imputation='None', scaling='None', indicator=False, categorical_imputation='None',
                encoding='None', convert_types=False, missing_rules=study.get('missing_rules', {}), graph=default_graph(cols))

def validate_config(study, cfg):
    features = cfg['numeric']+cfg['categorical']
    if not features:
        raise ValueError('Select at least one predictor.')
    if len(set(features)) != len(features):
        raise ValueError('A column cannot be both numeric and categorical.')
    group = study.get('group')
    rules = cfg.get('feature_rules', {})
    requests = lag_requests(rules)
    group_match = (rules.get(group, {}).get('input_only') and group not in requests
                   and any(group in lag.get('match', []) for lag in requests.values()))
    if study['target'] in features or (group in features and not group_match):
        raise ValueError('The target and group identifier must not be predictors.')
    if set(features)-set(study['data'].columns):
        raise ValueError('Selected predictors are not in this dataset.')
    if 'feature_rules' in cfg:
        if set(cfg['feature_rules']) != set(features):
            raise ValueError('Each selected feature needs a processing rule.')
        seen = set(study['data'].columns)
        if requests:
            first = next(iter(requests.values()))
            time, match = first['time'], first.get('match', [])
            if time in match or len(set(match)) != len(match) or set(match) - set(features):
                raise ValueError('Choose distinct matching columns separate from the temporal feature.')
        for source, lag in requests.items():
            if lag['time'] != time or lag.get('match', []) != match or source in match:
                raise ValueError('Use the same time and matching columns for all lagged features, separate from their sources.')
            if lag['time'] not in features or lag['time'] == source:
                raise ValueError('Choose a separate predictor as the time column.')
            if lag['name'] in seen:
                raise ValueError(f"Column {lag['name']} already exists. Choose a different lag.")
            seen.add(lag['name'])
        if requests:
            # Check uniqueness across partitions, without looking at held-out outcomes.
            active = filtered_study(study, cfg, ('train', 'val', 'test'))
            ids = np.concatenate([active[p] for p in ('train', 'val', 'test')])
            columns = [time, *match]
            frame = study['data'].iloc[ids][columns]
            numeric = [c for c in columns if c in cfg['numeric']]
            categories = [c for c in columns if c not in numeric]
            clean = FeatureBuilder(numeric, categories, missing_rules=cfg.get('missing_rules'))._base(frame)
            lag_keys(clean, time, match)
        for item in cfg['formulas']:
            name = item['name']
            if not name or name in seen:
                raise ValueError('Give each formula a new, unique feature name.')
            seen.add(name)
        return
    if cfg.get('graph') is not None:
        validate_graph(cfg['graph'])
        columns=cfg['graph'].get('input_columns',[])
        if not columns or len(set(columns))!=len(columns) or set(columns)!=set(features):
            raise ValueError('Graph input columns must match the selected raw predictors.')
        return
    if cfg.get('indicator') and cfg.get('imputation')=='None':
        raise ValueError('Choose numeric imputation to add indicators in Quick settings, or use a Missing indicators graph node.')
    used = list(cfg['logs'])+list(cfg['squares'])+[c for pair in cfg['interactions']+cfg['ratios'] for c in pair]
    if set(used)-set(cfg['numeric']):
        raise ValueError('Engineered features must use selected numeric predictors.')
    generated = list(FeatureBuilder(**{k:cfg[k] for k in ['numeric','categorical','logs','squares','interactions','ratios','clip']}).get_feature_names_out())
    if len(generated) != len(set(generated)):
        raise ValueError('An engineered column conflicts with another column name. Rename the raw column or remove the duplicate feature.')

def make_pipeline(cfg, task, name, params, seed):
    if 'feature_rules' in cfg:
        builder=FeatureSteps(cfg['numeric'],cfg['categorical'],cfg['feature_rules'],cfg['formulas'],cfg.get('missing_rules'))
        prepare='passthrough'
    elif cfg.get('graph') is not None:
        builder=GraphTransformer(cfg['graph'],cfg.get('missing_rules'),seed)
        prepare='passthrough'
    else:
        builder = FeatureBuilder(missing_rules=cfg.get('missing_rules'),convert_types=cfg.get('convert_types',True), **{k:cfg[k] for k in ['numeric','categorical','logs','squares','interactions','ratios','clip']})
        numeric = [c for c in builder.get_feature_names_out() if c not in cfg['categorical']]
        transforms = []
        if numeric:
            steps=[]
            if cfg['imputation']!='None':
                steps.append(('impute',SimpleImputer(strategy=cfg['imputation'],fill_value=0,add_indicator=cfg['indicator'],keep_empty_features=True)))
            elif cfg['indicator']:
                raise ValueError('Select an imputation method to add numeric missingness indicators in Quick settings, or use a Missing indicators graph node.')
            if cfg['scaling']!='None':steps.append(('scale',StandardScaler() if cfg['scaling']=='Standard' else MinMaxScaler()))
            transforms.append(('numeric',Pipeline(steps) if steps else 'passthrough',numeric))
        if cfg['categorical']:
            steps=[]
            if cfg['categorical_imputation']!='None':steps.append(('impute',SimpleImputer(strategy=cfg['categorical_imputation'],fill_value='(missing)',keep_empty_features=True)))
            if cfg.get('encoding','One-hot')=='One-hot':steps.append(('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False,max_categories=25)))
            transforms.append(('categorical',Pipeline(steps) if steps else 'passthrough',cfg['categorical']))
        prepare=ColumnTransformer(transforms,remainder='drop')
    depth = params.get('depth',6) or None
    n = params.get('trees',100)
    leaf = params.get('leaf',3)
    regression = task == 'Regression'
    constructors = {
        'Baseline': lambda: DummyRegressor(strategy='mean') if regression else DummyClassifier(strategy='prior',random_state=seed),
        'Linear / logistic':lambda: Ridge(alpha=params.get('alpha',1.0)) if regression else LogisticRegression(C=1/params.get('alpha',1.0),max_iter=1500,random_state=seed),
        'Decision tree':lambda: (DecisionTreeRegressor if regression else DecisionTreeClassifier)(max_depth=depth,min_samples_leaf=leaf,random_state=seed),
        'Random forest':lambda: (RandomForestRegressor if regression else RandomForestClassifier)(n_estimators=n,max_depth=depth,min_samples_leaf=leaf,random_state=seed,n_jobs=1),
        'Gradient boosting':lambda: (GradientBoostingRegressor if regression else GradientBoostingClassifier)(n_estimators=n,max_depth=min(depth or 3,5),learning_rate=params.get('learning_rate',.1),min_samples_leaf=leaf,random_state=seed),
        'Nearest neighbors':lambda: (KNeighborsRegressor if regression else KNeighborsClassifier)(n_neighbors=params.get('neighbors',5)),
        'Extra trees':lambda: (ExtraTreesRegressor if regression else ExtraTreesClassifier)(n_estimators=100,random_state=seed,n_jobs=1),
        'Support vector machine':lambda: SVR() if regression else SVC(random_state=seed),
        'Neural network (MLP)':lambda: (MLPRegressor if regression else MLPClassifier)(random_state=seed)}
    return Pipeline([('features',builder),('prepare',prepare),('model',constructors[name]())])

def metrics(model, X, y, task):
    pred = model.predict(X)
    if task == 'Regression':
        return {'MAE':float(mean_absolute_error(y,pred)),'RMSE':float(np.sqrt(mean_squared_error(y,pred))), 'R²':float(r2_score(y,pred))}
    result = {'Accuracy':float(accuracy_score(y,pred)), 'Balanced accuracy':float(balanced_accuracy_score(y,pred)),
              'Macro F1':float(f1_score(y,pred,average='macro',zero_division=0))}
    if hasattr(model,'predict_proba'):
        proba = model.predict_proba(X)
        classes = model.classes_
        if set(y).issubset(set(classes)):
            result['Log loss'] = float(log_loss(y,proba,labels=classes))
            if len(classes)==2 and len(set(y))==2:
                result['ROC AUC'] = float(roc_auc_score(np.asarray(y)==classes[1],proba[:,1]))
    elif hasattr(model,'decision_function') and len(model.classes_)==2 and len(set(y))==2 and set(y).issubset(set(model.classes_)):
        result['ROC AUC']=float(roc_auc_score(np.asarray(y)==model.classes_[1],model.decision_function(X)))
    return result

def cv_splits(study, folds, repeats=1):
    train = study['data'].iloc[study['train']]
    target = study['target']
    if study.get('split_strategy')=='Sequential':
        return list(TimeSeriesSplit(n_splits=folds).split(train))
    if study['group']:
        if train[study['group']].nunique() < folds:
            raise ValueError('Training has fewer groups than CV folds. Reduce the fold count.')
        return list(GroupKFold(n_splits=folds).split(train,train[target],train[study['group']]))
    if study['task']=='Classification' and train[target].value_counts().min() < folds:
        raise ValueError('Every training class needs at least one row per fold. Reduce CV folds.')
    result=[]
    for rep in range(repeats):
        cv = (StratifiedKFold if study['task']=='Classification' else KFold)(n_splits=folds,shuffle=True,random_state=study['seed']+rep)
        result.extend(list(cv.split(train,train[target])))
    return result

def train_candidate(study,cfg,name,params,folds=5,repeats=1):
    validate_config(study,cfg)
    study=filtered_study(study,cfg)
    train, val = [study['data'].iloc[study[x]] for x in ['train','val']]
    target, task = study['target'],study['task']
    pipeline = make_pipeline(cfg,task,name,params,study['seed'])
    scoring = 'neg_mean_absolute_error' if task=='Regression' else 'balanced_accuracy'
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        scores=cross_validate(pipeline,train,train[target],cv=cv_splits(study,folds,repeats),scoring=scoring,error_score='raise')['test_score']
        if task=='Regression':scores=-scores
        pipeline.fit(train,train[target])
    return dict(name=name,params=dict(params),config=json.loads(json.dumps(cfg)),pipeline=pipeline,
                train_metrics=metrics(pipeline,train,train[target],task),val_metrics=metrics(pipeline,val,val[target],task),
                cv_scores=scores.tolist(),cv_metric='MAE' if task=='Regression' else 'Balanced accuracy',folds=folds,repeats=1 if study['group'] else repeats,
                seconds=time.perf_counter()-start,warnings=sorted(set(str(w.message) for w in caught)),fingerprint=study['fingerprint'])

def final_fit(study,candidate):
    if study['fingerprint']!=candidate['fingerprint']:
        raise ValueError('This candidate belongs to a different study.')
    study=filtered_study(study,candidate["config"],("train","val","test"))
    dev=study['data'].iloc[np.concatenate([study['train'],study['val']])]
    test=study['data'].iloc[study['test']]
    model=clone(candidate['pipeline']).fit(dev,dev[study['target']])
    baseline=make_pipeline(candidate['config'],study['task'],'Baseline',{},study['seed']).fit(dev,dev[study['target']])
    return dict(pipeline=model,metrics=metrics(model,test,test[study['target']],study['task']),
                baseline_metrics=metrics(baseline,test,test[study['target']],study['task']),
                predictions=model.predict(test),test_ids=study['test'],candidate=candidate,reference=dev.copy())

def score_table(runs):
    rows=[]
    for r in runs:
        row={'Run':r['id'],'Model':r['name'],'Evaluation':r.get('evaluation','Cross-validation'),'Selection mean':np.mean(r['cv_scores']),'Selection SD':np.std(r['cv_scores'],ddof=1) if len(r['cv_scores'])>1 else 0.,'Seconds':r['seconds']}
        row.update({'Train '+k:v for k,v in r['train_metrics'].items()})
        row.update({'Validation '+k:v for k,v in r['val_metrics'].items()})
        rows.append(row)
    return pd.DataFrame(rows)
