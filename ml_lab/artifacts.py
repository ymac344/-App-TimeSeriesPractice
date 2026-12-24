"""Portable classroom model bundles; never deserialize uploaded pickle/joblib files."""
import io
import json
import platform
import zipfile
from datetime import datetime, timezone
import numpy as np
from ml_lab.feature_steps import prepare_rows, filtered_study
import pandas as pd
import sklearn
import skops
import skops.io as sio
from ml_lab.features import FeatureBuilder
from ml_lab.graph import GraphTransformer

FORMAT_VERSION = 1
# Explicit types emitted by the supported pipelines in the pinned environment.
# Never approve the complete unknown-type list from an uploaded archive.
TRUSTED_CUSTOM_TYPES = {
    'sklearn.neural_network._stochastic_optimizers.AdamOptimizer',
    'ml_lab.feature_steps.FeatureSteps', 'ml_lab.features.FeatureBuilder', 'ml_lab.graph.GraphTransformer', 'numpy.dtype', 'sklearn.tree._tree.Tree',
    # Nearest-neighbor pipelines on small numeric tables use the KD-tree backend.
    'sklearn.neighbors._kd_tree.KDTree', 'sklearn.metrics._dist_metrics.EuclideanDistance64',
    'scipy.interpolate._bsplines.BSpline', 'scipy.interpolate._bsplines._BSpline',
}

def profile(frame, cfg):
    result={}
    clean=FeatureBuilder(numeric=cfg['numeric'],categorical=cfg['categorical'],missing_rules=cfg.get('missing_rules'))._base(frame)
    for col in cfg['numeric']:
        s=clean[col]
        result[col]={'kind':'numeric','missing':float(s.isna().mean()),'mean':float(s.mean()) if s.notna().any() else None,
                     'std':float(s.std()) if s.notna().sum()>1 else 0.,'n':len(s)}
    for col in cfg['categorical']:
        s=clean[col].fillna('(missing)').astype(str)
        result[col]={'kind':'categorical','missing':float(clean[col].isna().mean()),'frequencies':s.value_counts(normalize=True).to_dict(),'n':len(s)}
    for col in cfg['numeric']:
        values=pd.to_numeric(clean[col],errors='coerce').to_numpy(dtype=float)
        values=values[np.isfinite(values)]
        if len(values):
            cuts=np.unique(np.quantile(values,np.arange(1,10)/10)).tolist()
            counts=np.bincount(np.searchsorted(cuts,values,side='right'),minlength=len(cuts)+1)
            result[col].update(bin_cuts=cuts,bin_frequencies=(counts/counts.sum()).tolist())
    return result

def manifest(study,final,*,include_profile=True):
    c=final['candidate'];cfg=c['config']
    study=filtered_study(study,cfg,('train','val','test'))
    return {'format_version':FORMAT_VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
            'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'skops':skops.__version__},
            'task':study['task'],'target':study['target'],'features':cfg['graph']['input_columns'] if cfg.get('graph') is not None else cfg['numeric']+cfg['categorical'],'config':cfg,
            'model':c['name'],'parameters':c['params'],'study_fingerprint':study['fingerprint'],'seed':study['seed'],
            'group_column':study['group'],'training_rows':len(study['train']),'validation_rows':len(study['val']),'test_rows':len(study['test']),
            'fit_partition':'all development rows; final test excluded',
            'evaluation':study.get('evaluation','Validation set'),'split_strategy':study.get('split_strategy','Random'),
            'training_metrics':c['train_metrics'],'validation_metrics':c['val_metrics'],'cv_scores':c['cv_scores'],'cv_metric':c['cv_metric'],
            'test_metrics':final['metrics'],'baseline_test_metrics':final['baseline_metrics'],
            'reference_profile':profile(final['reference'],cfg) if include_profile else {}}

def export_bundle(model, meta):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(meta,indent=2,allow_nan=False))
        z.writestr('pipeline.skops',sio.dumps(model))
    return buf.getvalue()

def load_bundle(data):
    if len(data)>50*1024*1024:
        raise ValueError('Model bundles must be smaller than 50 MB.')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sorted(z.namelist())!=['manifest.json','pipeline.skops']:
            raise ValueError('Expected an ML Lab bundle containing manifest.json and pipeline.skops only.')
        if sum(x.file_size for x in z.infolist())>150*1024*1024:
            raise ValueError('Expanded model bundle exceeds the classroom size limit.')
        meta=json.loads(z.read('manifest.json'))
        if meta.get('format_version')!=FORMAT_VERSION:
            raise ValueError('Unsupported model bundle format.')
        if meta.get('versions',{}).get('sklearn')!=sklearn.__version__:
            raise ValueError('The scikit-learn version differs. Use the saved requirements/version or retrain in this environment.')
        payload=z.read('pipeline.skops')
    model=checked_load_skops(payload)
    if not hasattr(model,'named_steps') or not isinstance(model.named_steps.get('features'),(FeatureBuilder,GraphTransformer)):
        raise ValueError('This is not a supported ML Lab pipeline.')
    builder=model.named_steps['features']
    expected=builder.graph['input_columns'] if isinstance(builder,GraphTransformer) else list(builder.numeric)+list(builder.categorical)
    if meta.get('features')!=expected or meta.get('task') not in ['Regression','Classification']:
        raise ValueError('The manifest does not match the stored pipeline.')
    return model,meta

def checked_load_skops(payload):
    if len(payload)>150*1024*1024:raise ValueError('Stored object exceeds the size limit.')
    # Skops itself is a zip. Bound the nested archive before deserialization.
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if sum(x.file_size for x in z.infolist())>150*1024*1024:
            raise ValueError('Expanded pipeline exceeds the classroom size limit.')
    unknown=set(sio.get_untrusted_types(data=payload))
    if unknown-TRUSTED_CUSTOM_TYPES:
        raise ValueError('This bundle contains unsupported custom code types: '+', '.join(sorted(unknown-TRUSTED_CUSTOM_TYPES)))
    return sio.loads(payload,trusted=list(unknown))

def predict_batch(model,meta,frame):
    missing=set(meta['features'])-set(frame)
    if missing:raise ValueError('Missing required columns: '+', '.join(sorted(missing)))
    history = getattr(model.named_steps["features"], "fitted_", None)
    raw = frame
    frame, _ = prepare_rows(raw[meta['features']].reset_index(drop=True), meta.get("config", {}), history, batch=True)
    out = raw.iloc[frame.index].copy()
    if out.empty:
        return out.assign(prediction=pd.Series(dtype=float))
    out['prediction']=model.predict(frame)
    if hasattr(model,'predict_proba'):
        prob=model.predict_proba(frame)
        for i,c in enumerate(model.classes_):out['probability__'+str(c)]=prob[:,i]
    return out

def drift_report(meta,frame):
    clean=FeatureBuilder(numeric=meta['config']['numeric'],categorical=meta['config']['categorical'],missing_rules=meta['config'].get('missing_rules'))._base(frame)
    rows=[]
    for c,base in meta['reference_profile'].items():
        missing=float(clean[c].isna().mean()); shift=None; unseen=None
        if base['kind']=='numeric':
            mean=clean[c].mean()
            if base['mean'] is not None and pd.notna(mean):
                std=base['std'] or 0
                # Constant features use an absolute difference, explicitly labeled below.
                shift=abs(float(mean)-base['mean'])/std if std>1e-12 else abs(float(mean)-base['mean'])
            measure='Mean shift / reference SD' if (base['std'] or 0)>1e-12 else 'Absolute mean shift (constant reference)'
            flag=shift is not None and shift > (.5 if (base['std'] or 0)>1e-12 else 1e-9)
        else:
            freq=clean[c].fillna('(missing)').astype(str).value_counts(normalize=True).to_dict()
            ref=base['frequencies'];keys=set(freq)|set(ref)
            shift=sum(abs(freq.get(k,0)-ref.get(k,0)) for k in keys)/2
            unseen=sum(v for k,v in freq.items() if k not in ref)
            measure='Total variation in category proportions';flag=shift>.2
        rows.append({'Feature':c,'Reference missing':base['missing'],'Batch missing':missing,'Missing increase':missing-base['missing'],
                     'Shift measure':measure,'Shift':shift,'New category fraction':unseen,'Review':bool(flag or missing-base['missing']>.1)})
    return pd.DataFrame(rows)
