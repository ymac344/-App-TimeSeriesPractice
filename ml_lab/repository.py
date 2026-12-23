"""Versioned Analytics Lab projects: JSON, Parquet datasets, and checked skops objects."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import io
import json
import os
import re
import shutil
import uuid
import tempfile
import streamlit as st
import numpy as np
import pandas as pd
import sklearn
import skops.io as sio
from sklearn.base import BaseEstimator

PROJECT_FORMAT=1
IDENTIFIER=re.compile(r'^[a-f0-9]{32}$')
SNAPSHOT=re.compile(r'^\d{8}T\d{12}Z_[a-f0-9]{8}$')


SESSION_DIRECTORY = "_session_projects"


def repository_root():
    configured = os.environ.get("ML_LAB_PROJECTS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    if SESSION_DIRECTORY not in st.session_state:
        st.session_state[SESSION_DIRECTORY] = tempfile.TemporaryDirectory(prefix="modelpractice-")
    return Path(st.session_state[SESSION_DIRECTORY].name)


def _project(project_id):
    if not IDENTIFIER.fullmatch(project_id):raise ValueError('Invalid project identifier.')
    root=repository_root()
    path=root/project_id
    if path.is_symlink():raise ValueError('Project symlinks are not supported.')
    return path


def _json_write(path,value):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


def create_project(name,description='',prior_activity=None):
    name=name.strip()
    if not name or len(name)>120:raise ValueError('Enter a project name of 1–120 characters.')
    identifier=uuid.uuid4().hex;path=_project(identifier);path.mkdir(parents=True)
    now=datetime.now(timezone.utc).isoformat()
    meta={'id':identifier,'name':name,'description':description.strip(),'created_utc':now,'updated_utc':now,'format_version':PROJECT_FORMAT,'latest_snapshot':None}
    if prior_activity:meta['prior_activity']=prior_activity
    _json_write(path/'project.json',meta)
    write_activity_log(identifier)
    return meta


def update_details(project_id,name,description):
    if not 1<=len(name.strip())<=120:
        raise ValueError('Enter a project name of 1–120 characters.')
    path=_project(project_id)/'project.json'
    meta=json.loads(path.read_text())
    meta.update(name=name.strip(),description=description.strip())
    _json_write(path,meta)
    return meta


def list_projects():
    root=repository_root()
    if not root.exists():return []
    result=[]
    for path in root.iterdir():
        if not IDENTIFIER.fullmatch(path.name) or path.is_symlink():continue
        try:
            meta=json.loads((path/'project.json').read_text())
            if meta['id']==path.name:result.append(meta)
        except (OSError,ValueError,KeyError):continue
    return sorted(result,key=lambda item:item['updated_utc'],reverse=True)


def list_snapshots(project_id):
    root=_project(project_id)/'workflows'
    if not root.exists():return []
    result=[]
    for path in root.iterdir():
        if not SNAPSHOT.fullmatch(path.name) or path.is_symlink():continue
        try:result.append(json.loads((path/'snapshot.json').read_text()))
        except (OSError,ValueError):continue
    return sorted(result,key=lambda item:item['id'],reverse=True)


def save_snapshot(project_id,state,reason='Saved manually'):
    project=_project(project_id)
    meta=json.loads((project/'project.json').read_text())
    identifier=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]
    workflows=project/'workflows';workflows.mkdir(exist_ok=True)
    temporary=workflows/('.pending_'+identifier);temporary.mkdir()
    (temporary/'objects').mkdir()
    datasets=project/'datasets';datasets.mkdir(exist_ok=True)
    cache={};inventory=[]
    def encode(value,label='state'):
        if value is None or isinstance(value,(str,bool,int)):return value
        if isinstance(value,(float,np.floating)):
            return float(value) if np.isfinite(value) else {'type':'special_float','value':str(float(value))}
        if isinstance(value,np.integer):return int(value)
        if isinstance(value,np.bool_):return bool(value)
        if isinstance(value,pd.DataFrame):
            data=value.to_parquet(index=True)
            filename=hashlib.sha256(data).hexdigest()+'.parquet'
            target=datasets/filename
            if not target.exists():
                tmp=datasets/(filename+'.'+uuid.uuid4().hex+'.tmp');tmp.write_bytes(data);os.replace(tmp,target)
            inventory.append({'name':label,'kind':'dataset','path':'datasets/'+filename,'rows':len(value),'columns':len(value.columns)})
            return {'type':'dataframe','file':filename}
        if isinstance(value,np.ndarray):return {'type':'array','dtype':str(value.dtype),'values':encode(value.tolist(),label)}
        if isinstance(value,BaseEstimator):
            if id(value) not in cache:
                filename=f'object_{len(cache):04d}.skops';cache[id(value)]=filename
                (temporary/'objects'/filename).write_bytes(sio.dumps(value))
                inventory.append({'name':label,'kind':type(value).__name__,'path':'objects/'+filename})
            return {'type':'estimator','file':cache[id(value)]}
        if isinstance(value,dict):return {'type':'dict','items':{str(k):encode(v,label+'.'+str(k)) for k,v in value.items()}}
        if isinstance(value,(list,tuple)):return {'type':'tuple' if isinstance(value,tuple) else 'list','items':[encode(v,label+f'[{i}]') for i,v in enumerate(value)]}
        raise TypeError(f'Cannot store {label}: {type(value).__name__}')
    try:
        _json_write(temporary/'state.json',encode(state))
        snapshot={'id':identifier,'reason':reason,'created_utc':datetime.now(timezone.utc).isoformat(),
                  'format_version':PROJECT_FORMAT,'sklearn_version':sklearn.__version__,'inventory':inventory}
        from ml_lab.activity import describe_change
        snapshot['activity']=describe_change(reason,state)
        _json_write(temporary/'snapshot.json',snapshot)
        os.replace(temporary,workflows/identifier)
        meta.update(latest_snapshot=identifier,updated_utc=snapshot['created_utc'])
        if state.get('final') and state.get('study'):
            study_key=state['study'].get('study_id',state['study']['fingerprint'])
            meta.setdefault('sealed_studies',{}).setdefault(study_key,identifier)
        _json_write(project/'project.json',meta)
        write_activity_log(project_id)
        return snapshot
    except Exception:
        shutil.rmtree(temporary,ignore_errors=True)
        raise


def load_snapshot(project_id,snapshot_id=None):
    from ml_lab.artifacts import checked_load_skops
    project=_project(project_id)
    meta=json.loads((project/'project.json').read_text())
    snapshot_id=snapshot_id or meta['latest_snapshot']
    if not snapshot_id:return meta,{}
    if not SNAPSHOT.fullmatch(snapshot_id):raise ValueError('Invalid workflow snapshot identifier.')
    directory=project/'workflows'/snapshot_id
    if directory.is_symlink():raise ValueError('Snapshot symlinks are not supported.')
    info=json.loads((directory/'snapshot.json').read_text())
    if info['format_version']!=PROJECT_FORMAT:raise ValueError('Unsupported project format.')
    if info['sklearn_version']!=sklearn.__version__:raise ValueError('This project requires scikit-learn '+info['sklearn_version']+'.')
    cache={}
    def decode(value):
        if not isinstance(value,dict):return value
        kind=value['type']
        if kind=='dict':return {k:decode(v) for k,v in value['items'].items()}
        if kind in ('list','tuple'):
            decoded=[decode(v) for v in value['items']]
            return tuple(decoded) if kind=='tuple' else decoded
        if kind=='array':return np.asarray(decode(value['values']),dtype=value['dtype'])
        if kind=='special_float':return float(value['value'])
        if kind=='dataframe':
            filename=value['file']
            if not re.fullmatch(r'[a-f0-9]{64}\.parquet',filename):raise ValueError('Invalid dataset reference.')
            target=project/'datasets'/filename
            if target.is_symlink():raise ValueError('Dataset symlinks are not supported.')
            data=target.read_bytes()
            if hashlib.sha256(data).hexdigest()+'.parquet'!=filename:raise ValueError('Dataset checksum does not match.')
            return pd.read_parquet(io.BytesIO(data))
        if kind=='estimator':
            filename=value['file']
            if not re.fullmatch(r'object_\d{4}\.skops',filename):raise ValueError('Invalid object reference.')
            target=directory/'objects'/filename
            if target.is_symlink():raise ValueError('Object symlinks are not supported.')
            if filename not in cache:cache[filename]=checked_load_skops(target.read_bytes())
            return cache[filename]
        raise ValueError('Unknown stored object type: '+kind)
    state=decode(json.loads((directory/'state.json').read_text()))
    study=state.get('study')
    if study and not state.get('final'):
        sealed=meta.get('sealed_studies',{}).get(study.get('study_id',study['fingerprint']))
        if sealed and sealed!=snapshot_id:
            meta,state=load_snapshot(project_id,sealed)
            state['_restored_seal']=True
    return meta,state


def delete_project(project_id):
    """Permanently delete only the validated selected project directory."""
    path=_project(project_id)
    if not path.is_dir():raise ValueError('Project no longer exists in the repository.')
    shutil.rmtree(path)


def activity_entries(project_id):
    """Project-wide history survives opening old snapshots; no model deserialization."""
    meta=json.loads((_project(project_id)/'project.json').read_text())
    entries=meta.get('prior_activity') or [{'time':meta['created_utc'],'message':'Created project '+meta['name']+'.'}]
    for snapshot in reversed(list_snapshots(project_id)):
        entries.append({'time':snapshot['created_utc'],'message':snapshot.get('activity',snapshot['reason'].rstrip('.')+'.')})
    return entries


def activity_text(project_id):
    def single_line(value):return ' '.join(str(value).split())
    return '\n'.join(f"[{entry['time']}] {single_line(entry['message'])}" for entry in activity_entries(project_id))+'\n'


def write_activity_log(project_id):
    path=_project(project_id)/'activity.log'
    temporary=path.with_name('activity.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(activity_text(project_id),encoding='utf-8')
    os.replace(temporary,path)
