import ast
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ml_lab.engine import split_study,default_config,final_fit
from ml_lab.search import train_search
from ml_lab.notebook_export import build_notebook


def example_state(graph=False,finalized=True):
    rng=np.random.default_rng(4)
    x=rng.normal(size=80)
    data=pd.DataFrame({'x':x,'z':rng.normal(size=80),'target':(x>0).astype(str) if graph else x*2})
    if graph == 'features':
        data['date'] = pd.date_range('2024-01-01', periods=len(data)).astype(str)
        data.loc[::8, 'date'] = None
    study=split_study(data,'target','Classification' if graph else 'Regression',evaluation='Cross-validation' if graph else 'Validation set',folds=3)
    cfg=default_config(study)
    if graph:
        cfg['graph']['nodes']=[{'id':'scale','label':'Scaled','operation':'Standard scaling','parents':['input'],'params':{'with_mean':True,'with_std':True}}]
        cfg['graph']['output']='scale'
    else:cfg.update(graph=None,scaling='Standard')
    if graph == 'features':
        cfg.update(graph=None,feature_rules={c:dict(missing='Median',steps=['Standard']) for c in ['x','z']},
                   formulas=[dict(name='combined',formula=r'\sqrt{x^2+z^2}',missing='Zero',steps=['Robust'])])
        cfg['feature_rules']['x']['lag'] = dict(name='x_lag_1',time='date',periods=1,kind='Numeric',steps=[],missing='Median')
        cfg['feature_rules']['date'] = dict(missing='Exclude row',steps=[],date_parts={'Month':'Binary','Year':'Numerical'})
    run=train_search(study,cfg,'Linear / logistic',{'C':[.5,1.]} if graph else {'alpha':[.1,1.]})
    run.update(id='R01',label='Trial',note='A documented experiment')
    state={'study':study,'config':cfg,'source_data':data,'runs':[run]}
    if finalized:state['final']=final_fit(study,run)
    return state


@pytest.mark.parametrize('graph',[False,True,'features'])
def test_notebook_runs_in_clean_directory_without_project_imports(tmp_path,graph):
    # Install nbformat, nbclient, ipykernel to run notebook validation tests.
    pytest.importorskip('nbclient')
    state=example_state(graph)
    notebook=json.loads(build_notebook(state,{'name':'Notebook test'},'Saved an experiment.'))
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            tree=ast.parse(''.join(cell['source']))
            assert not any(isinstance(node,ast.ImportFrom) and (node.module or '').startswith('ml_lab') for node in ast.walk(tree))
    # Actual Jupyter execution from an empty folder, with a custom kernel pointing
    # at this interpreter and no access through the repository's working directory.
    kernels=tmp_path/'jupyter'/'kernels'/'export-test';kernels.mkdir(parents=True)
    (kernels/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Export test','language':'python'}))
    notebook['metadata']['kernelspec']['name']='export-test'
    # The public batch API applies the saved row mask before calling the sklearn estimator.
    from ml_lab.artifacts import manifest, predict_batch
    meta = manifest(state['study'], state['final'])
    expected = predict_batch(state['final']['pipeline'], meta, state['study']['data'])
    verify = f"""assert final_model is not None
cfg = work['final']['candidate']['config']
batch = predict_batch(final_model, dict(config=cfg, features={meta['features']!r}), study['data'])
assert batch.index.tolist() == {expected.index.tolist()!r}
assert batch.prediction.tolist() == {expected.prediction.tolist()!r}
import sys
assert not any(name == 'ml_lab' or name.startswith('ml_lab.') for name in sys.modules)
"""
    notebook['cells'].append({'cell_type':'code','id':'verification','metadata':{},'execution_count':None,'outputs':[],
        'source':verify})
    path=tmp_path/'workflow.ipynb';path.write_text(json.dumps(notebook))
    script="import nbformat; from nbclient import NotebookClient; n=nbformat.read('workflow.ipynb',as_version=4); nbformat.validate(n); NotebookClient(n,timeout=120,kernel_name='export-test').execute()"
    env={**os.environ,'JUPYTER_PATH':str(tmp_path/'jupyter')};env.pop('PYTHONPATH',None)
    result=subprocess.run([sys.executable,'-c',script],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr


def test_notebook_preserves_unrevealed_test_and_partial_project():
    state=example_state(finalized=False)
    notebook=json.loads(build_notebook(state,{'name':'Unfinished'}))
    assert 'final' not in state
    final_cell=next(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code' and 'final_model=None' in ''.join(cell['source']))
    assert "work.get('final')" in final_cell
    partial=json.loads(build_notebook({'selected_data':pd.DataFrame({'x':[1,2]})},{'name':'Only data'}))
    assert partial['nbformat']==4
