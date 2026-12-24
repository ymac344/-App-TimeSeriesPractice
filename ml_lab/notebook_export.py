"""Generate portable notebooks with embedded tables and inline preprocessing code."""
import ast
import base64
import json
import math
from pathlib import Path
from importlib.metadata import version
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def pack(value):
    if isinstance(value,pd.DataFrame):
        return {'__table__':base64.b64encode(value.to_parquet(index=True)).decode('ascii')}
    if isinstance(value,np.ndarray):return {'__array__':pack(value.tolist()),'dtype':str(value.dtype)}
    if isinstance(value,np.generic):return pack(value.item())
    if isinstance(value,float) and not math.isfinite(value):return {'__float__':str(value)}
    if isinstance(value,dict):return {str(k):pack(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [pack(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise TypeError('Unsupported notebook value: '+type(value).__name__)


def inline_source(module,names=None,imports=True):
    tree=ast.parse((ROOT/(module+'.py')).read_text())
    if names is not None:
        tree.body=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names or imports and isinstance(node,(ast.Import,ast.ImportFrom))]
    class StripLocalImports(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            return None if (node.module or '').startswith('ml_lab') else node
        def visit_Import(self,node):
            node.names=[n for n in node.names if not n.name.startswith(('ml_lab','streamlit'))]
            return node if node.names else None
    tree=StripLocalImports().visit(tree)
    return ast.unparse(ast.fix_missing_locations(tree))


def run_record(run):
    return {key:value for key,value in run.items() if key!='pipeline'}


def build_notebook(state,project,activity='',history=None):
    """No estimators are serialized: replay fits models from recorded settings."""
    keys=('study','config','source_data','selected_data','selected_source','graph_draft','graph_preview',
          'eda_embeddings','eda_pair_ranking','batch_result','training_controls','completed_steps')
    work={key:state[key] for key in keys if key in state}
    work['runs']=[run_record(run) for run in state.get('runs',[])]
    final=state.get('final')
    if final:
        work['final']={key:value for key,value in final.items() if key not in ('pipeline','candidate','reference')}
        work['final']['candidate']=run_record(final['candidate'])
    if state.get('loaded'):
        # Legacy imported bundles may not have reproducible training data/settings.
        work['loaded_model_metadata']=state['loaded'][1]
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text,hidden=False):cells.append({'cell_type':'code','metadata':{'jupyter':{'source_hidden':True},'cellView':'form'} if hidden else {},'execution_count':None,'outputs':[],'source':text.strip().splitlines(keepends=True)})
    packages=['numpy','pandas','scipy','scikit-learn','plotly','pyarrow']
    if 'UMAP' in (state.get('eda_embeddings') or {}):packages.append('umap-learn')
    pins=' '.join(f'{package}=={version(package)}' for package in packages)
    md(f"# {project['name']}\n\n## Reproducible machine-learning workflow\n\n{project.get('description','')}\n\nExported {datetime.now(timezone.utc).isoformat()}.\n\nThis notebook includes the current workflow’s datasets, split membership, missing-value rules, pipeline definitions, all recorded experiments, saved EDA results, final evaluation, batch predictions, and complete project activity log. Earlier workflow versions are listed at the end; their separate datasets and models are not duplicated here.\n\nRun cells in order. No project Python files, uploaded files, or model pickle files are required. Supporting Python definitions are embedded in collapsible cells. Models are refitted from their recorded settings; saved scores are kept separately from replayed results.\n\n**The embedded data and activity log travel with this notebook.**")
    md('## 1. Open in Google Colab and prepare the runtime\n\n1. Open [Google Colab](https://colab.research.google.com/). Choose **File → Upload notebook** and upload this `.ipynb`.\n2. Use a Python 3 CPU runtime (Python 3.12 or newer); a GPU is not needed for these scikit-learn models.\n3. Run the setup cell below. It installs the exact package versions used by this export when necessary. If it requests a session restart, use **Runtime → Restart session**, then run the notebook again.\n4. Use **Runtime → Run all**. Training data is already embedded; no Drive mount or project files are needed.\n\nThe same file also runs in ordinary Jupyter. Full hyperparameter searches and embedding recomputation are optional. Package pins prioritize reproducibility; scores may still vary slightly across Python versions and hardware.')
    setup="""# @title Set up the notebook environment
import sys, subprocess, importlib, importlib.metadata
if sys.version_info < (3,12):
    raise RuntimeError('Use a Colab runtime with Python 3.12 or newer.')
try:
    import google.colab
    IN_COLAB=True
except ImportError:
    IN_COLAB=False
REQUIRED = """+repr(pins.split())+"""
missing=[]
for requirement in REQUIRED:
    package,wanted=requirement.split('==')
    try: installed=importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: installed=None
    if installed!=wanted: missing.append(requirement)
if missing:
    already_loaded=any(name in sys.modules for name in ('numpy','pandas','scipy','sklearn','pyarrow','numba','umap','plotly'))
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet',*REQUIRED])
    importlib.invalidate_caches()
    if already_loaded:
        raise RuntimeError('Packages installed. Restart the session/kernel now, then run all cells again to load the new versions.')
print('Environment ready. Colab:',IN_COLAB)
"""
    code(setup)
    code("""# @title Execution settings
import base64, io, json, copy
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
from IPython.display import display, Markdown
if IN_COLAB: pio.renderers.default='colab'
RERUN_SEARCHES = False # @param {type:"boolean"}
RECOMPUTE_EMBEDDINGS = False # @param {type:"boolean"}
""")
    md('## 2. Embedded project data\n\nTables are embedded as base64-encoded Parquet to preserve data types and indices. The original source and the analysis table remain separate. Saved train/validation/test row positions are reused exactly; no new split is drawn.')
    payload=json.dumps(pack(work),ensure_ascii=True,allow_nan=False)
    code('''def unpack(value):
    if isinstance(value,list): return [unpack(item) for item in value]
    if isinstance(value,dict):
        if '__table__' in value: return pd.read_parquet(io.BytesIO(base64.b64decode(value['__table__'])))
        if '__array__' in value: return np.asarray(unpack(value['__array__']),dtype=value['dtype'])
        if '__float__' in value: return float(value['__float__'])
        return {key:unpack(item) for key,item in value.items()}
    return value
work = unpack(json.loads('''+repr(payload)+'''))
study = work.get('study')
if study is not None:
    train = study['data'].iloc[study['train']].copy()
    display(pd.DataFrame([{'Task':study['task'],'Target':study['target'],
        'Evaluation':study.get('evaluation','Validation set'),'Split':study.get('split_strategy','Random'),
        'Training rows':len(study['train']),'Validation rows':len(study['val']),'Test rows':len(study['test'])}]))
    display(train.head())
else:
    print('No split has been created yet. The uploaded data is available in work.')
''',True)
    md('## 3. Standalone preprocessing and evaluation helpers\n\nThese definitions implement the same missing-value handling, feature graph, model families, scoring, and search protocol as the app. They import only external packages, never local project modules. Learned transformations are fitted inside training folds. Expand a cell to inspect or edit its implementation.')
    sources=[('missing',{'normalize_rules','replace_markers'},True),('features',None,True),('feature_steps',None,True),('graph',None,True),
             ('engine',{'make_pipeline','validate_config','metrics','cv_splits','score_table'},True),('search',None,True),('eda',None,True),
             ('artifacts',{'profile','drift_report','predict_batch'},False),('monitoring',{'distribution_report','performance_comparison'},True)]
    for module,names,imports in sources:
        prefix="REGRESSION_METRICS=('MAE','RMSE','R²')\nCLASSIFICATION_METRICS=('Accuracy','Balanced accuracy','Macro F1','Log loss','ROC AUC')\n" if module=='monitoring' else ''
        code('# Supporting definitions: '+module+'\n'+prefix+inline_source(module,names,imports),True)
    md('## 4. Explore training data\n\nSummary statistics, missingness, feature pairs and class averages use only training rows. Saved dimensionality-reduction coordinates are reproduced without rerunning t-SNE or UMAP unless requested.')
    code('''if study is not None:
    display(train.describe(include='all'))
    display(train.isna().sum().rename('Missing cells').to_frame())
    columns=numeric_predictors(study)
    if study['task']=='Classification' and columns:
        display(train.replace([np.inf,-np.inf],np.nan).groupby(study['target'],observed=True)[columns].mean().T.rename_axis('Feature'))
    if len(columns)>=2:
        figure,_=pair_scatter(study,columns[0],columns[1]); figure.show()
    if work.get('eda_pair_ranking') is not None: display(work['eda_pair_ranking'])
    for method,saved in work.get('eda_embeddings',{}).items():
        signature=saved['signature']
        result=compute_embedding(study,signature['features'],method,signature['settings']) if RECOMPUTE_EMBEDDINGS else saved['result']
        embedding_scatter(study,method,result).show()
''')
    md('## 5. Pipeline configuration\n\nThe applied configuration is used for training. The graph draft is included separately because it may contain unapplied edits. Earlier experiments retain their own pipeline definitions.')
    code('''print('Applied configuration:')
display(work.get('config'))
if work.get('graph_draft'):
    print('Graph draft (may differ from applied pipeline):')
    display(work['graph_draft'])
if study is not None and work.get('config'):
    preview_pipeline=make_pipeline(work['config'],study['task'],'Baseline',{},study['seed'])[:-1]
    try:
        selected=filtered_study(study,work['config'],('train',))
        preview_rows=selected['data'].iloc[selected['train']]
        transformed=preview_pipeline.fit_transform(preview_rows,preview_rows[study['target']])
        print('Training preview shape:',transformed.shape)
        display(pd.DataFrame(transformed).head())
    except (ValueError,TypeError) as error:
        print('This pipeline draft needs correction before fitting:',error)
''')
    md('## 6. Experiments and reproducible training\n\nSaved scores are shown first. By default, each recorded winning configuration is fitted again using its original training rows. Set `RERUN_SEARCHES = True` to repeat recorded grid/randomized searches with the same seed and evaluation splits. Saved experiment notes, candidate scores, search bounds, and fixed parameters remain in `work["runs"]`. Numerical results can differ across package versions or hardware.')
    code('''def fit_record(record):
    pipeline=make_pipeline(record['config'],study['task'],record['name'],record.get('params',{}),study['seed'])
    if record.get('model_parameters'):
        pipeline.named_steps['model'].set_params(**record['model_parameters'])
    selected=filtered_study(study,record['config'])
    rows=selected['data'].iloc[selected['train']]
    return remember_history(pipeline.fit(rows,rows[study['target']]),selected)

replayed_models={}
replayed_scores=[]
if study is not None and work['runs']:
    display(score_table(work['runs']))
    for index,record in enumerate(work['runs']):
        identifier=record.get('id',f'R{index+1:02d}')
        if RERUN_SEARCHES and 'tuning_grid' in record:
            replay=train_search(study,record['config'],record['name'],record['tuning_grid'],record['search_method'],
                record['search_candidates'],record.get('tuning_sampling'),record.get('fixed_parameters'))
            fitted=replay['pipeline']
        else: fitted=fit_record(record)
        replayed_models[identifier]=fitted
        selected=filtered_study(study,record['config'])
        training=selected['data'].iloc[selected['train']]
        row={'Experiment':identifier,'Model':record['name'],**{'Training '+key:value for key,value in metrics(fitted,training,training[study['target']],study['task']).items()}}
        if len(study['val']):
            validation=selected['data'].iloc[selected['val']]
            row.update({'Validation '+key:value for key,value in metrics(fitted,validation,validation[study['target']],study['task']).items()})
        replayed_scores.append(row)
    display(pd.DataFrame(replayed_scores))
    display(pd.DataFrame([{'Experiment':r.get('id'),'Label':r.get('label'),'Notes':r.get('note'),'Selected parameters':r.get('params')} for r in work['runs']]))
else: print('No completed model experiments were saved.')
''')
    md('## 7. Final evaluation\n\nThis section replays a final evaluation **only if the test was already revealed in the exported workflow**. The committed model is refitted on development rows, then evaluated on eligible rows in the original test split. If there is no committed model, the test stays untouched. Repeated evaluation must not be used for further model selection.')
    code('''final_model=None
if study is not None and work.get('final'):
    committed=work['final']['candidate']
    final_model=fit_record(committed)
    selected=filtered_study(study,committed['config'],('train','val','test'))
    development=selected['data'].iloc[np.concatenate([selected['train'],selected['val']])]
    remember_history(final_model.fit(development,development[study['target']]),selected,development=True)
    test=selected['data'].iloc[selected['test']]
    display(pd.DataFrame([{'Result':'Saved final test',**work['final']['metrics']},
        {'Result':'Replayed final test',**metrics(final_model,test,test[study['target']],study['task'])}]))
    print('Selection reasoning:',work['final'].get('reasoning',''))
    if study['task']=='Regression':
        diagnostics=pd.DataFrame({'Actual':test[study['target']].to_numpy(),'Predicted':final_model.predict(test)})
        diagnostics['Residual']=diagnostics['Actual']-diagnostics['Predicted']
        px.scatter(diagnostics,x='Actual',y='Predicted',title='Final-test predictions').show()
        px.scatter(diagnostics,x='Predicted',y='Residual',title='Final-test residuals').show()
    else:
        from sklearn.metrics import confusion_matrix
        classes=final_model.classes_
        matrix=confusion_matrix(test[study['target']],final_model.predict(test),labels=classes)
        px.imshow(matrix,x=classes,y=classes,text_auto=True,labels={'x':'Predicted','y':'Actual'},title='Final-test confusion matrix').show()
else: print('No final model was committed; the test has not been evaluated here.')
''')
    md('## 8. Predictions and monitoring\n\nSaved batch predictions, drift summaries, and labeled performance comparisons are included below. To predict on another CSV, set `NEW_CSV` to its path. Use `predict_batch` for new data so row exclusions run before the fitted estimator. Predictions retain the original row index. Predictions use the full fitted preprocessing pipeline. Input drift alone is not evidence of performance degradation; observed target labels are required to measure prediction quality.')
    code('''batch=work.get('batch_result')
if batch:
    for name in ('predictions','drift','distributions','comparison'):
        if batch.get(name) is not None:
            print('Saved batch:',name); display(batch[name])
    print('Saved batch metrics:',batch.get('performance'))
UPLOAD_NEW_CSV = False # @param {type:"boolean"}
NEW_CSV = None  # Outside Colab, set a path such as 'new_rows.csv'.
if UPLOAD_NEW_CSV:
    if not IN_COLAB: raise ValueError('Set NEW_CSV to a local path when running outside Colab.')
    from google.colab import files
    uploaded=files.upload()
    csv_names=[name for name in uploaded if name.lower().endswith('.csv')]
    if len(csv_names)!=1: raise ValueError('Please upload exactly one CSV file.')
    NEW_CSV=csv_names[0]
new_predictions=None
if NEW_CSV is not None:
    if final_model is None: raise ValueError('A finalized model is needed for new predictions.')
    new_rows=pd.read_csv(NEW_CSV)
    cfg=work['final']['candidate']['config']
    metadata={'task':study['task'],'target':study['target'],'config':cfg,
        'features':cfg['graph']['input_columns'] if cfg.get('graph') else cfg['numeric']+cfg['categorical'],
        'reference_profile':profile(development,cfg)}
    new_predictions=predict_batch(final_model,metadata,new_rows)
    display(new_predictions)
    display(drift_report(metadata,new_rows))
    distribution=distribution_report(metadata,new_rows)
    if not distribution.empty:
        for feature,values in distribution.groupby('Feature',sort=False):
            px.bar(values.melt(id_vars=['Feature','Bin / category'],value_vars=['Reference proportion','Batch proportion'],var_name='Dataset',value_name='Proportion'),x='Bin / category',y='Proportion',color='Dataset',barmode='group',title=feature).show()
    new_predictions.to_csv('predictions.csv',index=False)
    if IN_COLAB:
        from google.colab import files
        files.download('predictions.csv')
''')
    md('## 9. Project history and activity log\n\nThis log describes saved actions across the project, including earlier versions. To reproduce an older workflow rather than this exported snapshot, open that version in the app and export its notebook.')
    code('project_history = '+repr(history or [])+'\ndisplay(pd.DataFrame(project_history))\nactivity_log = '+repr(activity)+'\nprint(activity_log)')
    if state.get('loaded'):
        md('### Legacy imported model\nThis project contains metadata for a previously imported model. Its external training process cannot be reconstructed from the bundle alone. Saved batch results are retained, but this notebook rebuilds only models trained in the exported study.')
    for i,cell in enumerate(cells):cell['id']=f'cell-{i:03d}'
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'ml_workflow.ipynb','provenance':[]}},'cells':cells}
    return json.dumps(notebook,ensure_ascii=False,indent=1,allow_nan=False).encode('utf-8')
