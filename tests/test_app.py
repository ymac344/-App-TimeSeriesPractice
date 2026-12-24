from pathlib import Path
from streamlit.testing.v1 import AppTest
APP=Path(__file__).resolve().parents[1]/'explanatory_app.py'

def click(at,label):
    if label=='Create study' and not any(b.label==label for b in at.button):
        click(at,'Use dataset & configure evaluation')
    next(b for b in at.button if b.label==label).click().run(timeout=120)
    healthy(at)
    return at

def healthy(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]

def stage(at,index):
    from ml_lab.progress import STAGES
    at.sidebar.radio[0].set_value(STAGES[1 if index==0 else index+2]).run(timeout=120)
    healthy(at)

def test_full_regression_workflow_and_lock():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data());healthy(at)
    about = next(e for e in at.sidebar.expander if e.label == "About the app")
    details = " ".join(m.value for m in about.markdown)
    assert all(s in details for s in ("OMG411", "Supply Chain Analytics", "University of Rochester",
                                       "Simon Business School", "Yaron Shaposhnik", "Licensing"))
    for name, url in [("University of Rochester", "https://www.rochester.edu/"),
                      ("Simon Business School", "https://simon.rochester.edu/"),
                      ("Yaron Shaposhnik", "https://yaronshap.github.io/")]:
        assert f"[{name}]({url})" in details
    assert any("MIT License" in c.value for c in about.caption)
    click(at,'Create study')
    assert [m.value for m in at.metric]==['540','180','180']
    downloads={d.label for d in at.download_button}
    assert 'Download project ZIP' in downloads
    assert downloads.isdisjoint({'Download training data','Download split membership'})
    click(at,'Continue to preprocessing');click(at,'Apply pipeline')
    click(at,'Continue to model training')
    select_models(at,['Baseline','Linear / logistic'])
    click(at,'Train selected models')
    assert len(at.session_state['runs'])==2
    assert at.session_state['final'] is None
    assert len(at.sidebar.radio[0].options)==7
    stage(at,2)
    at.number_input(key='cfg_formula_count').set_value(1).run()
    at.text_input(key='cfg_formula_0_name').set_value('product')
    at.text_input(key='cfg_formula_0_text').set_value('[feature_1]*[feature_2]')
    click(at,'Apply pipeline');click(at,'Continue to model training')
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    assert at.session_state['runs'][0]['config']['formulas']==[]
    assert len(at.session_state['runs'])==3
    assert not any(s.label=='Inspect experiment' for s in at.selectbox)
    click(at,'Continue to model inspection')
    at.selectbox(key='compare_run').set_value('R03').run()
    click(at,'Continue to final test')
    at.selectbox[0].set_value('R03').run()
    at.text_area[0].set_value('Lower validation MAE with a justified interaction.').run()
    at.checkbox[0].check().run()
    stage(at,3)
    stage(at,5)
    assert not at.checkbox(key='test_confirm').value
    assert at.selectbox(key='test_choice').value=='R03'
    at.checkbox(key='test_confirm').check().run()
    click(at,'Lock model & evaluate final test')
    assert at.session_state['final'] is not None
    assert len(at.sidebar.radio[0].options)==9
    comparison=at.dataframe[0].value.set_index('Metric')
    run=at.session_state['runs'][2]
    assert comparison.loc['MAE','Training']==run['train_metrics']['MAE']
    assert comparison.loc['MAE','Validation']==run['val_metrics']['MAE']
    assert comparison.loc['MAE','Final test']==at.session_state['final']['metrics']['MAE']
    assert comparison.loc['MAE','Baseline test']==at.session_state['final']['baseline_metrics']['MAE']
    stage(at,3)
    assert next(b for b in at.button if b.label=='Train selected models').disabled
    stage(at,2)
    assert next(b for b in at.button if b.label=='Apply pipeline').disabled
    stage(at,6)
    click(at,'Run batch prediction')
    assert len(at.session_state['batch_result']['predictions'])==900
    assert 'drift' not in at.session_state['batch_result']
    assert not any('monitor' in d.label.lower() for d in at.download_button)
    assert not any('Export' in label for label in at.sidebar.radio[0].options)
    assert at.sidebar.radio[0].value=='8 · Predict'
    at.download_button(key='sidebar_download_zip').click().run(timeout=120)
    healthy(at)
    assert any(d.label=='Download project ZIP' for d in at.get('download_button'))
    assert not any(d.label=='Download activity log' for d in at.download_button)

def test_classification_smoke():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(task='Classification'))
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    scores=at.session_state['runs'][0]['val_metrics']
    assert {'Accuracy','Balanced accuracy','Macro F1','ROC AUC','Log loss'}==set(scores)
    assert at.session_state['runs'][0]['cv_metric']=='Balanced accuracy'
    click(at,'Continue to model inspection')
    assert at.sidebar.radio[0].value=='6 · Model inspection'
    assert at.selectbox(key='compare_class_R01').value==1
    click(at,'Compute SHAP importance')
    assert any('Mean absolute SHAP' in d.value for d in at.dataframe)
    assert any('Partial dependence' in k for k in at.session_state['report_plots'])
    assert any('SHAP importance' in k for k in at.session_state['report_plots'])
    at.selectbox(key='compare_class_R01').set_value(0).run()
    healthy(at)
    assert not any('Mean absolute SHAP' in d.value for d in at.dataframe)


def uploaded_app(frame, filename='uploaded.csv'):
    # AppTest has no uploader setter: supply bytes at the UI upload boundary.
    script = f"""
import io
import runpy
from unittest.mock import patch
import streamlit as st
upload=io.BytesIO(st.session_state['_test_upload_bytes']);upload.name={filename!r}
def uploader(label, **kwargs):
    return upload if label in ['Dataset file','Prediction file'] else None
with patch.object(st, 'file_uploader', side_effect=uploader):
    runpy.run_path({str(APP)!r}, run_name='__main__')
"""
    at=AppTest.from_string(script,default_timeout=120)
    at.session_state['_test_upload_bytes']=frame.to_csv(index=False).encode()
    at.run()
    assert at.sidebar.radio[0].options==['Project details']
    start_project(at)
    assert at.sidebar.radio[0].options==['Project details ✓','1 · Dataset selection']
    click(at,'Use dataset & configure evaluation')
    return at


def test_upload_drives_schema_and_new_study_resets_state():
    from ml_lab.sample import sample_data
    frame=sample_data(150).rename(columns={'feature_1':'observed_temperature','feature_2':'sensor_id','category':'material','target':'strength'})
    at=uploaded_app(frame);healthy(at)
    assert next(r for r in at.radio if r.label=='Evaluation approach').value=='Validation set'
    assert next(s for s in at.selectbox if s.label=='Target column').value=='strength'
    click(at,'Create study')
    assert set(at.session_state['config']['numeric'])=={'observed_temperature','sensor_id'}
    click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    assert len(at.session_state['runs'])==1
    stage(at,0)
    other=sample_data(150,task='Classification').rename(columns={'target':'quality','feature_1':'length','feature_2':'width'})
    at.session_state['_test_upload_bytes']=other.to_csv(index=False).encode()
    at.run();healthy(at)
    next(r for r in at.radio if r.label=='Data source').set_value('Upload CSV or Excel').run()
    click(at,'Use dataset & configure evaluation')
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study')
    assert at.session_state['study']['target']=='quality'
    assert at.session_state['runs']==[]
    click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    assert 'Balanced accuracy' in at.session_state['runs'][0]['val_metrics']


def test_eda_colored_pairs_and_suggestions():
    from sklearn.datasets import load_iris
    at=uploaded_app(load_iris(as_frame=True).frame)
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study')
    study=at.session_state['study']
    expected=study['data'].iloc[study['train']].groupby('target',observed=True).mean().T
    expected.index.name='Feature'
    table=next(d.value for d in at.dataframe if d.value.index.name=='Feature')
    import pandas as pd
    pd.testing.assert_frame_equal(table,expected)
    x=next(s for s in at.selectbox if s.label=='X feature')
    y=next(s for s in at.selectbox if s.label=='Y feature')
    assert 'target' not in x.options
    assert x.value not in y.options
    click(at,'Suggest feature pairs')
    assert len(at.session_state['eda_pair_ranking'])==6
    suggested=next(s for s in at.selectbox if s.label=='Suggested pair')
    assert len(suggested.options)==5
    suggested.select_index(1).run();healthy(at)
    next(s for s in at.selectbox if s.label=='X feature').select_index(2).run();healthy(at)
    stage(at,0)
    click(at,'Create study')
    assert 'eda_pair_ranking' not in at.session_state


def test_eda_embedding_controls_and_results():
    from sklearn.datasets import load_iris
    at=uploaded_app(load_iris(as_frame=True).frame)
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study')
    for method in ['PCA','t-SNE','UMAP']:
        next(s for s in at.selectbox if s.label=='Embedding method').set_value(method).run()
        healthy(at)
        click(at,'Compute embedding')
        result=at.session_state['eda_embeddings'][method]['result']
        assert len(result['points'])==len(at.session_state['study']['train'])
    next(s for s in at.selectbox if s.label=='Embedding method').set_value('PCA').run()
    assert len(at.session_state['eda_embeddings'])==3
    next(s for s in at.checkbox if s.label=='Whiten components').check()
    click(at,'Compute embedding')
    assert at.session_state['eda_embeddings']['PCA']['signature']['settings']['parameters']['whiten']
    stage(at,0)
    click(at,'Create study')
    assert 'eda_embeddings' not in at.session_state


def test_custom_missing_markers_apply_clear_runs_and_remove_rules():
    from ml_lab.sample import sample_data
    frame=sample_data(150)
    frame.loc[:20,'feature_1']=-999
    frame.loc[:20,'category']='unknown'
    at=uploaded_app(frame)
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Baseline'])
    click(at,'Train selected models')
    assert at.session_state['runs']
    stage(at,1)
    next(s for s in at.selectbox if s.label=='Apply markers to').set_value('feature_1').run()
    next(t for t in at.text_area if t.label.startswith('Missing-value markers')).set_value('-999')
    click(at,'Apply missing-value markers')
    assert at.session_state['study']['data'].feature_1.isna().sum()==21
    assert not at.session_state['runs']
    next(s for s in at.selectbox if s.label=='Apply markers to').set_value(None).run()
    next(t for t in at.text_area if t.label.startswith('Missing-value markers')).set_value('unknown')
    click(at,'Apply missing-value markers')
    assert at.session_state['study']['data'].category.isna().sum()==21
    assert at.session_state['study']['data'].feature_1.isna().sum()==21
    next(s for s in at.selectbox if s.label=='Apply markers to').set_value('feature_1').run()
    next(t for t in at.text_area if t.label.startswith('Missing-value markers')).set_value('')
    click(at,'Apply missing-value markers')
    assert at.session_state['study']['data'].feature_1.isna().sum()==0
    assert at.session_state['study']['data'].category.isna().sum()==21


def start_project(at,name='Test analytics project'):
    next(t for t in at.text_input if t.label=='Project name').set_value(name)
    click(at,'Create project')


def select_models(at,names):
    from ml_lab.engine import MODEL_NAMES
    for name in MODEL_NAMES:
        next(c for c in at.checkbox if c.label=='Consider '+name).set_value(name in names).run()
    healthy(at)


def enable_legacy_graph_for_test(monkeypatch):
    # Exercise the retained graph editor without exposing it to users.
    from ml_lab.graph_ui import graph_builder
    from ml_lab.engine import validate_config
    def render(study, save_project, go_stage):
        graph_builder(study, save_project, validate_config)
    monkeypatch.setattr('ml_lab.feature_ui.feature_editor', render)


def test_graph_authoring_generate_and_repository_resume(monkeypatch):
    from ml_lab.feature_ui import feature_editor
    enable_legacy_graph_for_test(monkeypatch)
    from sklearn.datasets import load_iris
    from ml_lab.repository import list_projects,list_snapshots
    frame=load_iris(as_frame=True).frame
    at=uploaded_app(frame)
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study');click(at,'Continue to preprocessing')
    click(at,'Generate scikit-learn pipeline')
    assert at.session_state['graph_preview']['columns']==4
    next(s for s in at.selectbox if s.label=='Select a node').set_value('input').run()
    next(s for s in at.selectbox if s.label=='Node action').set_value('Filter columns').run()
    next(s for s in at.multiselect if s.label=='Columns to keep').set_value(list(frame.columns[:2]))
    click(at,'Add filtered node')
    first=at.session_state['graph_draft']['nodes'][0]['id']
    next(s for s in at.selectbox if s.label=='Select a node').set_value(first).run()
    next(s for s in at.selectbox if s.label=='Node action').set_value('Transform').run()
    next(s for s in at.selectbox if s.label=='Transformation').set_value('Polynomial features').run()
    click(at,'Add transformation')
    final=at.session_state['graph_draft']['nodes'][-1]['id']
    next(s for s in at.selectbox if s.label=='Select a node').set_value(final).run()
    next(s for s in at.selectbox if s.label=='Node action').set_value('Select as final node').run()
    click(at,'Use as final node');click(at,'Generate scikit-learn pipeline')
    assert at.session_state['graph_preview']['columns']==5
    project=at.session_state['project']['id']
    assert len(list_snapshots(project))>=4
    # Reopen the legacy graph with the live feature editor.
    monkeypatch.setattr('ml_lab.feature_ui.feature_editor', feature_editor)
    resumed=AppTest.from_file(str(APP),default_timeout=120).run();healthy(resumed)
    assert resumed.sidebar.radio[0].value=='Project details'
    click(resumed,'Open selected project')
    assert resumed.session_state['project']['id']==project
    assert resumed.session_state['generated_pipeline'] is not None
    assert resumed.session_state['graph_preview']['columns']==5
    stage(resumed,2)
    assert not any(r.label=='Pipeline builder' for r in resumed.radio)
    assert resumed.selectbox(key='cfg_feature_0_type').value=='Numeric'
    click(resumed,'Continue to model training')
    assert resumed.session_state['config']['graph']['nodes']
    resumed.sidebar.radio[0].set_value('Project details').run()
    click(resumed,'Delete selected project')
    assert not list_projects()
    from ml_lab.repository import repository_root
    assert not (repository_root()/project).exists()


def test_training_cards_random_search_and_sequential_cv():
    from ml_lab.sample import sample_data
    frame=sample_data(120).drop(columns='category')
    at=uploaded_app(frame)
    labels=[r.label for r in at.radio]
    assert labels.index('Row split strategy') < labels.index('Evaluation approach')
    assert not any('Group identifier' in s.label for s in at.selectbox)
    next(r for r in at.radio if r.label=='Evaluation approach').set_value('Cross-validation').run()
    next(r for r in at.radio if r.label=='Row split strategy').set_value('Sequential').run()
    assert not at.selectbox(key='split_repeats').disabled
    at.selectbox(key='split_repeats').set_value(2)
    next(s for s in at.selectbox if s.label=='Cross-validation folds').set_value(3)
    click(at,'Create study')
    assert not len(at.session_state['study']['val'])
    click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3);select_models(at,['Linear / logistic'])
    fields=[t for t in at.text_input if t.label.startswith('Candidate values for ') and t.label.endswith(' · Linear / logistic')]
    assert len(fields)==4
    assert next(t for t in fields if t.label.startswith('Candidate values for alpha')).value=='[1.0]'
    next(m for m in at.multiselect if m.label=='Hyperparameters to tune · Linear / logistic').set_value(['alpha']).run()
    next(t for t in at.text_input if t.label=='Candidate values for alpha · Linear / logistic').set_value('[0.1, 1.0, 10.0]')
    next(s for s in at.selectbox if s.label=='Search method · Linear / logistic').set_value('Randomized search').run()
    assert next(t for t in at.text_input if t.label=='Candidate values for alpha · Linear / logistic').value=='[0.0001, 100.0]'
    assert next(s for s in at.selectbox if s.label=='Sampling for alpha · Linear / logistic').value=='Log-uniform range'
    next(n for n in at.number_input if n.label=='Random search candidates · Linear / logistic').set_value(2)
    click(at,'Train selected models')
    run=at.session_state['runs'][0]
    assert run['evaluation']=='Cross-validation' and run['search_candidates']==2
    assert len(run['cv_scores'])==6 and not run['val_metrics']
    assert run['fold_sizes']==[(64,32)]*6
    stage(at,4)
    assert any('Training diagnostics' in h.value for h in at.subheader)
    assert not any("permutation importance" in b.label for b in at.button)
    stage(at,5)
    assert 'Final test' not in at.dataframe[0].value.columns
    assert not at.text_area(key='test_reason').value
    lock_label='Lock model & evaluate final test'
    assert next(b for b in at.button if b.label==lock_label).disabled
    at.checkbox(key='test_confirm').check().run()
    assert not next(b for b in at.button if b.label==lock_label).disabled
    click(at,lock_label)
    assert at.session_state['final']['reasoning']==''
    comparison=at.dataframe[0].value.set_index('Metric')
    from math import isclose
    assert isclose(comparison.loc['MAE','Cross-validation mean'],sum(run['cv_scores'])/6)
    assert comparison['Cross-validation mean'].count()==1
    assert comparison.loc['MAE','Final test']==at.session_state['final']['metrics']['MAE']


def test_progress_checks_and_changed_dataset_reset():
    from ml_lab.sample import sample_data
    from ml_lab.progress import STAGES
    frame=sample_data(120).drop(columns='category')
    at=uploaded_app(frame)
    assert at.session_state['completed_steps']==['project','dataset']
    assert '1 · Dataset selection ✓' in at.sidebar.radio[0].options
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    assert not any(r.label=='Pipeline builder' for r in at.radio)
    assert not any(b.label=='Generate scikit-learn pipeline' for b in at.button)
    assert not any(m.label=='Numeric predictors' for m in at.multiselect)
    click(at,'Apply pipeline')
    assert '4 · Preprocessing ✓' in at.sidebar.radio[0].options
    stage(at,3);select_models(at,['Linear / logistic']);click(at,'Train selected models')
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options
    stage(at,0)
    assert not any('Sample' in option for option in next(r for r in at.radio if r.label=='Data source').options)
    changed=frame.copy();changed.iloc[0,0]+=50
    at.session_state['_test_upload_bytes']=changed.to_csv(index=False).encode()
    next(r for r in at.radio if r.label=='Data source').set_value('Upload CSV or Excel').run()
    click(at,'Use dataset & configure evaluation')
    assert at.session_state['study'] is None
    assert at.session_state['runs']==[] and at.session_state['config'] is None
    assert at.session_state['completed_steps']==['project','dataset']
    assert len(at.sidebar.radio[0].options)==3


def test_graph_duplicate_rename_and_cascade_delete(monkeypatch):
    enable_legacy_graph_for_test(monkeypatch)
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(120).drop(columns='category'))
    click(at,'Create study');click(at,'Continue to preprocessing')
    def action(node,name):
        next(s for s in at.selectbox if s.label=='Select a node').set_value(node).run()
        next(s for s in at.selectbox if s.label=='Node action').set_value(name).run()
    action('input','Duplicate');click(at,'Create copies')
    nodes=at.session_state['graph_draft']['nodes']
    assert len(nodes)==2
    assert [n['label'] for n in nodes]==['Original features copy 1','Original features copy 2']
    first,second=[n['id'] for n in nodes]
    action(first,'Rename')
    next(t for t in at.text_input if t.label=='Node name').set_value('My branch')
    click(at,'Rename node')
    assert at.session_state['graph_draft']['nodes'][0]['label']=='My branch'
    action(first,'Merge branches')
    next(m for m in at.multiselect if m.label=='Other nodes to join').set_value([second]).run()
    click(at,'Merge selected branches')
    merged=at.session_state['graph_draft']['nodes'][-1]['id']
    action(merged,'Select as final node');click(at,'Use as final node')
    action(first,'Delete');click(at,'Delete node and downstream nodes')
    graph=at.session_state['graph_draft']
    assert [n['id'] for n in graph['nodes']]==[second]
    assert graph['output']=='input'
    healthy(at)


def test_project_details_persist_and_reset():
    at=AppTest.from_file(str(APP),default_timeout=120).run()
    assert not at.tabs
    at.text_area[0].set_value('Weekly sales')
    start_project(at,'Demand')
    at.sidebar.radio[0].set_value('Project details').run()
    assert at.text_input[0].value=='Demand'
    assert at.text_area[0].value=='Weekly sales'
    at.text_input[0].set_value('Demand study')
    click(at,'Save project details')
    stage(at,0)
    at.sidebar.radio[0].set_value('Project details').run()
    assert at.text_input[0].value=='Demand study'
    click(at,'Reset and start a new project')
    assert not at.session_state['project'] and not at.text_input[0].value
    at.radio(key='project_action').set_value('Load project').run()
    healthy(at)
    assert at.get('file_uploader')[0].label=='Project ZIP'


def test_fully_connected_network_controls_reach_training():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(90).drop(columns='category'))
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Neural network (MLP)'])
    next(n for n in at.number_input if n.label=='Number of hidden layers').set_value(2).run()
    next(n for n in at.number_input if n.label=='Units in hidden layer 1').set_value(8)
    next(n for n in at.number_input if n.label=='Units in hidden layer 2').set_value(4)
    next(s for s in at.selectbox if s.label=='Hidden-layer activation').set_value('tanh')
    next(n for n in at.number_input if n.label=='Initial learning rate').set_value(.005)
    next(t for t in at.text_input if t.label=='Candidate values for max_iter · Neural network (MLP)').set_value('[10]')
    click(at,'Train selected models')
    run=at.session_state['runs'][0]
    model=run['pipeline'].named_steps['model']
    assert model.hidden_layer_sizes==(8,4)
    assert model.activation=='tanh' and model.learning_rate_init==.005
    assert [weights.shape[1] for weights in model.coefs_[:-1]]==[8,4]
    stage(at,1);stage(at,3)
    assert next(n for n in at.number_input if n.label=='Number of hidden layers').value==2
    assert next(n for n in at.number_input if n.label=='Units in hidden layer 2').value==4
    healthy(at)


def test_feature_editor_training_and_restore():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data())
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    at.number_input(key='cfg_formula_count').set_value(1).run()
    at.text_input(key='cfg_formula_0_name').set_value('extra')
    at.text_input(key='cfg_formula_0_text').set_value(r'\sqrt{[feature_1]^2}')
    at.multiselect(key='cfg_feature_0Numeric_steps').set_value(['Signed log','Standard'])
    at.selectbox(key='cfg_feature_0Numeric_fill').set_value('Median')
    click(at,'Apply pipeline')
    assert 'extra' in at.session_state['cfg_feature_preview']
    click(at,'Continue to model training')
    select_models(at,['Baseline'])
    click(at,'Train selected models')
    stage(at,2)
    assert at.text_input(key='cfg_formula_0_name').value=='extra'
    assert at.multiselect(key='cfg_feature_0Numeric_steps').value==['Signed log','Standard']
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    stage(resumed,2)
    assert resumed.text_input(key='cfg_formula_0_text').value==r'\sqrt{[feature_1]^2}'
    model=resumed.session_state['runs'][0]['pipeline']
    assert 'extra' in model.named_steps['features'].transform(sample_data().head())
    resumed.text_input(key='cfg_formula_0_text').set_value('[target] + 1')
    next(b for b in resumed.button if b.label=='Apply pipeline').click().run()
    assert any('Unknown input' in e.value for e in resumed.error)
    assert resumed.session_state['config']['formulas'][0]['formula']==r'\sqrt{[feature_1]^2}'


def test_date_and_exclusion_editor():
    import pandas as pd
    from ml_lab.artifacts import manifest
    from ml_lab.engine import final_fit
    from ml_lab.search import train_search
    data = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=100).astype(str),
                         "skip": range(100), "omit": range(100), "target": range(100)})
    data.loc[::10, "when"] = "bad date"
    at = uploaded_app(data)
    click(at, "Create study")
    click(at, "Continue to preprocessing")
    assert all(at.checkbox(key=f"cfg_feature_{i}_include").value for i in range(4))
    assert at.checkbox(key="cfg_feature_3_include").disabled
    at.checkbox(key="cfg_feature_1_include").uncheck()
    at.selectbox(key="cfg_feature_2Numeric_fill").set_value("Exclude column")
    at.selectbox(key="cfg_feature_0_type").set_value("Date").run()
    healthy(at)
    for i in range(4):
        assert at.selectbox(key=f"cfg_feature_0Date{i}").value == "Ignored"
    at.selectbox(key="cfg_feature_0Date1").set_value("Binary")
    at.selectbox(key="cfg_feature_0Date2").set_value("Numerical")
    at.selectbox(key="cfg_feature_0Date_fill").set_value("Exclude row")
    click(at, "Apply pipeline")
    assert sum(at.session_state["cfg_dropped"]) == 10
    assert len(at.session_state["cfg_feature_preview"].columns) == 5
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,"Open selected project")
    stage(resumed,2)
    assert not resumed.checkbox(key="cfg_feature_1_include").value
    assert resumed.selectbox(key="cfg_feature_2Numeric_fill").value == "Exclude column"
    assert resumed.selectbox(key="cfg_feature_0Date1").value == "Binary"
    study=resumed.session_state["study"]
    run=train_search(study,resumed.session_state["config"],"Baseline",{})
    assert manifest(study,final_fit(study,run))["features"] == ["when"]


def test_binary_editor_remembers_positive_value():
    import pandas as pd
    from ml_lab.artifacts import export_bundle, load_bundle, manifest
    from ml_lab.engine import final_fit
    from ml_lab.search import train_search
    frame = pd.DataFrame({"flag": ["Yes", "No"] * 50, "target": range(100)})
    at = uploaded_app(frame)
    click(at, "Create study")
    click(at, "Continue to preprocessing")
    at.selectbox(key="cfg_feature_0_type").set_value("Binary").run()
    healthy(at)
    assert at.selectbox(key="cfg_feature_0Binary_one").value == "Yes"
    at.selectbox(key="cfg_feature_0Binary_one").set_value("No")
    click(at, "Apply pipeline")
    resumed = AppTest.from_file(str(APP), default_timeout=120).run()
    click(resumed, "Open selected project")
    stage(resumed, 2)
    assert resumed.selectbox(key="cfg_feature_0_type").value == "Binary"
    assert resumed.selectbox(key="cfg_feature_0Binary_one").value == "No"
    study = resumed.session_state["study"]
    run = train_search(study, resumed.session_state["config"], "Linear / logistic", {})
    final = final_fit(study, run)
    loaded, _ = load_bundle(export_bundle(final["pipeline"], manifest(study, final)))
    assert loaded.named_steps["features"].transform(frame.head(2)).flag.tolist() == [0, 1]


def test_lag_only_model_and_sidebar_log():
    import numpy as np
    import pandas as pd
    from ml_lab.artifacts import manifest, load_bundle, export_bundle
    from ml_lab.engine import final_fit
    from ml_lab.search import train_search
    raw = pd.DataFrame({"period": range(100), "price": np.arange(100) * 2, "sales": range(100)})
    at = uploaded_app(raw)
    assert [b.label for b in at.sidebar.download_button] == ["Download project ZIP"]
    at.radio(key="split_strategy").set_value("Sequential").run()
    click(at, "Create study")
    click(at, "Continue to preprocessing")
    at.checkbox(key="cfg_feature_0_include").uncheck()
    at.checkbox(key="cfg_feature_1_include").uncheck()
    at.selectbox(key="cfg_lag_time").set_value("period").run()
    healthy(at)
    at.checkbox(key="cfg_lag_1_use").check().run()
    assert at.selectbox(key="cfg_lag_1_fill").value == "Exclude row"
    at.number_input(key="cfg_lag_1_periods").set_value(2)
    at.selectbox(key="cfg_lag_1_fill").set_value("Zero")
    click(at, "Apply pipeline")
    preview = at.session_state["cfg_feature_preview"]
    assert list(preview) == ["price_lag_1", "price_lag_2"]
    history = at.session_state["cfg_lag_preview"]
    assert history.period.is_monotonic_increasing
    assert history.price_lag_1.equals(history.price.shift(1))
    assert history.price_lag_2.equals(history.price.shift(2))
    study = at.session_state["study"]
    training = study["data"].iloc[study["train"]]
    expected = training.sort_values("period").price.shift(2).fillna(0)
    np.testing.assert_array_equal(preview.price_lag_2, expected.loc[preview.index])
    reopened = AppTest.from_file(str(APP), default_timeout=120).run()
    click(reopened, "Open selected project")
    stage(reopened, 2)
    assert reopened.selectbox(key="cfg_lag_time").value == "period"
    assert reopened.number_input(key="cfg_lag_1_periods").value == 2
    click(reopened, "Continue to model training")
    select_models(reopened, ["Linear / logistic"])
    click(reopened, "Train selected models")
    click(reopened, "Continue to model inspection")
    assert not any("permutation importance" in b.label for b in reopened.button)
    click(reopened, "Compute SHAP importance")
    assert any("price_lag_2" in table.value["Feature"].tolist() for table in reopened.dataframe if "Feature" in table.value)
    stage(reopened, 2)
    assert not reopened.checkbox(key="cfg_feature_1_include").value
    run = train_search(study, reopened.session_state["config"], "Linear / logistic", {})
    final = final_fit(study, run)
    loaded, meta = load_bundle(export_bundle(final["pipeline"], manifest(study, final)))
    assert set(meta["features"]) == {"price", "period"}
    future = pd.DataFrame({"period": [102, 100, 101], "price": [204, 200, 202]})
    out = loaded.named_steps["features"].transform(future)
    assert out.price_lag_2.iloc[0] == 200


def test_lag_matching_editor_checks_sku_and_store():
    import pandas as pd
    frame = pd.DataFrame([(week,sku,store,week*5+store,week+1) for week in range(20)
                          for sku in ("X","Y") for store in (1,2)],
                         columns=["week","sku","store","price","sales"])
    at = uploaded_app(frame)
    at.radio(key="split_strategy").set_value("Sequential").run()
    click(at,"Create study")
    click(at,"Continue to preprocessing")
    at.selectbox(key="cfg_lag_time").set_value("week").run()
    match = at.multiselect(key="cfg_lag_match_1")
    assert set(match.options)=={"sku","store","price"}
    match.set_value(["sku"]).run()
    at.checkbox(key="cfg_lag_3_use").check()
    stage(at,1)
    stage(at,2)
    assert at.checkbox(key="cfg_lag_3_use").value
    assert at.multiselect(key="cfg_lag_match_1").value==["sku"]
    next(b for b in at.button if b.label=="Apply pipeline").click().run()
    assert any("duplicate combinations" in e.value for e in at.error)
    at.multiselect(key="cfg_lag_match_1").set_value(["sku","store"]).run()
    click(at,"Apply pipeline")
    assert at.session_state["cfg_lag_counts"]["price_lag_1"] > 0
    resumed = AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,"Open selected project")
    stage(resumed,2)
    assert resumed.multiselect(key="cfg_lag_match_1").value == ["sku","store"]


def test_sidebar_saves_pipeline_draft_and_tracks_review_until_retrained():
    from ml_lab.sample import sample_data
    from ml_lab.repository import load_snapshot
    at=uploaded_app(sample_data(120).drop(columns='category'))
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    click(at,'Apply pipeline')
    stage(at,3)
    select_models(at,['Baseline'])
    click(at,'Train selected models')
    stage(at,2)
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options
    key='cfg_feature_0_include'
    at.checkbox(key=key).uncheck().run()
    assert '5 · Train & compare ↻' in at.sidebar.radio[0].options
    stage(at,1)
    _,snapshot=load_snapshot(at.session_state['project']['id'])
    assert snapshot['draft_controls']['pipeline'][key] is False
    assert snapshot['config']==snapshot['runs'][0]['config']
    stage(at,2)
    assert not at.checkbox(key=key).value
    at.checkbox(key=key).check().run()
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options
    at.checkbox(key=key).uncheck().run()
    click(at,'Apply pipeline')
    assert '4 · Preprocessing ✓' in at.sidebar.radio[0].options
    assert '5 · Train & compare ↻' in at.sidebar.radio[0].options
    assert len(at.sidebar.radio[0].options)==6
    stage(at,3)
    assert next(b for b in at.button if b.label=='Continue to model inspection').disabled
    click(at,'Train selected models')
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options


def test_sidebar_preserves_split_and_feature_choices_across_reopen():
    from ml_lab.sample import sample_data
    from ml_lab.progress import STAGES
    at=uploaded_app(sample_data(120))
    at.slider(key='split_test').set_value(25).run()
    stage(at,0)
    at.sidebar.radio[0].set_value(STAGES[2]).run()
    assert at.slider(key='split_test').value == 25
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    at.multiselect(key='cfg_feature_0Numeric_steps').set_value(['Standard']).run()
    stage(at,1)
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    stage(resumed,2)
    assert resumed.multiselect(key='cfg_feature_0Numeric_steps').value==['Standard']
    resumed.sidebar.radio[0].set_value(STAGES[2]).run()
    click(resumed,'Create study')
    click(resumed,'Continue to preprocessing')
    assert resumed.multiselect(key='cfg_feature_0Numeric_steps').value==[]


def test_baseline_checklist_and_saved_selection():
    from ml_lab.sample import sample_data
    for task, options in [('Regression',['mean','median']),
                          ('Classification',['prior','most_frequent','stratified'])]:
        at=uploaded_app(sample_data(120, task=task).drop(columns='category'))
        at.selectbox(key='split_task').set_value(task)
        click(at,'Create study')
        click(at,'Continue to preprocessing')
        click(at,'Apply pipeline')
        stage(at,3)
        from ml_lab.engine import MODEL_NAMES
        docs=[m.value for m in at.markdown if 'https://scikit-learn.org/' in m.value]
        assert len(docs)==len(MODEL_NAMES)
        assert 'sklearn.linear_model.'+('Ridge' if task=='Regression' else 'LogisticRegression')+'.html' in docs[1]
        assert 'sklearn.neural_network.MLP'+('Regressor' if task=='Regression' else 'Classifier')+'.html' in docs[-1]
        assert all(at.checkbox(key='run_benchmark_'+option).value for option in options)
        assert not any(s.label.endswith(' · Baseline') for s in at.selectbox)
        select_models(at,['Baseline'])
        if task=='Regression':
            at.checkbox(key='run_benchmark_mean').uncheck().run()
            stage(at,2)
            stage(at,3)
            assert not at.checkbox(key='run_benchmark_mean').value
            options=options[1:]
        click(at,'Train selected models')
        assert at.session_state['runs'][0]['tuning_grid']=={'strategy':options}
        click(at,'Continue to model inspection')
        assert any('Benchmark' in table.value.columns and len(table.value)==len(options)
                   for table in at.dataframe)


def test_zip_backup_resumes_at_first_incomplete_screen():
    from ml_lab.progress import STAGES
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(80))
    assert len(at.sidebar.radio[0].options)==3
    at.session_state['_next_stage']=STAGES[6]
    at.run()
    assert at.sidebar.radio[0].value==STAGES[2]
    from ml_lab.portable import STATE_KEYS
    from ml_lab.export_ui import archive_bytes
    from ml_lab.repository import activity_entries
    previous=at.session_state['project']['latest_snapshot']
    assert not any(b.label=='Generate project ZIP' for b in at.button)
    at.sidebar.download_button(key='sidebar_download_zip').click().run()
    healthy(at)
    project=at.session_state['project']
    assert project['latest_snapshot']!=previous
    work={k:at.session_state[k] for k in STATE_KEYS if k in at.session_state}
    payload=archive_bytes(project,work,activity_entries(project['id']),{})
    at.sidebar.radio[0].set_value(STAGES[0]).run()
    assert sum(b.label=='Download project ZIP' for b in at.download_button)==1
    assert not any(e.label=='Save a project ZIP' for e in at.expander)
    assert 'export' not in at.session_state['completed_steps']
    script=f"""
import io,runpy
from unittest.mock import patch
import streamlit as st
def upload(label,**kwargs):
    if label=='Project ZIP':
        return io.BytesIO(st.session_state['_test_zip'])
with patch.object(st,'file_uploader',side_effect=upload):
    runpy.run_path({str(APP)!r},run_name='__main__')
"""
    resumed=AppTest.from_string(script,default_timeout=120)
    resumed.session_state['_test_zip']=payload
    resumed.run()
    resumed.radio(key='project_action').set_value('Load project').run()
    click(resumed,'Load project')
    assert resumed.sidebar.radio[0].value==STAGES[2]
    assert resumed.sidebar.radio[0].options==at.sidebar.radio[0].options
    click(resumed,'Create study')
    assert len(resumed.sidebar.radio[0].options)==4
    click(resumed,'Continue to preprocessing')
    assert len(resumed.sidebar.radio[0].options)==5
    assert next(b for b in resumed.button if b.label=='Continue to model training').disabled
    click(resumed,'Apply pipeline')
    assert len(resumed.sidebar.radio[0].options)==6


def test_random_split_hides_lag_controls_and_custom_features_remain():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(100))
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    assert not any(h.value=='Lagged features' for h in at.subheader)
    assert not any(s.label=='Temporal feature' for s in at.selectbox)
    assert any(h.value=='Custom features' for h in at.subheader)
    click(at,'Apply pipeline')
    assert all('lag' not in rule for rule in at.session_state['config']['feature_rules'].values())


def test_older_random_split_with_lags_keeps_applied_pipeline_until_confirmed():
    import pandas as pd
    from ml_lab.engine import default_config,split_study
    from ml_lab.repository import create_project,save_snapshot
    frame=pd.DataFrame({'period':range(100),'price':range(100),'sales':range(100)})
    study=split_study(frame,'sales','Regression')
    cfg=default_config(study)
    rules={key:dict(missing='Keep missing',steps=[]) for key in ('period','price')}
    rules['price']['lag']=dict(name='price_lag_1',time='period',match=[],periods=1,
                               kind='Numeric',steps=[],missing='Zero')
    cfg.update(graph=None,feature_rules=rules,formulas=[])
    project=create_project('Earlier project')
    save_snapshot(project['id'],dict(study=study,config=cfg,selected_data=frame,
                  completed_steps=['project','dataset','split','explore','pipeline']))
    at=AppTest.from_file(str(APP),default_timeout=120).run()
    click(at,'Open selected project')
    stage(at,2)
    assert not any(h.value=='Lagged features' for h in at.subheader)
    assert any('will remove the lags' in w.value for w in at.warning)
    assert at.session_state['config']==cfg
    assert not any('Recent activity' in m.value for m in at.sidebar.markdown)
    assert not any(c.value=='Latest 15 actions' for c in at.sidebar.caption)
    click(at,'Apply pipeline')
    assert 'lag' not in at.session_state['config']['feature_rules']['price']


def test_manual_save_indicator_changes_only_after_edits():
    from ml_lab.sample import sample_data
    from ml_lab.progress import STAGES
    from ml_lab.project_ui import sidebar_time
    assert sidebar_time('2026-07-01T02:03:04+00:00')=='2026-06-30 21:03:04 EST'
    at=uploaded_app(sample_data(80))
    def status():
        return next(m.value for m in at.sidebar.markdown if 'role="img"' in m.value)
    click(at,'Save workflow now')
    assert '✓' in status()
    assert not at.sidebar.success
    assert not any('Your data · Your prediction problem' in c.value for c in at.sidebar.caption)
    stamp=next(c.value for c in at.sidebar.caption if c.value.startswith('Last saved'))
    assert stamp.endswith(' EST') and 'T' not in stamp[:-3]
    at.sidebar.radio[0].set_value(STAGES[0]).run()
    assert '✓' in status()
    at.text_area(key='details_description').set_value('New objective').run()
    assert '↻' in status()
    click(at,'Save workflow now')
    assert '✓' in status() and at.session_state['project']['description']=='New objective'
    at.sidebar.radio[0].set_value(STAGES[2]).run()
    assert '✓' in status()
    at.slider(key='split_test').set_value(25).run()
    assert '↻' in status()
    stage(at,0)
    assert '↻' in status()
    click(at,'Save workflow now')
    assert '✓' in status()
    at.sidebar.radio[0].set_value(STAGES[2]).run()
    click(at,'Create study')
    assert '↻' in status()
    click(at,'Save workflow now')
    assert '✓' in status()


def test_sequential_order_controls_persist_and_apply():
    import numpy as np
    import pandas as pd
    from ml_lab.progress import STAGES
    frame = pd.DataFrame({'sku':np.arange(80)%5, 'period':np.arange(80)%8, 'y':np.arange(80)})
    at = uploaded_app(frame)
    assert not any(w.label=='Sort columns' for w in at.multiselect)
    at.radio(key='split_strategy').set_value('Sequential').run()
    controls=[w.key for w in at.main if w.type in ('radio','multiselect')]
    assert controls.index('split_strategy') < controls.index('split_sort_columns') < controls.index('split_evaluation')
    assert 'y' not in at.multiselect(key='split_sort_columns').options
    at.multiselect(key='split_sort_columns').set_value(['sku','period']).run()
    healthy(at)
    assert at.radio(key='split_direction_1').value == 'Increasing'
    at.radio(key='split_direction_0').set_value('Decreasing').run()
    at.button(key='priority_up_1').click().run()
    healthy(at)
    assert at.multiselect(key='split_sort_columns').value == ['period','sku']
    assert at.radio(key='split_direction_0').value == 'Decreasing'
    click(at,'Create study')
    study=at.session_state['study']
    expected=frame.sort_values(['period','sku'],ascending=[True,False]).index
    np.testing.assert_array_equal(np.concatenate([study[k] for k in ('train','val','test')]),expected)
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    resumed.sidebar.radio[0].set_value(STAGES[2]).run()
    assert resumed.multiselect(key='split_sort_columns').value == ['period','sku']
    assert resumed.radio(key='split_direction_0').value == 'Decreasing'
    resumed.selectbox(key='split_target').set_value('sku').run()
    healthy(resumed)
    assert resumed.multiselect(key='split_sort_columns').value == ['period']


def test_split_keeps_duplicate_rows():
    import pandas as pd
    from ml_lab.sample import sample_data
    frame = sample_data(80)
    at = uploaded_app(pd.concat([frame, frame.iloc[[0]]], ignore_index=True))
    assert not any('duplicate' in c.label.lower() for c in at.checkbox)
    click(at, 'Create study')
    study = at.session_state['study']
    assert len(study['data']) == 81
    assert study['data'].duplicated().sum() == 1
    assert study['duplicates_removed'] == 0
