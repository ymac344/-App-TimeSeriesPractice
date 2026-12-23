import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from ml_lab.repository import create_project,save_snapshot,load_snapshot,list_snapshots,list_projects,delete_project,repository_root
from ml_lab.engine import split_study,default_config,train_candidate,final_fit
from ml_lab.graph import compile_graph


def test_project_roundtrip_versions_and_permanent_delete():
    study=split_study(load_iris(as_frame=True).frame,'target','Classification')
    config=default_config(study)
    run=train_candidate(study,config,'Linear / logistic',{},3)
    project=create_project('Analytics experiment','Iris workflow')
    state={'study':study,'config':config,'runs':[run],'generated_pipeline':compile_graph(config['graph'])}
    first=save_snapshot(project['id'],state,'First workflow')
    final=final_fit(study,run);state['final']=final
    save_snapshot(project['id'],state,'Final test')
    assert len(list_snapshots(project['id']))==2
    _,loaded=load_snapshot(project['id'])
    pd.testing.assert_frame_equal(loaded['study']['data'],study['data'])
    np.testing.assert_array_equal(loaded['final']['pipeline'].predict(study['data']),final['pipeline'].predict(study['data']))
    # A previously revealed test remains frozen even when selecting an older snapshot.
    _,old=load_snapshot(project['id'],first['id'])
    assert old['final'] is not None and old['_restored_seal']
    assert (repository_root()/project['id']/'datasets').is_dir()
    other=create_project('Keep this project')
    delete_project(project['id'])
    assert not (repository_root()/project['id']).exists()
    assert [p['id'] for p in list_projects()]==[other['id']]
    assert not (repository_root()/'.trash').exists()
    with pytest.raises(ValueError):delete_project('../outside')



def test_repository_rejects_path_traversal_and_preserves_versions():
    with pytest.raises(ValueError):load_snapshot('../outside')
    project=create_project('Safe')
    with pytest.raises(ValueError):load_snapshot(project['id'],'../../outside')
    save_snapshot(project['id'],{'config':{'a':1}})
    save_snapshot(project['id'],{'config':{'a':2}})
    versions=list_snapshots(project['id'])
    assert load_snapshot(project['id'],versions[-1]['id'])[1]['config']['a']==1


def test_activity_log_persists_across_versions():
    from ml_lab.repository import activity_entries,activity_text
    project=create_project('Log project')
    dataset=pd.DataFrame({'x':[1,2], 'target':[3,4]})
    first=save_snapshot(project['id'],{'selected_data':dataset,'selected_source':'example.csv'},'Dataset selected')
    save_snapshot(project['id'],{},'Manual workflow snapshot')
    entries=activity_entries(project['id'])
    assert len(entries)==3
    assert 'example.csv with 2 rows and 2 columns' in entries[1]['message']
    logfile=repository_root()/project['id']/'activity.log'
    content=logfile.read_text()
    assert content==activity_text(project['id'])
    load_snapshot(project['id'],first['id'])
    assert logfile.read_text()==content
    delete_project(project['id'])
    assert not logfile.exists()
