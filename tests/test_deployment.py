from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from ml_lab.sample import sample_data
from ml_lab.engine import split_study, default_config, train_candidate, final_fit
from ml_lab.artifacts import manifest, export_bundle
APP=Path(__file__).resolve().parents[1]/'serve_model.py'


def button(at,name):
    next(b for b in at.button if b.label==name).click().run(timeout=60)
    assert not at.exception,[e.message for e in at.exception]
    assert not at.error,[e.value for e in at.error]


@pytest.mark.parametrize('task',['Regression','Classification'])
def test_launch_predict_and_delayed_outcome(task):
    data=sample_data(150,task=task).rename(columns={'target':'custom_outcome','feature_1':'temperature'})
    study=split_study(data,'custom_outcome',task)
    cfg=default_config(study)
    cfg.update(graph=None,encoding='One-hot')
    run=train_candidate(study,cfg,'Linear / logistic',{},3)
    final=final_fit(study,run)
    bundle=export_bundle(final['pipeline'],manifest(study,final))
    script=f"""
import io
import runpy
from unittest.mock import patch
import streamlit as st
upload=io.BytesIO(st.session_state['bundle']);upload.name='model.zip'
def uploader(label, **kwargs):
    if label=='Model bundle from ModelPracticum':return upload
    if label=='Prediction batch':
        batch=io.BytesIO(st.session_state['batch']);batch.name='batch.csv';return batch
    return None
with patch.object(st, 'file_uploader', side_effect=uploader):
    runpy.run_path({str(APP)!r}, run_name='__main__')
"""
    at=AppTest.from_string(script,default_timeout=60)
    at.session_state['bundle']=bundle
    at.session_state['batch']=data.drop(columns='custom_outcome').head(10).to_csv(index=False).encode()
    at.run()
    button(at,'Launch uploaded model')
    assert next(n for n in at.number_input if n.label=='temperature')
    button(at,'Predict & record')
    event=at.session_state['events'][0]
    assert event['actual'] is None
    if task=='Regression':
        next(n for n in at.number_input if n.label=='Observed custom_outcome').set_value(-20.)
    else:
        next(n for n in at.selectbox if n.label=='Observed custom_outcome').set_value('Yes')
    button(at,'Attach outcome')
    assert at.session_state['events'][0]['actual']==(-20. if task=='Regression' else 'Yes')
    assert next(m for m in at.metric if m.label=='Observed outcomes').value=='1'
    button(at,'Predict batch & record predictions')
    assert len(at.session_state['events'])==11
