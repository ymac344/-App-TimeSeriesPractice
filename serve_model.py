"""Schema-driven local prediction desk for exported ModelPractice pipelines."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import numpy as np
import pandas as pd
import streamlit as st
from ml_lab.display import dataframe, display_value
from ml_lab.artifacts import load_bundle, predict_batch, drift_report
from ml_lab.engine import read_table

ROOT=Path(__file__).parent
st.set_page_config(page_title='Prediction Desk · ModelPractice',page_icon='🔎',layout='wide')
st.title('Prediction Desk')
st.caption('Regression and classification · Inputs defined by your model')
st.markdown('Load a pipeline from ModelPractice, predict from new inputs, and compare predictions with observed outcomes when available.')
S=st.session_state
for key,value in {'deployed':None,'deployment_id':None,'events':[],'next_id':1}.items():
    if key not in S:S[key]=value

def activate(payload):
    model,meta=load_bundle(payload)
    S.deployed=(model,meta);S.deployment_id=hashlib.sha256(payload).hexdigest()[:12];S.events=[];S.next_id=1
    for key in list(S):
        if key.startswith(('input_', 'missing_', 'other_')):del S[key]

def record(frame):
    model,meta=S.deployed
    output=predict_batch(model,meta,frame)
    if output.empty:raise ValueError('No eligible rows after missing-value exclusions.')
    for _,row in output.iterrows():
        S.events.append({'prediction_id':f'P{S.next_id:05d}','created_utc':datetime.now(timezone.utc).isoformat(),
                         'model_id':S.deployment_id,'inputs':{c:row[c] for c in meta['features']},
                         'prediction':float(row['prediction']) if meta['task']=='Regression' else str(row['prediction']),'actual':None})
        S.next_id+=1
    return output

def log_frame():
    return pd.DataFrame([{**{k:v for k,v in e.items() if k!='inputs'},**{'input__'+k:v for k,v in e['inputs'].items()}} for e in S.events])

with st.sidebar:
    st.header('Launch a model')
    upload=st.file_uploader('Model bundle from ModelPractice',type=['zip'],help='Choose a trusted exported ZIP containing the fitted pipeline and its manifest.')
    if st.button('Launch uploaded model',disabled=upload is None,type='primary'):
        try:activate(upload.getvalue());st.success('Model launched. New prediction log started.')
        except Exception as e:st.error(str(e))
    if S.deployed:
        st.success('Model ready')
        st.caption('Model ID: '+S.deployment_id)
        st.caption('Loading another model starts a fresh log. Download results first.')
    st.caption('Local demonstration. Logs live in this browser session; export before refresh. No persistent service, authentication or automatic retraining is configured.')

if S.deployed is None:
    st.info('Upload the model ZIP exported from ModelPractice and click Launch uploaded model.')
    st.stop()
model,meta=S.deployed
st.caption(f"Active pipeline: {meta['model']} · Target: {meta['target']} ({meta['task']}) · Required inputs: {len(meta['features'])} · Model ID: {S.deployment_id}")
quote_tab,batch_tab,monitor_tab=st.tabs(['Predict one row','Process a batch','Monitor & add outcomes'])
with quote_tab:
    st.subheader('Inputs for a new prediction')
    with st.form('quote_form'):
        values={};cols=st.columns(2)
        for i,c in enumerate(meta['features']):
            ref=meta['reference_profile'][c];label=c
            with cols[i%2]:
                if c in meta['config']['numeric']:
                    default=float(ref['mean'] or 0)
                    values[c]=st.number_input(label,value=default,format='%.3f',key='input_'+c,help='Enter the measurement in the original units used during training.')
                    missing=st.checkbox('Value missing: '+label,key='missing_'+c,help='Send a missing value instead of the number entered above.')
                    if missing:values[c]=np.nan
                elif "date_parts" in meta["config"].get("feature_rules",{}).get(c,{}):
                    values[c]=st.text_input(label,key="input_"+c,help="Enter a date in YYYY-MM-DD format. Leave blank for missing.")
                else:
                    options=[x for x in ref['frequencies'] if x!='(missing)']
                    value=st.selectbox(label,options+['(missing)','Other / new category'],key='input_'+c,help='Choose a category observed during training or enter a different value below.')
                    other=st.text_input('Other value for '+label+' (if selected)',key='other_'+c,help='Enter a new category only if you selected the other option above.')
                    values[c]=np.nan if value=='(missing)' else (other.strip() if value=='Other / new category' else value)
        submitted=st.form_submit_button('Predict & record',type='primary')
    if submitted:
        try:
            output=record(pd.DataFrame([values]))
            st.metric('Predicted '+meta['target'],display_value(output.prediction.iloc[0]))
            if meta['task']=='Classification':dataframe(output.filter(like='probability__'),hide_index=True)
            st.success(f"Recorded {S.events[-1]['prediction_id']}. Attach the observed outcome under Monitor & add outcomes when available.")
        except Exception as e:st.error(str(e))
    st.caption('Missing values use the model’s stored preprocessing. Numeric predictions use the target’s original units; classification returns a learned class label.')
with batch_tab:
    st.subheader('Predict from a CSV or Excel batch')
    frame=None
    st.download_button('Download input-column template',pd.DataFrame(columns=meta['features']).to_csv(index=False).encode(),'prediction_template.csv','text/csv')
    file=st.file_uploader('Prediction batch',type=['csv','xlsx'],help='Upload rows containing the raw columns required by this model.')
    if file:
        try:frame=read_table(file.getvalue(),file.name)
        except Exception as e:st.error(str(e))
    if frame is not None:
        dataframe(frame.head(8),hide_index=True,width='stretch')
        st.caption('Each click records a new batch. Uploaded outcome columns are not used as observed labels; attach outcomes separately below.')
        if st.button('Predict batch & record predictions',type='primary'):
            try:
                output=record(frame);st.success(f'Recorded {len(output)} predictions. Open monitoring to inspect the log.')
            except Exception as e:st.error(str(e))
with monitor_tab:
    st.subheader('Prediction history and observed outcomes')
    if not S.events:st.info('Predict one row or process a batch first.')
    else:
        log=log_frame()
        st.metric('Logged predictions',len(log))
        st.download_button('Download prediction log',log.to_csv(index=False).encode(),'deployment_predictions.csv','text/csv')
        dataframe(log,width='stretch',hide_index=True)
        with st.form('actual_form'):
            prediction=st.selectbox('Prediction ID',[e['prediction_id'] for e in S.events],help='Choose which logged prediction to match with an observed outcome.')
            actual=st.number_input('Observed '+meta['target'],value=0.,format='%.3f',help='Enter the measured result to compare it with the prediction.') if meta['task']=='Regression' else st.selectbox('Observed '+meta['target'],list(model.classes_),help='Choose the true class for this prediction.')
            if st.form_submit_button('Attach outcome'):
                next(e for e in S.events if e['prediction_id']==prediction)['actual']=float(actual) if meta['task']=='Regression' else str(actual)
                st.rerun()
        st.download_button('Download outcomes template',pd.DataFrame({'prediction_id':[e['prediction_id'] for e in S.events],'actual':['']*len(S.events)}).to_csv(index=False).encode(),'outcomes_template.csv','text/csv')
        outcomes=st.file_uploader('Observed outcomes CSV (prediction_id, actual)',type=['csv'],help='Match predictions to their true outcomes with one prediction_id and actual value per row.')
        if st.button('Attach batch outcomes',disabled=outcomes is None):
            try:
                observed=read_table(outcomes.getvalue(),outcomes.name)
                if not {'prediction_id','actual'}.issubset(observed):raise ValueError('Required columns: prediction_id and actual.')
                if observed.prediction_id.isna().any() or observed.prediction_id.duplicated().any():raise ValueError('Prediction IDs must be nonmissing and unique.')
                if observed.actual.isna().any():raise ValueError('Observed outcomes cannot be missing.')
                if meta['task']=='Regression':
                    actuals=pd.to_numeric(observed.actual,errors='raise')
                    if not np.isfinite(actuals).all():raise ValueError('Observed outcomes must be finite numbers.')
                else:
                    actuals=observed.actual.astype(str)
                    if not set(actuals).issubset(set(model.classes_)):raise ValueError('Outcomes include classes unknown to the model.')
                lookup=dict(zip(observed.prediction_id.astype(str),actuals))
                if set(lookup)-{e['prediction_id'] for e in S.events}:raise ValueError('Outcomes include prediction IDs absent from this log.')
                for e in S.events:
                    if e['prediction_id'] in lookup:e['actual']=lookup[e['prediction_id']]
                st.rerun()
            except Exception as e:st.error(str(e))
        labeled=log.dropna(subset=['actual'])
        if len(labeled):
            st.metric('Observed outcomes',len(labeled))
            if meta['task']=='Regression':
                errors=labeled['actual'].astype(float)-labeled['prediction'].astype(float)
                a,b=st.columns(2);a.metric('Observed MAE',f'{errors.abs().mean():.3f}');b.metric('Observed RMSE',f'{np.sqrt((errors**2).mean()):.3f}')
            else:
                st.metric('Observed accuracy',f"{(labeled['actual']==labeled['prediction']).mean():.3%}")
                dataframe(pd.crosstab(labeled['actual'],labeled['prediction'],rownames=['Actual'],colnames=['Predicted']))
            st.caption('Only attached outcomes are scored. A few selected outcomes are not a representative performance evaluation.')
        else:st.info('No observed outcomes attached: predictive error cannot yet be measured.')
        st.subheader('Input monitoring against the training + validation reference')
        report=drift_report(meta,pd.DataFrame([e['inputs'] for e in S.events]))
        dataframe(report,hide_index=True,width='stretch')
        st.download_button('Download input monitoring',report.to_csv(index=False).encode(),'deployment_monitoring.csv','text/csv')
        st.caption('Heuristics: mean shift > 0.5 reference SD (any mean change for a constant reference), category total variation > 0.2, or missingness increase > 10 percentage points. A single row or small batch is not sufficient evidence of population drift. These flags do not trigger automatic retraining.')
