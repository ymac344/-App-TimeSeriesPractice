"""Batch monitoring from portable reference summaries; no held-out refitting."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ml_lab.display import dataframe, plot
from ml_lab.features import FeatureBuilder

REGRESSION_METRICS=('MAE','RMSE','R²')
CLASSIFICATION_METRICS=('Accuracy','Balanced accuracy','Macro F1','Log loss','ROC AUC')


def distribution_report(meta,frame):
    clean=FeatureBuilder(numeric=meta['config']['numeric'],categorical=meta['config']['categorical'],missing_rules=meta['config'].get('missing_rules'))._base(frame)
    rows=[]
    for feature,base in meta['reference_profile'].items():
        if base['kind']=='numeric':
            if 'bin_cuts' not in base:continue  # Older bundles retain mean/missingness diagnostics.
            cuts=base['bin_cuts'];values=pd.to_numeric(clean[feature],errors='coerce').to_numpy(dtype=float)
            values=values[np.isfinite(values)]
            if not len(values):continue
            counts=np.bincount(np.searchsorted(cuts,values,side='right'),minlength=len(cuts)+1)
            current=counts/counts.sum();reference=base['bin_frequencies']
            bounds=['−∞']+[f'{v:.3f}' for v in cuts]+['∞']
            labels=[f'{i+1}: [{bounds[i]}, {bounds[i+1]})' for i in range(len(reference))]
        else:
            ref=base['frequencies'];batch=clean[feature].fillna('(missing)').astype(str).value_counts(normalize=True).to_dict()
            labels=sorted(set(ref)|set(batch));reference=[ref.get(k,0) for k in labels];current=[batch.get(k,0) for k in labels]
        for label,ref,cur in zip(labels,reference,current):
            rows.append({'Feature':feature,'Bin / category':label,'Reference proportion':float(ref),'Batch proportion':float(cur)})
    return pd.DataFrame(rows,columns=['Feature','Bin / category','Reference proportion','Batch proportion'])


def performance_comparison(meta,performance):
    allowed=REGRESSION_METRICS if meta['task']=='Regression' else CLASSIFICATION_METRICS
    references={'Training (candidate, in-sample)':meta.get('training_metrics',{}),
                'Validation (candidate)':meta.get('validation_metrics',{}),
                'Test (final model)':meta.get('test_metrics',{})}
    if meta.get('evaluation')=='Cross-validation' and meta.get('cv_scores'):
        references['Cross-validation mean (candidate)']={meta['cv_metric']:float(np.mean(meta['cv_scores']))}
    rows=[]
    for partition,scores in references.items():
        for metric in allowed:
            ref=scores.get(metric);batch=performance.get(metric)
            if ref is None or batch is None or not np.isfinite([ref,batch]).all():continue
            delta=batch-ref;lower=metric in ('MAE','RMSE','Log loss')
            rows.append({'Reference set':partition,'Metric':metric,'Reference':float(ref),'Batch':float(batch),
                         'Batch − reference':float(delta),'Preferred':'Lower' if lower else 'Higher',
                         'Change':'Worse' if (delta>0 if lower else delta<0) else 'Better' if delta else 'Unchanged'})
    return pd.DataFrame(rows)


def show_monitoring(result):
    drift=result['drift']
    plot(px.bar(drift.melt(id_vars='Feature',value_vars=['Reference missing','Batch missing'],var_name='Dataset',value_name='Missing fraction'),x='Feature',y='Missing fraction',color='Dataset',barmode='group',title='Missingness: development reference vs new batch'),width='stretch')
    distributions=result.get('distributions',pd.DataFrame())
    if not distributions.empty:
        distances=distributions.assign(distance=lambda df:abs(df['Reference proportion']-df['Batch proportion'])/2).groupby('Feature',sort=False)['distance'].sum().reset_index()
        plot(px.bar(distances,x='Feature',y='distance',title='Distribution distance (total variation, 0–1)'),width='stretch')
        feature=st.selectbox('Inspect drift for feature',list(distributions['Feature'].unique()),key='pred_drift_feature',help='Compare this input’s distribution in the reference data and the prediction batch.')
        subset=distributions[distributions['Feature']==feature].copy()
        if len(subset)>25:
            subset['weight']=subset['Reference proportion']+subset['Batch proportion']
            subset=subset.nlargest(25,'weight');st.caption('Showing the 25 most prevalent categories; distance uses every category.')
        melted=subset.melt(id_vars='Bin / category',value_vars=['Reference proportion','Batch proportion'],var_name='Dataset',value_name='Proportion')
        plot(px.bar(melted,x='Bin / category',y='Proportion',color='Dataset',barmode='group',title=feature+' · distribution comparison'),width='stretch')
        st.caption('Numeric bins are fixed from development-data quantiles; numeric proportions exclude nonfinite and missing values. Category proportions include missingness. These are descriptive distances, not significance tests or evidence of worse predictions.')
    else:st.info('This older bundle has no numeric distribution bins. Mean-shift and missingness diagnostics remain available; re-export the model to include distribution profiles.')
    comparison=result.get('comparison',pd.DataFrame())
    if not comparison.empty:
        st.subheader('Batch performance vs saved evaluation')
        st.caption(f"Batch metrics use {result.get('labeled_n','available')} rows with observed outcomes. Training and validation describe the selected candidate before final refitting; test and batch describe the final model. Cross-validation reports the selection objective only. Differences are descriptive and may reflect sampling or population changes.")
        dataframe(comparison,hide_index=True,width='stretch')
        metric=st.selectbox('Performance metric',list(comparison['Metric'].unique()),key='pred_compare_metric',help='Select a score to compare model performance across datasets.')
        selected=comparison[comparison['Metric']==metric]
        chart=pd.DataFrame([{'Dataset':row['Reference set'],'Score':row['Reference']} for _,row in selected.iterrows()]+[{'Dataset':'New labeled batch','Score':selected.iloc[0]['Batch']}])
        plot(px.bar(chart,x='Dataset',y='Score',title=metric+' · '+selected.iloc[0]['Preferred'].lower()+' is better'),width='stretch')
        st.download_button('Download performance comparison',comparison.to_csv(index=False).encode(),'performance_comparison.csv','text/csv')


def batch_diagnostics(model, meta, frame, result):
    """Optional diagnostics, kept separate from the prediction workflow."""
    from ml_lab.artifacts import drift_report
    from ml_lab.engine import metrics
    from ml_lab.missing import replace_markers
    drift=drift_report(meta,frame)
    performance=None;label_error=None;labeled_n=0
    if meta['target'] in frame:
        labeled=replace_markers(frame.loc[result.index],meta['config'].get('missing_rules',{})).dropna(subset=[meta['target']]).copy()
        if len(labeled)>=5:
            try:
                if meta['task']=='Classification':
                    labeled[meta['target']]=labeled[meta['target']].astype(str)
                    if not set(labeled[meta['target']]).issubset(set(model.classes_)):raise ValueError('Outcome labels contain classes unknown to this model.')
                else:
                    labeled[meta['target']]=pd.to_numeric(labeled[meta['target']],errors='raise')
                    if not np.isfinite(labeled[meta['target']]).all():raise ValueError('Outcome labels must be finite numbers.')
                performance=metrics(model,labeled,labeled[meta['target']],meta['task']);labeled_n=len(labeled)
            except Exception as e:label_error=str(e)
        else:label_error='Fewer than 5 nonmissing outcome labels; performance is not calculated.'
    return {'predictions':result,'drift':drift,'performance':performance,'label_error':label_error,'model':meta['model'],'n':len(frame),
        'labeled_n':labeled_n,'distributions':distribution_report(meta,frame),
        'comparison':performance_comparison(meta,performance or {})}


def show_batch_report(r, download_csv):
    """Render a previously computed monitoring report."""
    st.subheader('Monitoring against development-data reference')
    dataframe(r['drift'],hide_index=True,width='stretch')
    download_csv('Download monitoring report',r['drift'],'monitoring_report.csv')
    st.caption('Review flags are heuristics: numeric mean shift > 0.5 reference SD (any change for constant features), category total variation > 0.2, or missingness increase > 10 percentage points. Small samples can trigger flags. Drift is not proof of worse accuracy.')
    if r['performance']:
        st.write('Performance on rows with observed outcomes');dataframe(pd.DataFrame([r['performance']]), hide_index=True)
    else:st.info('No valid labeled performance estimate for this batch. Input drift alone cannot measure prediction error.')
    show_monitoring(r)
    if r['label_error']:st.warning(r['label_error'])
