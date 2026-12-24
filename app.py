"""Application-independent Cross-sectional ML Lab. Run: streamlit run app.py"""
from pathlib import Path
import os
import copy
import io
import warnings
import uuid
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ml_lab.visuals import BANNER, STYLES, BLUE, BLUES, GOLD
from ml_lab.display import dataframe, plot, summary_html, show_generalization
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from ml_lab.engine import (MODEL_NAMES, read_table, split_study, default_config, validate_config,
                           train_candidate, final_fit, score_table, cv_splits)
from ml_lab.features import FeatureBuilder
from ml_lab.artifacts import manifest, predict_batch
from ml_lab.graph_ui import graph_builder
from ml_lab.feature_ui import feature_editor
from ml_lab.training_ui import training_page, inspection_page
from ml_lab.export_ui import archive_controls
from ml_lab.prediction_ui import single_prediction
from ml_lab.drafts import sync_controls, remember_controls, review_steps, clear_drafts
from ml_lab.progress import WORKFLOW, STAGES, complete, invalidate_from, reset_dataset, inferred_progress, available_stages
from ml_lab.project_ui import repository_page, save_project, save_indicator, sidebar_time
from ml_lab.missing import replace_markers, apply_study_markers
from ml_lab.eda import (numeric_predictors, pair_scatter, rank_class_pairs,
                        compute_embedding, embedding_scatter)

ROOT=Path(__file__).parent
st.set_page_config(page_title='ModelPractice',page_icon=':material/monitoring:',layout='wide')
st.html(STYLES)
st.html(BANNER)

for k,v in {'study':None,'runs':[],'final':None,'config':None,'loaded':None,'batch_result':None,'single_result':None,'study_number':0,'project':None}.items():
    if k not in st.session_state:st.session_state[k]=v
S=st.session_state
if not os.environ.get("ML_LAB_PROJECTS_DIR"):
    st.caption("Projects are temporary and private to this session. Use public or synthetic data only. Download your project ZIP before leaving or refreshing.")
if 'completed_steps' not in S:S.completed_steps=inferred_progress(S)
if '_next_stage' in S:S['stage']=S.pop('_next_stage')
else:S['stage']=S.get('stage',STAGES[0])
if S['stage']=='Projects & repository':S['stage']=STAGES[0]
available=available_stages(S)
if S.stage not in available:S.stage=available[-1]

sync_controls(S,S.stage,save_project)
review=review_steps(S)
progress_before=(tuple(S.completed_steps),review)

def go_stage(i,reason=None):
    if i==2 and 'explore' not in S.completed_steps:
        complete(S,'explore')
        S['_resave_needed']=True
    save_project(reason or 'Moved to '+STAGES[1 if i==0 else i+2])
    S['_next_stage']=STAGES[1 if i==0 else i+2];st.rerun()

def teach(text):
    st.markdown('<div class="callout">'+text+'</div>',unsafe_allow_html=True)

def csv_bytes(df):
    # Neutralize spreadsheet formula execution in text cells when students open exported CSVs.
    out=df.copy()
    for c in out.select_dtypes(include=['object','string']).columns:
        out[c]=out[c].map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v)
    return out.to_csv(index=False).encode('utf-8')

def download_csv(label,df,name):st.download_button(label,csv_bytes(df),name,'text/csv')

def clear_study(study,label):
    S.study=study;S.study['source']=label;S.study.setdefault('study_id',uuid.uuid4().hex);S.study_number+=1;S.runs=[];S.final=None;S.loaded=None;S.batch_result=None;S.single_result=None
    S.config=default_config(study)
    invalidate_from(S,'explore')
    S.pending_edits.pop('split',None)
    complete(S,'split')
    clear_drafts(S,('explore','pipeline','train','inspect','final'))
    S.pop('report_plots',None)
    S.pop('archived_plots',None)
    S.pop('_restored_seal',None)
    S.pop('training_controls',None)
    for k in list(S):
        if k.startswith(('cfg_','run_','compare_','_inspection_','test_','pred_','artifact_','eda_','missing_','graph_','generated_')):del S[k]

with st.sidebar:
    st.image(ROOT / 'static' / 'urochester-simon-white.svg', width=224,
             alt='University of Rochester, Simon Business School', link='https://simon.rochester.edu/')
    st.markdown('### ML Workflow Practice',help='Complete each step to reveal the next one. ✓ means complete. ↻ means review after a change.')
    workflow_labels={label:label+(' ↻' if key in review else ' ✓' if key in S.completed_steps else '') for key,label in WORKFLOW}
    stage=st.radio('Modeling workflow',available,format_func=workflow_labels.__getitem__,key='stage',label_visibility='collapsed',help=None)
    if S.project:
        if any(key in review for key,label in WORKFLOW if label in available):st.caption('↻ Needs review after changes')
        if S.pending_edits:st.caption('Drafts autosave when you switch screens. Confirm changes on each screen to use them.')
        st.caption('Project: '+S.project['name'])
        timestamp_slot=st.empty()
        save_column, icon_column=st.columns([5,1],gap='small',vertical_alignment='center')
        save_help = 'Save the data, settings, drafts, trained models and results so far. '
        if os.environ.get("ML_LAB_PROJECTS_DIR"):
            save_help += 'Reopen this snapshot under Project details → Saved local projects.'
        else:
            save_help += 'Continue in this session as you switch screens. Download the ZIP before refreshing or leaving to resume later.'
        if save_column.button('Save workflow now',width='stretch',help=save_help):
            save_project('Manual workflow snapshot')
        status_slot=icon_column.empty()
        archive_slot=st.empty()
    with st.expander('About the app', icon=':material/info:'):
        st.markdown('**ModelPractice**')
        st.caption('An interactive lab for building, comparing, and interpreting machine learning models.')
        st.markdown('**OMG411 · Supply Chain Analytics**')
        st.markdown('[University of Rochester](https://www.rochester.edu/)  \n[Simon Business School](https://simon.rochester.edu/)')
        st.markdown('**Instructor**  \n[Yaron Shaposhnik](https://yaronshap.github.io/)')
        st.markdown('**Licensing**')
        st.caption('ModelPractice is released under the [MIT License](https://github.com/ymac344/ModelPractice/blob/main/LICENSE). Third-party components retain their own licenses.')
        st.markdown('[Source code](https://github.com/ymac344/ModelPractice) · [Inter font license](https://github.com/ymac344/ModelPractice/blob/main/static/Inter-LICENSE.txt)')

if S.get('_restored_seal'):
    st.info('This study’s final test was already revealed. Its committed workflow was restored to preserve the test lock; earlier snapshots remain in the repository.')

def dataset_page():
    st.header('1 · Select a dataset')
    teach('Choose what you will predict and <b>when</b> the prediction is made. Reserve validation and test rows before exploring feature relationships.')
    sources=['Upload CSV or Excel']
    if S.get('selected_data') is not None or S.get('source_data') is not None:sources.insert(0,'Current project dataset')
    source=st.radio('Data source',sources,horizontal=True,key='data_source',help='Upload a new file or reuse the dataset already selected for this project.')
    df=None;label=source
    if source=='Current project dataset':
        df=S.get('selected_data')
        if df is None:df=S.source_data
        label=S.get('selected_source','Project dataset')
    else:
        uploaded=st.file_uploader('Dataset file',type=['csv','xlsx'],key='source_file',help='UTF-8 comma-separated CSV or the first worksheet of an XLSX workbook. Up to 10,000 rows / 60 columns / 20 MB.')
        st.caption('Upload a table with one observation per row, predictor columns, and a target to learn. At least 40 labeled rows are required; classification supports 2–20 classes.')
        if uploaded:
            try:df=read_table(uploaded.getvalue(),uploaded.name);label=uploaded.name
            except Exception as e:st.error(str(e));return
    if df is None:return
    a,b,c=st.columns(3);a.metric('Rows',f'{len(df):,}');b.metric('Columns',len(df.columns));c.metric('Missing cells',int(df.isna().sum().sum()))
    st.caption('Only the schema is shown here. Exploratory plots and target summaries use training rows after you create the study.')
    dataframe(pd.DataFrame({'Column':df.columns,'Imported type':[str(x) for x in df.dtypes]}),hide_index=True,width='stretch')
    if st.button('Use dataset & configure evaluation',type='primary'):
        previous=S.get('selected_data')
        if previous is None:previous=S.get('source_data')
        if previous is not None and not previous.equals(df):
            if not save_project('Before changing the project dataset'):return
            reset_dataset(S)
        S.selected_data=df.copy();S.selected_source=label
        complete(S,'dataset')
        save_project('Dataset selected')
        S['_next_stage']=STAGES[2];st.rerun()


def move_sort_column(position, offset):
    columns = list(S.split_sort_columns)
    other = position + offset
    columns[position], columns[other] = columns[other], columns[position]
    S.split_sort_columns = columns


def remove_target_from_sort():
    if S.split_target in S.get('split_sort_columns', []):
        S.split_sort_columns = [c for c in S.split_sort_columns if c != S.split_target]


def sequential_controls(columns, target):
    st.markdown('**Sequential order**', help='Training takes the first rows in this order. Validation follows when enabled, and the final test takes the last rows. Cross-validation shuffles the non-test rows into folds.')
    selected = st.multiselect(
        'Sort columns', [c for c in columns if c != target], key='split_sort_columns',
        placeholder='Keep uploaded row order',
        help='Select columns in priority order. Each additional column breaks ties. The target is excluded to avoid using outcomes to choose partitions.',
    )
    if not selected:
        st.caption('Using uploaded row order. For forecasting, choose a date or period first and use increasing order.')
        return []
    st.caption('Sort first by column 1. Use the arrows to change priority. Missing values come last. Exact ties keep their uploaded order.')
    order = []
    for i, name in enumerate(selected):
        with st.container(horizontal=True, vertical_alignment='center', gap='small'):
            st.text(f'{i+1}. {name}')
            direction = st.radio(
                f'Sort direction for {name}', ['Increasing', 'Decreasing'], horizontal=True,
                key=f'split_direction_{columns.index(name)}', label_visibility='collapsed',
                help='Increasing puts smaller or earlier values first. Decreasing puts larger or later values first.',
            )
            if len(selected) > 1:
                st.button('', icon=':material/arrow_upward:', key=f'priority_up_{i}', disabled=i==0,
                          help=f'Move {name} up one priority.', on_click=move_sort_column, args=(i,-1))
                st.button('', icon=':material/arrow_downward:', key=f'priority_down_{i}', disabled=i==len(selected)-1,
                          help=f'Move {name} down one priority.', on_click=move_sort_column, args=(i,1))
        order.append({'column': name, 'ascending': direction == 'Increasing'})
    return order


def split_page():
    df=S.get('selected_data')
    if df is None:df=S.get('source_data')
    if df is None:
        st.info('Select a dataset first.')
        return
    source=S.get('selected_source',(S.study or {}).get('source','Project dataset'))
    label=source
    st.header('2 · Split & evaluation')
    st.caption('Choose how models will be evaluated and tuned. A separate final test is reserved in both approaches.')
    strategy=st.radio('Row split strategy',['Random','Sequential'],horizontal=True,key='split_strategy',help='Random shuffles rows. Sequential splits rows in the order you choose below.')
    cols=list(df.columns)
    sort_order=[]
    if strategy=='Sequential':
        with st.container(border=True):
            sort_order=sequential_controls(cols,S.get('split_target',cols[-1]))
    evaluation=st.radio('Evaluation approach',['Validation set','Cross-validation'],horizontal=True,key='split_evaluation',help='Validation reserves a fixed percentage of rows. Cross-validation divides all non-test rows into shuffled folds and averages their scores.')
    if S.study:st.info('Creating a new study clears active experiments. Prior workflows remain in the project repository. A previously viewed test set is not unseen again.')
    with st.container(border=True):
        target=st.selectbox('Target column',cols,index=len(cols)-1,key='split_target',on_change=remove_target_from_sort,help='Choose the outcome you want the model to predict.')
        task=st.selectbox('Prediction task',['Regression','Classification'],index=0,key='split_task',help='Regression predicts a quantity. Classification predicts a category, including numeric class codes.')
        if evaluation=='Validation set':
            a,b,c=st.columns(3)
        else:
            b,c=st.columns(2)
        val=a.slider('Validation %',10,30,20,5,key='split_val',help='Percentage of rows reserved for comparing models before the final test.') if evaluation=='Validation set' else 0
        test=b.slider('Final test %',10,30,20,5,key='split_test',help='Percentage of rows set aside for one evaluation after model selection.')
        seed=c.number_input('Random seed',0,999999,42,key='split_seed',help='Reuse the same seed and data to reproduce random splits.')
        folds=5;repeats=1
        if evaluation=='Cross-validation':
            a,b=st.columns(2)
            folds=a.selectbox('Cross-validation folds',[3,5,10],index=1,key='split_folds',help='Number of partitions used to evaluate each candidate. More folds require more model fits.')
            repeats=b.selectbox('Cross-validation repeats',[1,2,3],key='split_repeats',help='Repeat the fold assignments with different random splits to check stability.')
            st.caption(f'{100-test}% for cross-validation · {test}% for final testing. Folds are shuffled within the non-test rows. Classification folds preserve class proportions.')
            if strategy=='Sequential':
                st.caption('Only the final test follows the selected order. For time-based validation, choose Validation set.')
        else:
            st.caption(f'{100-val-test}% training · {val}% validation · {test}% final test')
        st.caption('Rows without target labels are excluded. Preprocessing is fitted only within each training partition. In cross-validation mode, all non-test rows form the development sample; there is no separate validation partition.')
        submit=st.button('Create study',type='primary')
    if submit:
        try:
            study=split_study(df,target,task,test/100,val/100,int(seed),
                              evaluation=evaluation,split_strategy=strategy,folds=folds,repeats=repeats,sort_order=sort_order)
            if evaluation=='Cross-validation':cv_splits(study,folds,study['evaluation_repeats'])
            clear_study(study,label);S.source_data=df.copy();go_stage(1,'Study created')
        except (ValueError,TypeError) as error:st.error('Could not create study: '+str(error))


def require_study():
    if S.study is None:st.info('Choose a dataset and create a study in Split & evaluation first.');return False
    return True


def embedding_panel(study):
    st.subheader('Explore a two-dimensional embedding')
    st.caption('PCA, t-SNE and UMAP use numeric predictors only. The target colors the points but is never supplied to the embedding algorithm. All preprocessing uses only the displayed training sample.')
    available=numeric_predictors(study)
    if len(available)<2:
        st.info('Select a dataset with at least two numeric predictors to create an embedding.')
        return
    method=st.selectbox('Embedding method',['PCA','t-SNE','UMAP'],key='eda_embedding_method',help='PCA uses linear projections. t-SNE and UMAP emphasize nearby observations.')
    cap=min(2000,len(study['train']))
    max_rows=st.number_input('Maximum plotted training rows',min_value=4,max_value=cap,value=min(1000,cap),step=1,key='eda_embedding_rows',help='Larger training sets are randomly sampled without using labels. The seed controls sampling and the embedding. The 2,000-row cap keeps nonlinear methods responsive.')
    with st.container(border=True):
        features=st.multiselect('Embedding predictors',available,default=available,key='eda_embedding_features_'+method,help='Choose the numeric columns used to position each point in the plot.')
        a,b=st.columns(2)
        standardize=a.checkbox('Standardize predictors',value=True,key='eda_embedding_scale_'+method,help='Center and scale each predictor after median imputation so differing units do not dominate distances.')
        seed=b.number_input('Embedding random seed',0,999999,int(study['seed']),key='eda_embedding_seed_'+method,help='Fix the starting randomness to reproduce a projection.')
        if method=='PCA':
            a,b=st.columns(2)
            solver=a.selectbox('PCA solver',['full','randomized'],key='eda_pca_solver',help='Choose how principal components are computed. Auto lets the library choose based on the data size.')
            whiten=b.checkbox('Whiten components',value=False,key='eda_pca_whiten',help='Scale the principal components to unit variance. Axes still report variance explained before whitening.')
            params={'svd_solver':solver,'whiten':whiten}
            st.caption('PCA is a linear projection. The axes show the fraction of variance explained by each component.')
        elif method=='t-SNE':
            a,b,c=st.columns(3)
            perplexity=a.number_input('t-SNE perplexity',1.,float(max_rows-1),min(30.,float(max_rows-1)),format='%.3f',key='eda_tsne_perplexity',help='Effective neighborhood size; must be smaller than the plotted sample.')
            rate=b.number_input('t-SNE learning rate (0 = auto)',0.,10000.,0.,format='%.3f',key='eda_tsne_rate',help='Controls how far points move at each optimization step. Zero selects an automatic rate.')
            iterations=c.number_input('t-SNE iterations',250,5000,1000,250,key='eda_tsne_iterations',help='Maximum optimization steps. Larger values can improve convergence but take longer.')
            a,b,c=st.columns(3)
            exaggeration=a.number_input('t-SNE early exaggeration',1.,50.,12.,format='%.3f',key='eda_tsne_exaggeration',help='Controls how strongly groups of points separate early in optimization.')
            initialization=b.selectbox('t-SNE initialization',['pca','random'],key='eda_tsne_init',help='Choose the starting arrangement of points before optimization.')
            metric=c.selectbox('t-SNE distance metric',['euclidean','manhattan','cosine'],key='eda_tsne_metric',help='Choose how distances between observations are measured in the input space.')
            params={'perplexity':perplexity,'learning_rate':'auto' if rate==0 else rate,'max_iter':int(iterations),'early_exaggeration':exaggeration,'init':initialization,'metric':metric}
        else:
            a,b,c=st.columns(3)
            neighbors=a.number_input('UMAP neighbors',2,int(max_rows-1),min(15,int(max_rows-1)),key='eda_umap_neighbors',help='Small neighborhoods emphasize local structure; larger neighborhoods include broader structure.')
            distance=b.slider('UMAP minimum distance',0.,1.,.1,.05,format='%.3f',key='eda_umap_distance',help='Smaller values allow tighter groups of points.')
            spread=c.number_input('UMAP spread',.1,10.,1.,.1,format='%.3f',key='eda_umap_spread',help='Controls the overall scale of the embedded points relative to minimum distance.')
            a,b,c=st.columns(3)
            metric=a.selectbox('UMAP distance metric',['euclidean','manhattan','cosine'],key='eda_umap_metric',help='Choose how UMAP determines which observations are nearest to each other.')
            epochs=b.number_input('UMAP epochs (0 = auto)',0,2000,0,50,key='eda_umap_epochs',help='Number of optimization passes. Zero lets UMAP choose.')
            rate=c.number_input('UMAP learning rate',.01,100.,1.,.1,format='%.3f',key='eda_umap_rate',help='Controls the initial size of each update to point positions.')
            params={'n_neighbors':int(neighbors),'min_dist':distance,'spread':spread,'metric':metric,'n_epochs':int(epochs) or None,'learning_rate':rate}
        submit=st.button('Compute embedding',type='primary')
    settings={'standardize':standardize,'seed':int(seed),'max_rows':int(max_rows),'parameters':params}
    signature={'features':features,'method':method,'settings':settings}
    if submit:
        try:
            with st.spinner(f'Computing {method} on training rows…'):
                result=compute_embedding(study,features,method,settings)
            if 'eda_embeddings' not in S:S.eda_embeddings={}
            S.eda_embeddings[method]={'signature':signature,'result':result}
            save_project(method+' embedding computed')
        except Exception as e:
            if 'eda_embeddings' in S:S.eda_embeddings.pop(method,None)
            st.error('Could not compute embedding: '+str(e))
    saved=S.get('eda_embeddings',{}).get(method)
    if saved:
        if saved['signature']!=signature:
            st.info('Settings changed. Compute the embedding again to update the plot.')
        else:
            result=saved['result']
            plot(embedding_scatter(study,method,result),width='stretch',key='eda_embedding_plot_'+method)
            st.caption(f"Showing {len(result['points']):,} of {len(study['train']):,} training rows; {len(result['features'])} predictors; {result['imputed_cells']} missing/nonfinite cells filled with sample medians. Hover to see row IDs.")
            if result['dropped']:st.caption('Constant or all-missing predictors omitted: '+', '.join(result['dropped']))
            for warning in result['warnings']:st.warning(warning)
            download_csv('Download embedding coordinates',result['points'],method.lower().replace('-','')+'_embedding.csv')
    st.caption('These are exploratory views, not model performance estimates. t-SNE and UMAP axes have no original units; apparent clusters and distances can change with settings and seed. A separated plot does not establish out-of-sample accuracy. Embeddings do not change your prediction pipeline.')


def missing_values_panel(study):
    locked=S.final is not None
    rules=study.get('missing_rules',{'all':[],'columns':{}})
    with st.expander('Custom missing-value markers'):
        st.caption('Treat values such as -999, unknown, or ? as missing. Enter one marker per line. Text matching is case-sensitive and ignores surrounding whitespace; numeric columns also match equivalent numbers (for example -999 and -999.0). Global and column-specific rules are combined.')
        scope=st.selectbox('Apply markers to',[None]+list(study['data'].columns),format_func=lambda c:'All columns' if c is None else c,key='missing_scope',disabled=locked,help='Apply these missing-value codes to one column or across the dataset.')
        current=rules.get('all',[]) if scope is None else rules.get('columns',{}).get(scope,[])
        with st.container(border=True):
            text=st.text_area('Missing-value markers (one per line)',value='\n'.join(current),key='missing_editor_'+repr(scope),placeholder='-999\nunknown\n?',disabled=locked,help='Enter one value per line to treat as missing, such as -999. Clear the field to remove these rules.')
            st.caption('Applying changes clears experiments, loaded models, and cached EDA results. Existing partition membership is preserved. Rows whose target becomes missing are removed. Clear this field and apply to remove the rules for this scope.')
            submit=st.button('Apply missing-value markers',disabled=locked)
        if locked:st.info('Missing-value rules are frozen after final test evaluation. Create a new study to change them.')
        proposed=copy.deepcopy(rules)
        markers=list(dict.fromkeys(line.strip() for line in text.splitlines() if line.strip()))
        if scope is None:proposed['all']=markers
        else:
            proposed.setdefault('columns',{})
            if markers:proposed['columns'][scope]=markers
            else:proposed['columns'].pop(scope,None)
        original=study.get('missing_original_data',study['data'])
        train_ids=study.get('missing_original_splits',{'train':study['train']})['train']
        preview=original.iloc[train_ids]
        replaced=replace_markers(preview,proposed)
        counts=(replaced.isna() & preview.notna()).sum()
        st.caption('Preview: matching cells in the original training partition only.')
        dataframe(counts[counts>0].rename_axis('Column').reset_index(name='Cells marked missing'),hide_index=True,width='stretch')
        if submit:
            try:
                updated=apply_study_markers(study,proposed)
                S.study=updated
                S.config={**S.config,'missing_rules':updated['missing_rules']}
                S.runs=[];S.final=None;S.loaded=None;S.batch_result=None;S.single_result=None
                for key in list(S):
                    if key.startswith(('eda_','cfg_','run_','compare_','_inspection_','test_','pred_','artifact_','graph_preview','graph_schemas','generated_')):del S[key]
                clear_drafts(S,('explore','pipeline','train','inspect','final'))
                S.pop('training_controls',None)
                S.pop('report_plots',None)
                S.pop('archived_plots',None)
                invalidate_from(S,'explore')
                save_project('Missing-value markers applied')
                st.rerun()
            except ValueError as e:st.error('Could not apply missing-value markers: '+str(e))
        active=[{'Scope':'All columns','Markers':', '.join(rules.get('all',[]))}] if rules.get('all') else []
        active += [{'Scope':c,'Markers':', '.join(values)} for c,values in rules.get('columns',{}).items()]
        if active:
            st.write('Applied rules')
            dataframe(pd.DataFrame(active),hide_index=True,width='stretch')


def explore_page():
    if not require_study():return
    study=S.study;df=study['data'].iloc[study['train']];target=study['target']
    st.header('3 · Explore the training sample')
    teach('EDA uses <b>training rows only</b>. Investigate missingness, unusual values and relationships; decide which predictors are available at prediction time.')
    a,b,c=st.columns(3)
    for col,name in zip([a,b,c],['train','val','test']):col.metric({'train':'Training rows','val':'Validation rows','test':'Sealed test rows'}[name],len(study[name]))
    st.caption(f"Removed {study['dropped_target']} rows with missing labels and {study['duplicates_removed']} exact duplicates. Seed {study['seed']}; study {study['fingerprint']}.")
    if study['group']:
        st.caption('Entity groups are disjoint across all partitions: '+study['group'])
    tabs=st.tabs(['Summary statistics','Single variables','Pairs of variables','Dimensionality reduction'])
    with tabs[0]:
        st.subheader('Summary statistics (training data only)')
        st.html(summary_html(df))
        st.subheader('Data quality')
        missing_values_panel(study)
        quality=pd.DataFrame({'Column':df.columns,'Type':df.dtypes.astype(str).values,'Missing':df.isna().sum().values,
                              'Missing %':(100*df.isna().mean()).values,'Distinct':df.nunique().values})
        dataframe(quality,hide_index=True,width='stretch')
        with st.expander('Preview training rows'):
            dataframe(df.head(100),width='stretch',hide_index=True)
    with tabs[1]:
        st.subheader('Variable distributions')
        feature=st.selectbox('Variable',df.columns,key='eda_distribution',help='Choose a training column to inspect its distribution.')
        if pd.api.types.is_numeric_dtype(df[feature]):
            plot(px.histogram(df,x=feature,nbins=30,color_discrete_sequence=[BLUE]),width='stretch')
            plot(px.box(df,y=feature,color_discrete_sequence=[BLUE]),width='stretch')
        else:
            counts=df[feature].fillna('(missing)').astype(str).value_counts().head(25).rename_axis('Value').reset_index(name='Rows')
            plot(px.bar(counts,x='Value',y='Rows',color_discrete_sequence=[BLUE]),width='stretch')
    with tabs[2]:
        predictors=numeric_predictors(study)
        if study['task']=='Classification':
            st.subheader('Average feature values by class')
            if predictors:
                values=df[[target]+predictors].copy()
                values[predictors]=values[predictors].replace([np.inf,-np.inf],np.nan)
                averages=values.groupby(target,observed=True,sort=True)[predictors].mean().T
                averages.index.name='Feature'
                dataframe(averages,width='stretch',key='eda_class_averages')
                st.caption('Training rows only. Rows are numeric features; columns are target classes. Missing and nonfinite values are excluded separately for each feature. A blank cell means no valid values are available. Categorical features are excluded.')
            else:st.info('Class averages require at least one numeric predictor.')
        st.subheader('Feature pairs colored by target')
        if len(predictors)>=2:
            a,b=st.columns(2)
            x=a.selectbox('X feature',predictors,key='eda_pair_x',help='Choose the predictor shown on the horizontal axis.')
            y=b.selectbox('Y feature',[c for c in predictors if c!=x],key='eda_pair_y',help='Choose a second predictor for the vertical axis.')
            fig,dropped=pair_scatter(study,x,y)
            plot(fig,width='stretch',key='eda_pair_manual')
            st.caption(f"Training rows only. Color shows {target}. {dropped} rows omitted because either feature is missing or nonfinite.")
            if study['task']=='Classification':
                with st.expander('Find pairs with stronger class separation'):
                    st.caption('Ranks all numeric predictor pairs by class-balanced separation of class centers relative to within-class spread, after standardizing both axes. Higher scores indicate stronger separation of centers, not predictive accuracy. Nonlinear separation may be missed. Only training rows are used; the target is excluded.')
                    if st.button('Suggest feature pairs',key='eda_rank_button'):
                        with st.spinner('Comparing feature pairs on training rows…'):
                            S.eda_pair_ranking=rank_class_pairs(study)
                        save_project('Feature pairs ranked')
                    if 'eda_pair_ranking' in S:
                        ranking=S.eda_pair_ranking
                        if ranking.empty:
                            st.info('No eligible pairs. Each pair needs two varying numeric features and at least two complete rows from every class.')
                        else:
                            top=ranking.head(5)
                            dataframe(top,hide_index=True,width='stretch')
                            selected=st.selectbox('Suggested pair',list(range(len(top))),format_func=lambda i:f"{top.iloc[i]['X']} × {top.iloc[i]['Y']} · score {top.iloc[i]['Separation score']:.3f}",key='eda_suggested_pair',help='View a pair ranked by how far apart the classes are relative to their spread.')
                            row=top.iloc[selected]
                            fig,dropped=pair_scatter(study,row['X'],row['Y'])
                            plot(fig,width='stretch',key='eda_pair_suggested')
                            st.caption(f'{dropped} training rows omitted for missing or nonfinite feature values. Pairs can use different rows; review Rows used when comparing scores.')
        else:
            st.info('Feature-pair scatter plots need at least two numeric predictors, excluding the target.')
        nums=list(df.select_dtypes(include='number').columns)
        if len(nums)>=2:
            with st.expander('Numeric correlation matrix'):
                plot(px.imshow(df[nums].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r'),width='stretch')
        categories=[c for c in df if df[c].nunique()<=25 and c!=target]
        if categories:
            c=st.selectbox('Compare target by category',categories,key='eda_category',help='Choose a grouping column to compare the outcome across categories.')
            if study['task']=='Regression':plot(px.box(df,x=c,y=target,color_discrete_sequence=[BLUE]),width='stretch')
            else:dataframe(pd.crosstab(df[c],df[target],normalize='index'),width='stretch')
        st.caption('Association is not causation. A powerful predictor measured after the outcome is leakage, not a useful prediction-time signal.')
    with tabs[3]:
        embedding_panel(study)
    if st.button('Continue to preprocessing',type='primary'):go_stage(2)


def pipeline_diagram(cfg):
    labels=['Selected inputs','Explicit feature steps',
            'Numeric: '+('unchanged' if cfg['imputation']=='None' and cfg['scaling']=='None' else 'configured preprocessing'),
            'Categorical: '+('unchanged' if cfg['categorical_imputation']=='None' and cfg.get('encoding','One-hot')=='None' else 'configured preprocessing'),'Estimator','Predictions']
    xs=[0,.22,.48,.48,.75,1];ys=[.5,.5,.76,.24,.5,.5]
    fig=go.Figure()
    for a,b in [(0,1),(1,2),(1,3),(2,4),(3,4),(4,5)]:
        fig.add_trace(go.Scatter(x=[xs[a],xs[b]],y=[ys[a],ys[b]],mode='lines',line={'color':'#66a2ff','width':2},hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=xs,y=ys,mode='markers+text',marker={'size':18,'color':BLUE},text=[x.replace(' / ',' /<br>') for x in labels],textposition='top center',hoverinfo='text'))
    fig.update_layout(height=260,showlegend=False,margin=dict(l=50,r=50,t=40,b=20),xaxis=dict(visible=False,range=[-.1,1.12]),yaxis=dict(visible=False,range=[0,1.1]),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    plot(fig,width='stretch')
    st.caption('The complete pipeline is refitted inside every CV fold. No validation/test statistics are used to learn imputation, clipping, scaling or categories.')


def pipeline_page():
    if not require_study():return
    study=S.study;cfg=S.config;locked=S.final is not None
    st.header('4 · Preprocessing')
    teach('Keep the raw inputs and transformations together so the same steps run during validation and prediction. Apply changes before training a new experiment; earlier runs retain their own configurations.')
    if locked:st.info('The final test has been revealed. This study is frozen; use its model for predictions or create a new study for further exploration.')
    mode=st.radio('Pipeline builder',['By feature','Quick settings','Graph builder'],horizontal=True,key='cfg_builder_mode',help='Configure individual features, apply shared settings, or build a graph of connected operations.')
    if mode=='By feature':
        feature_editor(study,save_project,go_stage)
        return
    st.caption('New pipelines leave predictor values unchanged. Add imputation or encoding explicitly if your estimator requires complete numeric inputs.')
    if mode=='Graph builder':
        graph_builder(study,save_project,validate_config)
        if st.button('Continue to model training',type='primary',disabled='pipeline' not in S.completed_steps):go_stage(3)
        return
    if cfg.get('graph') is not None or 'feature_rules' in cfg:st.info('The current pipeline stays active until you apply Quick settings.')
    options=[c for c in study['data'] if c not in [study['target'],study['group']]]
    a,b=st.columns(2)
    numeric=a.multiselect('Numeric predictors',options,default=cfg['numeric'],key='cfg_numeric',disabled=locked,help='Choose measurements to process as numbers. Exclude identifiers and information unavailable at prediction time.')
    categorical=b.multiselect('Categorical predictors',options,default=cfg['categorical'],key='cfg_categorical',disabled=locked,help='Choose columns whose values identify groups or labels.')
    st.caption('Choose only inputs available when making a prediction. Exclude identifiers, other outcomes, and columns that reveal the target. Column types are initial suggestions; adjust them for your data.')
    with st.container(border=True):
        a,b,c=st.columns(3)
        imputation=a.selectbox('Numeric missing values',['None','median','mean','constant'],index=['None','median','mean','constant'].index(cfg['imputation']),key='cfg_quick_imputation',disabled=locked,help='Fill missing numbers with a training statistic or zero. None keeps gaps.')
        catimp=b.selectbox('Categorical missing values',['None','most_frequent','constant'],index=['None','most_frequent','constant'].index(cfg['categorical_imputation']),key='cfg_quick_catimp',disabled=locked,help='Replace gaps with the most frequent category or a separate missing label.')
        scaling=c.selectbox('Scaling',['None','Standard','Min–max'],index=['None','Standard','Min–max'].index(cfg['scaling']),key='cfg_quick_scaling',disabled=locked,help='Standard centers at zero with unit variance. Min–max maps the fitted range to zero through one.')
        encoding=st.selectbox('Categorical encoding',['None','One-hot'],index=['None','One-hot'].index(cfg.get('encoding','One-hot')),key='cfg_quick_encoding',disabled=locked,help='One-hot creates a binary column for each category. Most models require numeric input.')
        convert=st.checkbox('Convert predictor types and normalize invalid values',value=cfg.get('convert_types',True),key='cfg_quick_convert',disabled=locked,help='Convert numeric text into numbers and treat invalid or infinite values as missing.')
        st.caption('None leaves that step unchanged. Constant means numeric zero / categorical “(missing)”. Standard scaling centers and scales; min–max maps the training range to [0,1].')
        a,b=st.columns(2)
        logs=a.multiselect('Signed log transforms',numeric,default=[c for c in cfg['logs'] if c in numeric],key='cfg_quick_logs',disabled=locked,help='Add a compressed copy of each selected number while preserving its sign.')
        squares=b.multiselect('Squared features',numeric,default=[c for c in cfg['squares'] if c in numeric],key='cfg_quick_squares',disabled=locked,help='Add the square of each selected number to capture curved relationships.')
        pairs=[(a,b) for i,a in enumerate(numeric) for b in numeric[i+1:]]
        products=st.multiselect('Pairwise products (max 6)',pairs,default=[tuple(x) for x in cfg['interactions'] if tuple(x) in pairs],format_func=lambda x:f'{x[0]} × {x[1]}',max_selections=6,key='cfg_quick_products',disabled=locked,help='Add the product of two columns to capture an interaction.')
        ratios=[(a,b) for a in numeric for b in numeric if a!=b]
        ratio=st.multiselect('Ratios (max 4)',ratios,default=[tuple(x) for x in cfg['ratios'] if tuple(x) in ratios],format_func=lambda x:f'{x[0]} ÷ {x[1]}',max_selections=4,key='cfg_quick_ratio',disabled=locked,help='Divide the first column by the second. A zero denominator produces a missing value.')
        st.caption('Signed log = sign(x) × log(1 + |x|). Original features are retained. Division by zero becomes missing and is imputed inside the pipeline.')
        clip=st.select_slider('Clip numeric tails using training quantiles',options=[0.,.01,.025,.05],value=cfg['clip'],format_func=lambda x:'Off' if not x else f'{100*x:g}% in each tail',key='cfg_quick_clip',disabled=locked,help='Limit extremes using lower and upper percentiles learned from training rows.')
        indicator=st.checkbox('Add numeric missingness indicators',value=cfg['indicator'],key='cfg_quick_indicator',disabled=locked,help='Add binary columns identifying inputs that were missing before imputation.')
        submit=st.button('Apply pipeline',type='primary',disabled=locked)
    if submit:
        proposed=dict(encoding=encoding,convert_types=convert,missing_rules=study.get('missing_rules',{}),numeric=numeric,categorical=categorical,logs=logs,squares=squares,interactions=products,ratios=ratio,clip=clip,imputation=imputation,scaling=scaling,indicator=indicator,categorical_imputation=catimp)
        try:
            validate_config(study,proposed)
            if proposed!=S.config:invalidate_from(S,'train')
            S.config=proposed
            S.pending_edits.pop('pipeline',None)
            complete(S,'pipeline')
            save_project('Quick pipeline applied')
            st.success('Pipeline applied. Train a new run to evaluate this configuration.')
        except ValueError as e:st.error(str(e))
    cfg=S.config
    pipeline_diagram(cfg)
    with st.expander('Applied configuration and training-only feature preview'):
        st.json(cfg)
        try:
            train=study['data'].iloc[study['train']]
            fb=FeatureBuilder(convert_types=cfg.get('convert_types',True),missing_rules=cfg.get('missing_rules'),**{k:cfg[k] for k in ['numeric','categorical','logs','squares','interactions','ratios','clip']}).fit(train)
            dataframe(fb.transform(train).head(12),hide_index=True,width='stretch')
            st.caption('This preview shows feature engineering before imputation/encoding. Training runs fit a new pipeline inside each fold.')
            coercions={c:int((train[c].notna() & pd.to_numeric(train[c],errors='coerce').isna()).sum()) for c in cfg['numeric']}
            if any(coercions.values()):st.warning('Numeric conversion creates missing values: '+str({k:v for k,v in coercions.items() if v}))
            high=[c for c in cfg['categorical'] if train[c].nunique()>25]
            if high:st.warning('High-cardinality columns (consider excluding identifiers): '+', '.join(high)+'. One-hot encoding groups infrequent levels with a 25-category cap.')
        except ValueError as e:st.error(str(e))
    if st.button('Continue to model training',type='primary',disabled='pipeline' not in S.completed_steps):go_stage(3)


def plot_diagnostics(model,frame,target,task,*,extended=False,predictions=None):
    pred=model.predict(frame) if predictions is None else predictions
    if task=='Regression':
        vals=pd.DataFrame({'Actual':frame[target].to_numpy(),'Predicted':pred});vals['Residual']=vals.Actual-vals.Predicted
        a,b=st.columns(2)
        a.markdown('**Actual vs. predicted**',help='Points near the diagonal are accurate. Points above it are overpredictions, and points below it are underpredictions.')
        b.markdown('**Residuals**',help='Actual minus predicted. Curves suggest missed patterns. A widening spread means errors grow with predictions.')
        fig=px.scatter(vals,x='Actual',y='Predicted',opacity=.6,color_discrete_sequence=[BLUE])
        lo=min(vals.Actual.min(),vals.Predicted.min());hi=max(vals.Actual.max(),vals.Predicted.max())
        fig.add_shape(type='line',x0=lo,x1=hi,y0=lo,y1=hi,line=dict(dash='dash',color=GOLD))
        plot(fig,container=a,width='stretch',alt='Actual and predicted outcomes compared with perfect agreement.')
        residuals=px.scatter(vals,x='Predicted',y='Residual',opacity=.6,color_discrete_sequence=[BLUE])
        residuals.add_hline(y=0,line_dash='dash',line_color=GOLD)
        plot(residuals,container=b,width='stretch',alt='Prediction errors across fitted values, centered on a zero reference line.')
        if extended:
            a,b=st.columns(2)
            a.markdown('**Actual vs. residuals**',help='Positive errors mean underprediction. Look for extreme outcomes where the model consistently misses high or low.')
            b.markdown('**Residual distribution**',help='A narrow peak near zero indicates small errors. Long tails reveal unusually large misses.')
            actual=px.scatter(vals,x='Actual',y='Residual',opacity=.6,color_discrete_sequence=[BLUE])
            actual.add_hline(y=0,line_dash='dash',line_color=GOLD)
            plot(actual,container=a,alt='Residuals by observed outcome. Positive values indicate underprediction.')
            hist=px.histogram(vals,x='Residual',nbins=30,color_discrete_sequence=[BLUE])
            hist.add_vline(x=0,line_dash='dash',line_color=GOLD)
            plot(hist,container=b,alt='Frequency of prediction errors around zero.')
    else:
        classes=list(model.classes_)
        cm=confusion_matrix(frame[target],pred,labels=classes)
        st.markdown('**Confusion matrix**',help='Rows show actual classes and columns show predictions. Large counts off the diagonal reveal commonly confused classes.')
        plot(px.imshow(cm,x=classes,y=classes,text_auto=True,labels={'x':'Predicted','y':'Actual','color':'Rows'},color_continuous_scale=BLUES),width='stretch')
        st.caption('Accuracy measures all correct labels; balanced accuracy averages recall across classes. Macro F1 averages class-level F1 scores equally.')
        if len(classes)==2:
            if extended and frame[target].nunique()==2:
                from sklearn.metrics import roc_curve, precision_recall_curve
                from ml_lab.inspection import response
                scores=response(model,frame,1)
                truth=frame[target].to_numpy()==classes[1]
                fpr,tpr,_=roc_curve(truth,scores)
                precision,recall,_=precision_recall_curve(truth,scores)
                a,b=st.columns(2)
                a.markdown('**ROC curve**',help='Compare the true positive and false positive rates across thresholds. Closer to the upper left is better.')
                b.markdown('**Precision–recall curve**',help='See how many positive predictions are correct as more positives are detected. The dashed line shows the positive class share.')
                roc=px.line(x=fpr,y=tpr,labels={'x':'False positive rate','y':'True positive rate'},color_discrete_sequence=[BLUE])
                roc.add_shape(type='line',x0=0,x1=1,y0=0,y1=1,line=dict(dash='dash',color=GOLD))
                pr=px.line(x=recall,y=precision,labels={'x':'Recall','y':'Precision'},color_discrete_sequence=[BLUE])
                pr.add_hline(y=truth.mean(),line_dash='dash',line_color=GOLD)
                plot(roc,container=a,alt=f'True and false positive rates for {classes[1]} across thresholds.')
                plot(pr,container=b,alt=f'Precision and recall for {classes[1]} across thresholds.')
            st.caption(f'ROC AUC treats {classes[1]!r} as the positive class and uses predicted probabilities, or decision scores when probabilities are unavailable. Log loss is shown only for models with predicted probabilities.')


def train_page():
    if not require_study():return
    training_page(S.study,save_project,go_stage)


def inspect_page():
    if require_study():inspection_page(S.study,go_stage,plot_diagnostics)


def final_page():
    if not require_study():return
    study=S.study
    st.header('7 · Commit one model, reveal one test')
    teach('Choose using the configured validation or cross-validation evidence. The selected pipeline will be refitted on all development rows, then evaluated on the untouched test rows. This closes model selection for the study.')
    if not S.runs:st.info('Train at least one candidate first.');return
    if S.final is None:
        choice=st.selectbox('Selected experiment',[r['id'] for r in S.runs],format_func={r['id']:f"{r['id']} · {r['name']} · {r['label']}" for r in S.runs}.__getitem__,key='test_choice',help='Choose the experiment to refit on all development rows for the final test.')
        selected=next(r for r in S.runs if r['id']==choice)
        show_generalization(selected)
        reasoning=st.text_area('Why this model? (optional)',key='test_reason',help='Record the evidence and tradeoffs behind your selection before seeing the held-out scores.')
        confirm=st.checkbox('I have finished model selection and understand this study will be frozen.',key='test_confirm',help='Confirm that the final evaluation will freeze this study and end model selection.')
        if st.button('Lock model & evaluate final test',type='primary',disabled=not confirm):
            try:
                with st.spinner('Refitting selected pipeline and evaluating the final test…'):
                    result=final_fit(study,selected);result['reasoning']=reasoning;S.final=result;S.loaded=None;S.batch_result=None;S.single_result=None
                    clear_drafts(S,('explore','pipeline','train','final'))
                    invalidate_from(S,'predict')
                    complete(S,'pipeline','train','inspect','final')
                    save_project('Final test evaluated — study frozen')
                st.rerun()
            except Exception as e:st.error(str(e))
        return
    final=S.final
    st.success(f"Study frozen · {final['candidate']['id']} · {final['candidate']['name']}")
    if final['reasoning'].strip():st.write(final['reasoning'])
    show_generalization(final['candidate'],final)
    test_ids=final.get('test_ids',study['test'])
    test=study['data'].iloc[test_ids]
    if len(test_ids)!=len(study['test']):
        st.caption(f"Scored {len(test_ids)} of {len(study['test'])} test rows after missing-value exclusions.")
    S['_plot_run']=final['candidate']['id']
    plot_diagnostics(final['pipeline'],test,study['target'],study['task'],predictions=final['predictions'])
    predictions=pd.DataFrame({'row_id':test_ids,'actual':test[study['target']].to_numpy(),'prediction':final['predictions']})
    download_csv('Download final test predictions',predictions,'final_test_predictions.csv')
    if st.button('Continue to prediction',type='primary'):go_stage(6)


def active_model():
    if S.loaded:return S.loaded
    if S.final:return S.final['pipeline'],manifest(S.study,S.final,include_profile=False)
    return None


def prediction_page():
    st.header('8 · Predict')
    teach('Use the final model to predict one observation or upload a batch. Enter values in the original units. The saved pipeline handles preprocessing.')
    active=active_model()
    if active is None:st.info('Complete final test evaluation, or open a saved project with a finalized model, to predict on new data.');return
    model,meta=active
    st.caption(f"Active model: {meta['model']} · Target: {meta['target']} · Fitted on {meta['fit_partition']}")
    with st.expander('Required input schema'):
        schema = []
        for column in meta['features']:
            rule = meta['config'].get('feature_rules', {}).get(column, {})
            kind = 'numeric' if column in meta['config']['numeric'] else 'categorical'
            if 'date_parts' in rule:
                kind = 'date'
            if rule.get('kind') == 'Binary':
                kind = f"binary (0 = {rule['levels'][0]}, 1 = {rule['levels'][1]})"
            schema.append({'Column': column, 'Type': kind})
        dataframe(pd.DataFrame(schema),hide_index=True)
    if S.study:
        one,batch=st.tabs(['Single observation','Batch prediction'],key='pred_tabs')
        with one:single_prediction(S.study,model,meta,save_project)
        with batch:batch_prediction(model,meta)
    else:batch_prediction(model,meta)


def batch_prediction(model,meta):
    frame=None
    file=st.file_uploader('Prediction file',type=['csv','xlsx'],key='pred_upload',help='Upload raw predictors with the same column names as training. The target is optional.')
    st.caption('Upload a CSV or Excel file with the required input columns, run predictions, and download the results as CSV.')
    if file:
        try:frame=read_table(file.getvalue(),file.name)
        except Exception as e:st.error(str(e))
    template=pd.DataFrame(columns=meta['features'])
    download_csv('Download input-column template',template,'prediction_template.csv')
    if frame is not None:
        dataframe(frame.head(15),hide_index=True,width='stretch')
        if st.button('Run batch prediction',type='primary'):
            try:
                result=predict_batch(model,meta,frame)
                if result.empty:raise ValueError('Every row was excluded by the missing-value rules.')
                S.batch_result={'predictions':result,'model':meta['model'],'n':len(frame)}
                complete(S,'predict')
                save_project('Batch prediction completed')
            except Exception as e:st.error(str(e))
    if S.batch_result:
        r=S.batch_result
        st.subheader(f"Last completed batch · {r['n']} rows · {r['model']}")
        if len(r['predictions']) < r['n']:
            st.info(f"{r['n']-len(r['predictions'])} rows excluded from prediction.")
        dataframe(r['predictions'].head(100),hide_index=True,width='stretch')
        download_csv('Download batch predictions',r['predictions'],'batch_predictions.csv')


pages=[repository_page,dataset_page,split_page,explore_page,pipeline_page,train_page,inspect_page,final_page,prediction_page]
try:
    current=STAGES.index(stage)
    for key,label in WORKFLOW[:current]:
        if key in S.pending_edits:
            st.warning(f'{label} has saved draft changes. This screen still uses the last confirmed settings.')
            break
    pages[current]()
    remember_controls(S,stage)
    if (tuple(S.completed_steps),review_steps(S))!=progress_before:
        S['_next_stage']=stage;st.rerun()
except Exception as e:
    st.error(f'The step could not be completed: {e}')
    st.caption('Your existing study is retained. Check input types and settings before retrying.')

# Build the backup after the current screen has recorded its settings and plots.
if S.project:
    with status_slot.container():
        save_indicator(S)
    with timestamp_slot.container():
        if S.get('project_last_save'):st.caption('Last saved: '+sidebar_time(S.project_last_save))
        if S.get('project_save_error'):st.warning('Unsaved changes: '+S.project_save_error)
    with archive_slot.container():
        archive_controls()
