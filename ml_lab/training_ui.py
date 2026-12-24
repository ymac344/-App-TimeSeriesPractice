"""Independent model cards and protocol-aware grid/randomized searches."""
import json
from html import escape
import numpy as np
from ml_lab.feature_steps import filtered_study, lag_requests
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import __version__ as sklearn_version
from ml_lab.display import dataframe, plot
from sklearn.inspection import permutation_importance
from ml_lab.engine import MODEL_NAMES, make_pipeline, score_table, cv_splits
from ml_lab.search import parameter_options, parameter_specs, train_search
from ml_lab.progress import complete, invalidate_from


def network_controls(locked):
    st.markdown('**Fully connected network**')
    count=int(st.number_input('Number of hidden layers',min_value=1,max_value=8,value=1,step=1,key='run_nn_layers',disabled=locked,help='How many successive layers process the inputs before the output layer.'))
    units=[]
    for i in range(count):
        units.append(int(st.number_input(f'Units in hidden layer {i+1}',min_value=1,max_value=512,value=100 if i==0 else 50,step=1,key=f'run_nn_units_{i}',disabled=locked,help='Number of neurons in this layer. More units increase capacity and training cost.')))
    activation=st.selectbox('Hidden-layer activation',['relu','tanh','logistic','identity'],key='run_nn_activation',disabled=locked,
                            format_func={'relu':'ReLU','tanh':'Tanh','logistic':'Sigmoid','identity':'Linear (identity)'}.get,help='Choose the function each hidden neuron applies to its weighted inputs.')
    rate=float(st.number_input('Initial learning rate',min_value=0.00000001,max_value=1.0,value=0.001,step=0.0001,format='%.8f',key='run_nn_rate',disabled=locked,help='Starting step size for updating network weights. Smaller values learn more gradually.'))
    st.caption('Input features → '+' → '.join(str(n) for n in units)+' → prediction output. Each hidden layer is fully connected and uses the selected activation. Training uses the Adam optimizer; the output layer follows the prediction task.')
    st.caption('These controls set the network used for training. Select architecture, activation, or learning rate below only if you want the search to override them with candidate values.')
    return {'hidden_layer_sizes':tuple(units),'activation':activation,'learning_rate_init':rate}


BENCHMARKS = {
    'mean': ('Mean', 'Predict the average training outcome for every row.'),
    'median': ('Median', 'Predict the middle training outcome. Extreme values have less influence.'),
    'prior': ('Class frequencies', 'Predict the most common class and use training frequencies as probabilities.'),
    'most_frequent': ('Most frequent class', 'Always predict the most common class with 100% probability.'),
    'stratified': ('Stratified random', 'Draw a class at random using the training class frequencies.'),
}


def action_with_help(label, explanation, *, download=None, **kwargs):
    with st.container(horizontal=True, vertical_alignment='center', gap='small'):
        if download is None:
            clicked = st.button(label, **kwargs)
        else:
            clicked = st.download_button(label, download, **kwargs)
        hint = escape(explanation)
        st.html(f'<span title="{hint}" aria-label="{hint}" style="cursor:help;border:1px solid currentColor;border-radius:50%;padding:0 .3em;font-size:.85rem">?</span>', width='content')
    return clicked


def comparison_scores(runs):
    scores = score_table(runs)
    scores.insert(2, 'Experiment', [run['label'] for run in runs])
    metric = runs[0]['cv_metric']
    if all(len(run['cv_scores']) == 1 for run in runs):
        return scores.drop(columns=['Selection mean', 'Selection SD'])
    return scores.rename(columns={'Selection mean': f'CV mean {metric}', 'Selection SD': f'CV SD {metric}'})


def training_page(study,save_project,go_stage):
    S=st.session_state;locked=S.final is not None
    for key,value in S.get('training_controls',{}).items():
        if key not in S:S[key]=value
    mode=study.get('evaluation','Validation set')
    st.header('5 · Train & compare')
    st.info(f"Evaluation: {mode} · {study.get('split_strategy','Random')} split · Final test remains sealed until you commit a model.")
    metric='MAE (lower is better)' if study['task']=='Regression' else 'Balanced accuracy (higher is better)'
    st.caption('Search objective: '+metric+'. Only the parameter values you select are searched; other parameters keep the displayed fixed defaults. All learned preprocessing steps are refitted inside each evaluation split.')
    if mode=='Cross-validation':
        scheme='expanding-window' if study.get('split_strategy')=='Sequential' else 'group-aware' if study['group'] else 'stratified' if study['task']=='Classification' else 'K-fold'
        st.caption(f"{study.get('evaluation_folds',5)} {scheme} folds × {study.get('evaluation_repeats',1)} repeat(s). There is no separate validation partition.")
    else:st.caption('Each candidate fits training rows and scores the same validation partition. The selected candidate is not refitted on validation until final evaluation.')
    if locked:st.info('The final test has been revealed. Training and parameter selection are frozen.')
    if S.get('graph_draft') and S.config.get('graph') and S.graph_draft!=S.config['graph']:
        st.warning('The graph has unapplied draft edits. Training uses the last generated pipeline; return to Preprocessing to apply the draft.')
    plans=[]
    for name in MODEL_NAMES:
        with st.container(border=True):
            estimator=make_pipeline(S.config,study['task'],name,{},study['seed']).named_steps['model']
            cls=type(estimator)
            module=cls.__module__.split('.')[1]
            version='.'.join(sklearn_version.split('.')[:2])
            url=f'https://scikit-learn.org/{version}/modules/generated/sklearn.{module}.{cls.__name__}.html'
            with st.container(horizontal=True,vertical_alignment='center',gap='small'):
                st.subheader(name,width='content')
                st.markdown(f'[{cls.__name__} documentation ↗]({url})',width='content')
            include=st.checkbox('Consider '+name,value=name in ('Baseline','Linear / logistic','Random forest'),key='run_include_'+name,disabled=locked,help='Include this model in the next comparison.')
            if not include:
                st.caption('Not included in the next comparison.')
                continue
            if name=='Baseline':
                st.caption('Compare simple predictions that ignore the input features. The best score represents Baseline.')
                selected=[]
                for strategy in parameter_options(study['task'],name)['strategy']:
                    title, explanation=BENCHMARKS[strategy]
                    if st.checkbox(title, value=True, key='run_benchmark_'+strategy, disabled=locked, help=explanation):
                        selected.append(strategy)
                if selected:
                    plans.append((name,{'strategy':json.dumps(selected)},'Grid search',len(selected),{},{}))
                else:
                    st.caption('No benchmarks selected. Baseline will be skipped.')
                continue
            a,b=st.columns(2)
            method=a.selectbox('Search method · '+name,['Grid search','Randomized search'],key='run_search_'+name,disabled=locked,help='Grid tests every combination. Randomized search samples a limited number of combinations.')
            iterations=b.number_input('Random search candidates · '+name,1,200,10,key='run_iterations_'+name,disabled=locked or method=='Grid search',help='Maximum number of parameter combinations to sample for this model.')
            options=parameter_options(study['task'],name)
            specs=parameter_specs(study['task'],name)
            fixed=network_controls(locked) if name=='Neural network (MLP)' else {}
            defaults={**estimator.get_params(),**fixed}
            available=list(options)
            if fixed and not st.checkbox('Tune architecture, activation, or learning rate',key='run_nn_tune_structure',disabled=locked,help='Allow the search to vary the network settings instead of keeping the values above fixed.'):
                available=[key for key in available if key not in fixed]
            tune_key='run_tune_'+name
            if tune_key in S:S[tune_key]=[key for key in S[tune_key] if key in available]
            selected=st.multiselect('Hyperparameters to tune · '+name,available,default=[key for key in available if key not in fixed],key=tune_key,disabled=locked,help='Select settings to vary during model comparison. Unselected settings stay fixed.')
            if name in ('Support vector machine','Neural network (MLP)','Nearest neighbors'):
                st.caption('Numeric scaling is usually useful for this model; configure it explicitly under Preprocessing.')
            if method=='Grid search':
                st.caption('Each bracket contains explicit values, starting with this app’s estimator default. Example: [1, 5, 10] tries all three. All combinations are evaluated. Deselect a parameter to keep its fixed default.')
            else:
                st.caption('Ranges use [minimum, maximum]. Integer ranges include both endpoints; uniform ranges sample evenly, and log-uniform ranges sample across orders of magnitude. Values samples only the listed choices. Use [value] with Values to fix a parameter.')
            raw={};sampling={}
            for parameter in selected:
                key='run_values_'+name+'_'+method+'_'+parameter
                if method=='Grid search':
                    initial=[defaults[parameter]];help_text='Enter a JSON list of explicit values. Use null for None, true/false for booleans, and quotes for text. Network architectures use nested brackets, e.g. [[50], [100, 50]].'
                else:
                    default_mode,initial=specs[parameter]
                    modes=['Values','Integer range'] if default_mode=='Integer range' else ['Values','Uniform range','Log-uniform range'] if default_mode!='Values' or parameter=='gamma' else ['Values']
                    mode=st.selectbox('Sampling for '+parameter+' · '+name,modes,index=modes.index(default_mode),key='run_sampling_'+name+'_'+parameter,disabled=locked,help='Choose exact options or a distribution from which to draw values.')
                    sampling[parameter]=mode
                    if mode=='Values' and default_mode!='Values':initial=[defaults[parameter]]
                    elif parameter=='gamma' and mode!='Values':initial=[.0001,1.]
                    key+='_'+mode
                    help_text='Enter [minimum, maximum] for a range, or a JSON list of exact choices for Values. null and strings are only allowed in Values.'
                raw[parameter]=st.text_input('Candidate values for '+parameter+' · '+name,value=json.dumps(initial),key=key,help=help_text,disabled=locked)
            with st.expander('Fixed defaults · '+name):
                st.json({key:value for key,value in defaults.items() if key not in selected})
            plans.append((name,raw,method,int(iterations),sampling,fixed))
    label=st.text_input('Experiment label',value='Model comparison',key='run_label',disabled=locked,help='Name this set of runs so you can identify it in the results.')
    note=st.text_area('Hypothesis / what changed?',key='run_note',disabled=locked,help='Record what you changed and how you expect it to affect performance.')
    S.training_controls={key:S[key] for key in S if key.startswith(('run_include_','run_benchmark_','run_tune_','run_values_','run_search_','run_iterations_','run_sampling_','run_nn_')) or key in ('run_label','run_note')}
    if action_with_help('Train selected models','Fit the checked models and compare their scores without using the final test.',type='primary',disabled=locked):
        if not plans:st.error('Select at least one model to consider.')
        elif len(S.runs)+len(plans)>30:st.error('A study supports 30 completed model searches. Save this workflow and start another study if needed.')
        else:
            bar=st.progress(0,text='Starting searches…')
            for i,(name,raw,method,iterations,sampling,fixed) in enumerate(plans):
                try:
                    grid={key:json.loads(value) for key,value in raw.items()}
                    if any(not isinstance(values,list) or not values for values in grid.values()):raise ValueError('Candidate values must be nonempty JSON lists.')
                    with st.spinner(name+' · '+method):run=train_search(study,S.config,name,grid,method,iterations,sampling,fixed)
                    run.update(id=f'R{len(S.runs)+1:02d}',label=label,note=note)
                    S.pending_edits.pop('train',None)
                    invalidate_from(S,'inspect')
                    S.runs.append(run);complete(S,'pipeline','train');save_project('Trained '+name+' with '+method)
                except Exception as error:st.error(name+': '+str(error))
                bar.progress((i+1)/len(plans),text=f'Completed {i+1}/{len(plans)} model searches')
    if not S.runs:return
    scores=comparison_scores(S.runs)
    st.subheader('Experiment leaderboard')
    st.caption('Selection scores use only the configured validation partition or cross-validation folds. The final test is not used to rank candidates. Training scores are in-sample.')
    dataframe(scores,hide_index=True,width='stretch')
    action_with_help('Download experiment scores','Save the leaderboard as a CSV file.',download=scores.to_csv(index=False).encode(),file_name='experiment_scores.csv',mime='text/csv')
    if action_with_help('Continue to model inspection','Explore a fitted model and its errors before choosing a model for the final test.',type='primary',disabled='train' not in S.completed_steps):go_stage(4)


def inspection_page(study,go_stage,plot_diagnostics):
    from ml_lab.inspection import explain_model
    S=st.session_state
    st.header('6 · Model inspection')
    if not S.runs:
        st.info('Train at least one model first.')
        return
    mode=study.get('evaluation','Validation set')
    lookup={run['id']:run for run in S.runs}
    initial=next((i for i,run in enumerate(S.runs) if run['name']!='Baseline'),0)
    choice=st.selectbox('Inspect experiment',list(lookup),index=initial,format_func=lambda key:key+' · '+lookup[key]['name']+' · '+lookup[key]['label'],key='compare_run',help='Choose a fitted candidate to review its settings, scores and diagnostics.')
    run=lookup[choice]
    S['_plot_run']=choice
    dataframe(comparison_scores([run]),hide_index=True,width='stretch')
    with st.expander('Selected parameters, pipeline and fit warnings'):
        st.write(run['note'] or 'No hypothesis recorded.')
        st.json({'selected_parameters':run['params'],'pipeline':run['config']})
        for warning in run['warnings']:st.warning(warning)
    if run.get('search_results'):
        results=pd.DataFrame(run['search_results']).sort_values('Rank')
        if run['name']=='Baseline':
            st.subheader('Benchmark scores',help='Rank 1 is the best selection score. Ties share a rank.')
            def benchmark_label(params):
                strategy=json.loads(params).get('strategy',run['model_parameters']['strategy'])
                return BENCHMARKS.get(strategy,(strategy,))[0]
            results['Parameters']=results['Parameters'].map(benchmark_label)
            results=results.rename(columns={'Parameters':'Benchmark','Selection score':run['cv_metric']})
        else:
            st.subheader('Hyperparameter search results')
        dataframe(results,hide_index=True,width='stretch')
        st.caption(f"{run['search_method']} · {run['search_candidates']} candidate(s) · {run['evaluation']}")
    original_rows = len(study['train']) + len(study['val'])
    study = filtered_study(study, run['config'])
    if len(study['train']) + len(study['val']) != original_rows:
        st.caption(f"After exclusions · {len(study['train'])} training rows · {len(study['val'])} validation rows. Compare scores on equivalent samples.")
    if run.get('evaluation',mode)=='Cross-validation' or len(run['cv_scores'])>1:
        st.markdown('**Cross-validation '+run['cv_metric']+'**',help='Each bar shows one held-out fold. Large differences suggest performance depends on which rows were held out.')
        plot(px.bar(pd.DataFrame({'Fold':np.arange(1,len(run['cv_scores'])+1),'Score':run['cv_scores']}),x='Fold',y='Score',color_discrete_sequence=['#00868f']),width='stretch')
        folds=cv_splits(study,run['folds'],run['repeats'])
        dataframe(pd.DataFrame([{'Fold':i+1,'Fitting rows':len(a),'Scoring rows':len(b)} for i,(a,b) in enumerate(folds)]),hide_index=True,width='stretch')
    validation=bool(len(study['val']))
    diagnostic=study['data'].iloc[study['val'] if validation else study['train']]
    st.subheader('Validation diagnostics' if validation else 'Training diagnostics (in-sample)')
    if not validation:st.caption('Use the cross-validation scores above for model comparison. These plots describe the final candidate fitted on all development rows, not held-out predictions.')
    plot_diagnostics(run['pipeline'],diagnostic,study['target'],study['task'],extended=True)
    explain_model(run,study,diagnostic)
    if action_with_help('Compute '+('validation' if validation else 'training')+' permutation importance','Shuffle each feature in turn. Larger score drops suggest the model relies more on that feature.'):
        features=run['config']['numeric']+run['config']['categorical']
        estimator = run['pipeline']
        inputs = diagnostic[features]
        if lag_requests(run['config'].get('feature_rules', {})):
            # Shuffling raw timestamps or IDs can create ambiguous matches.
            inputs = estimator[:-1].transform(inputs)
            estimator = estimator.named_steps['model']
            features = list(inputs.columns)
            st.caption('Importance uses the transformed columns so each lag is tested separately and observation IDs stay aligned.')
        result=permutation_importance(estimator,inputs,diagnostic[study['target']],n_repeats=3,random_state=study['seed'],scoring='neg_mean_absolute_error' if study['task']=='Regression' else 'balanced_accuracy')
        dataframe(pd.DataFrame({'Feature':features,'Mean score decrease':result.importances_mean,'SD':result.importances_std}).sort_values('Mean score decrease',ascending=False),hide_index=True,width='stretch')
    if 'inspect' not in S.completed_steps:
        complete(S,'inspect')
        S['_draft_dirty']=True
        S['_resave_needed']=True
    if action_with_help('Continue to final test','Open model selection. Test scores stay hidden until you confirm and lock a model.',type='primary',disabled='train' not in S.completed_steps):go_stage(5)
