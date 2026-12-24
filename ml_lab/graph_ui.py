"""Streamlit graph authoring UI; definitions remain plain JSON."""
import copy
import json
import uuid
import html
import pandas as pd
import plotly.graph_objects as go
import skops.io as sio
import streamlit as st
from ml_lab.visuals import BLUE, GOLD
from ml_lab.display import dataframe, plot
from sklearn.base import clone
from ml_lab.progress import complete, invalidate_from
from ml_lab.graph import OPERATIONS, CHOICES, default_graph, validate_graph, compile_graph


def graph_figure(graph):
    ordered=validate_graph(graph);levels={'input':0}
    for node in ordered:levels[node['id']]=1+max(levels[p] for p in node['parents'])
    rows={level:[key for key in levels if levels[key]==level] for level in set(levels.values())}
    positions={key:(level,-i+(len(keys)-1)/2) for level,keys in rows.items() for i,key in enumerate(keys)}
    labels={'input':'Original features'}
    labels.update({n['id']:n.get('label',n['id'])+' · '+n['operation'] for n in ordered})
    fig=go.Figure()
    for node in ordered:
        x,y=positions[node['id']]
        for parent in node['parents']:
            px,py=positions[parent]
            fig.add_annotation(x=x,y=y,ax=px,ay=py,xref='x',yref='y',axref='x',ayref='y',showarrow=True,arrowhead=2,arrowwidth=1.5,arrowcolor='#66a2ff',standoff=17,startstandoff=17)
    ids=list(positions)
    fig.add_trace(go.Scatter(x=[positions[k][0] for k in ids],y=[positions[k][1] for k in ids],mode='markers+text',
        text=[html.escape(labels[k][:28]) for k in ids],hovertext=[html.escape(labels[k]) for k in ids],hoverinfo='text',textposition='top center',
        marker={'size':25,'color':[GOLD if k==graph['output'] else BLUE for k in ids]}))
    fig.update_layout(height=max(330,130*max(map(len,rows.values()))),showlegend=False,
                      margin=dict(l=100,r=100,t=50,b=30),xaxis=dict(visible=False,range=[-.5,max(levels.values())+.5]),yaxis=dict(visible=False),plot_bgcolor='rgba(0,0,0,0)',paper_bgcolor='rgba(0,0,0,0)')
    return fig


def parameter_editor(operation,current,columns,key):
    defaults={**OPERATIONS[operation],**current};params={}
    if operation=='Select columns':
        options=list(dict.fromkeys(columns+defaults['columns']))
        selected=st.multiselect('Columns to keep',options,default=defaults['columns'],key=key+'_columns',help='Choose the output columns this branch should pass to the next operation.')
        return {'columns':selected}
    for name,default in defaults.items():
        label=name.replace('_',' ').capitalize();widget=key+'_'+name
        choices=CHOICES.get(name)
        if operation=='Binning' and name=='strategy':choices=['quantile','uniform','kmeans']
        if operation=='Ordinal encoding' and name=='handle_unknown':choices=['use_encoded_value','error']
        if name=='fill_value':
            value=st.text_input('Constant fill value (number or text)',str(default),key=widget,help='Value used to fill empty cells when the constant strategy is selected.')
            try:params[name]=float(value)
            except ValueError:params[name]=value
        elif name in ('left','right') and columns:
            options=list(dict.fromkeys(['']+columns+[default]))
            params[name]=st.selectbox(label,options,index=options.index(default),key=widget,help=PARAMETER_HELP[name])
        elif choices:
            params[name]=st.selectbox(label,choices,index=choices.index(default) if default in choices else 0,key=widget,help=PARAMETER_HELP[name])
        elif isinstance(default,bool):params[name]=st.checkbox(label,value=default,key=widget,help=PARAMETER_HELP[name])
        elif isinstance(default,int):params[name]=int(st.number_input(label,value=default,step=1,key=widget,help=PARAMETER_HELP[name]))
        elif isinstance(default,float):params[name]=float(st.number_input(label,value=default,format='%.3f',key=widget,help=PARAMETER_HELP[name]))
        else:params[name]=st.text_input(label,value=str(default),key=widget,help=PARAMETER_HELP[name])
    return params


def graph_builder(study,save_project,validate_config):
    S=st.session_state;locked=S.final is not None
    source=[c for c in study['data'] if c not in (study['target'],study['group'])]
    if 'graph_draft' not in S:S.graph_draft=copy.deepcopy(S.config.get('graph') or default_graph(source))
    graph=S.graph_draft
    if S.config.get('graph') is None:st.info('A different pipeline is currently applied. Generate this graph to use it for future model training.')
    st.caption('Start with all predictor columns unchanged. Select a node below the graph, then choose an action. Duplicate creates independent branches; new nodes receive automatic names that you can rename. Filter a branch before transforming it. Merge concatenates columns in parent order, preserving rows and prefixing names with branch IDs. Gold marks the selected output.')
    plot(graph_figure(graph),width='stretch',key='graph_canvas')
    nodes={n['id']:n for n in graph['nodes']}
    choices=['input']+list(nodes)
    display=lambda key:'Original features' if key=='input' else nodes[key].get('label',key)+' · '+key
    selected=st.selectbox('Select a node',choices,index=None,placeholder='Choose a node to work on',format_func=display,key='graph_selected_node',disabled=locked,help='Choose the input or intermediate result you want to work with.')
    def reset_graph_controls():
        for choices in (S.draft_controls, S.pending_edits):
            settings=choices.get('pipeline',{})
            for key in list(settings):
                if key.startswith('graph_'):del settings[key]
            if not settings:choices.pop('pipeline',None)

    def commit(draft,message):
        validate_graph(draft)
        S.graph_draft=draft;S.graph_schemas={'input':source}
        for key in list(S):
            if key.startswith(('graph_action','graph_param_','graph_selected_node','graph_copies','graph_transform','graph_merge','graph_rename')):del S[key]
        reset_graph_controls()
        invalidate_from(S,'pipeline');save_project(message);st.rerun()
    def add_node(draft,operation,parents,params,label,numbered=False):
        used={n.get('label') for n in draft['nodes']};base=label;number=2
        if numbered:label=f'{base} 1'
        while label in used:label=f'{base} {number}';number+=1
        identifier='n_'+uuid.uuid4().hex[:8]
        draft['nodes'].append({'id':identifier,'label':label,'operation':operation,'parents':parents,'params':params})
        return identifier
    if selected is not None:
        actions=['Duplicate','Filter columns','Transform','Merge branches','Select as final node']
        if selected!='input':actions+=['Rename','Delete']
        action=st.selectbox('Node action',actions,index=None,placeholder='Choose an action',key='graph_action_'+selected,disabled=locked,help='Choose how to modify the selected step or its downstream branches.')
        draft=copy.deepcopy(graph)
        if action=='Duplicate':
            count=st.number_input('Number of copies',min_value=1,max_value=40,value=2,step=1,key='graph_copies_'+selected,help='Create this many parallel branches from the selected output.')
            if st.button('Create copies',disabled=locked):
                try:
                    for _ in range(count):add_node(draft,'Copy branch',[selected],{},('Original features' if selected=='input' else nodes[selected]['label'])+' copy',numbered=True)
                    commit(draft,f'Graph branches duplicated: created {count} copies of {display(selected)}')
                except ValueError as error:st.error(str(error))
        elif action in ('Filter columns','Transform'):
            columns=S.get('graph_schemas',{'input':source}).get(selected)
            if columns is None:
                try:
                    fitted=compile_graph({**graph,'output':selected},study.get('missing_rules'),study['seed'])
                    fitted.fit(study['data'].iloc[study['train']])
                    S.graph_schemas=fitted.named_steps['features'].schemas_
                    columns=S.graph_schemas[selected]
                except Exception as error:st.error('Could not inspect this node: '+str(error))
            if columns is not None:
                operation='Select columns' if action=='Filter columns' else st.selectbox('Transformation',[op for op in OPERATIONS if op not in ('Copy branch','Select columns','Merge branches','No transformation')],key='graph_transform_'+selected,disabled=locked,help='Select an operation to apply to the chosen branch.')
                with st.container(border=True):
                    params=parameter_editor(operation,{},columns,'graph_param_'+selected+'_'+operation)
                    submit=st.button('Add filtered node' if action=='Filter columns' else 'Add transformation',disabled=locked,type='primary')
                if submit:
                    try:
                        label=f"Select {len(params['columns'])} columns" if action=='Filter columns' else operation
                        add_node(draft,operation,[selected],params,label)
                        commit(draft,'Graph node added: '+label+' after '+display(selected))
                    except (ValueError,TypeError) as error:st.error(str(error))
        elif action=='Merge branches':
            others=st.multiselect('Other nodes to join',[key for key in choices if key!=selected],format_func=display,key='graph_merge_'+selected,disabled=locked,help='Combine these outputs side by side with the selected branch, keeping rows aligned.')
            st.caption('Columns are joined in order: selected node first, then the chosen nodes. Rows stay aligned.')
            if st.button('Merge selected branches',disabled=locked or not others):
                try:
                    add_node(draft,'Merge branches',[selected]+others,{},'Merged features')
                    commit(draft,'Graph branches merged')
                except ValueError as error:st.error(str(error))
        elif action=='Rename':
            label=st.text_input('Node name',nodes[selected]['label'],key='graph_rename_'+selected,disabled=locked,help='Give this step a short descriptive name for the diagram.')
            if st.button('Rename node',disabled=locked or not label.strip()):
                next(n for n in draft['nodes'] if n['id']==selected)['label']=label.strip()
                commit(draft,'Graph node renamed: '+nodes[selected]['label']+' to '+label.strip())
        elif action=='Delete':
            removed={selected}
            for node in validate_graph(graph):
                if any(parent in removed for parent in node['parents']):removed.add(node['id'])
            st.warning(f"Deletes {len(removed)} node(s): "+', '.join(nodes[key]['label'] for key in choices if key in removed)+'.')
            if graph['output'] in removed:st.caption('The final node will reset to all predictors.')
            if st.button('Delete node and downstream nodes',disabled=locked):
                draft['nodes']=[node for node in draft['nodes'] if node['id'] not in removed]
                if draft['output'] in removed:draft['output']='input'
                commit(draft,f'Graph node and descendants deleted: {display(selected)} and {len(removed)-1} downstream node(s)')
        elif action=='Select as final node':
            if st.button('Use as final node',disabled=locked):
                draft['output']=selected
                commit(draft,'Graph final node selected')
    output=graph['output']
    st.caption('Final node: '+display(output)+'. Only this node and its ancestors are included in the generated pipeline.')
    if st.button('Generate scikit-learn pipeline',type='primary',disabled=locked):
        try:
            draft=copy.deepcopy(graph);draft['output']=output
            numeric=[c for c in source if pd.api.types.is_numeric_dtype(study['data'][c])]
            config={**S.config,'numeric':numeric,'categorical':[c for c in source if c not in numeric],
                    'graph':draft,'missing_rules':study.get('missing_rules',{})}
            config.pop('feature_rules', None)
            config.pop('formulas', None)
            config.pop('formula_draft', None)
            config.pop('inactive_features', None)
            validate_config(study,config)
            pipeline=compile_graph(draft,study.get('missing_rules'),study['seed'])
            fitted=clone(pipeline)
            preview=fitted.fit_transform(study['data'].iloc[study['train']])
            S.generated_pipeline=pipeline;S.graph_preview_pipeline=fitted;S.graph_schemas=fitted.named_steps['features'].schemas_
            S.graph_preview={'data':preview.head(30),'rows':len(preview),'columns':len(preview.columns),'graph':copy.deepcopy(draft)}
            if config!=S.config:invalidate_from(S,'train')
            S.config=config;S.graph_draft=draft
            S.pending_edits.pop('pipeline',None)
            complete(S,'pipeline')
            save_project('Scikit-learn pipeline generated')
            st.success('Pipeline generated and applied to future experiments. Its fitted preview uses training rows only.')
        except Exception as error:st.error('Could not generate pipeline: '+str(error))
    if S.get('generated_pipeline') is not None:
        st.download_button('Download generated pipeline (.skops)',sio.dumps(S.generated_pipeline),'preprocessing_pipeline.skops','application/octet-stream')
        st.caption('This is an unfitted sklearn.pipeline.Pipeline containing the graph transformer. Keep the ml_lab package and matching requirements with it.')
    preview=S.get('graph_preview')
    if preview:
        if preview['graph']!={**graph,'output':output}:st.info('The draft differs from the last generated pipeline. Generate again to apply it.')
        with st.expander('Last generated pipeline preview',expanded=True):
            st.caption(f"{preview['rows']:,} training rows × {preview['columns']:,} output features")
            dataframe(preview['data'],hide_index=True,width='stretch')
            st.json(preview['graph'])
    with st.expander('Reuse a graph definition'):
        st.download_button('Download graph JSON',json.dumps({**graph,'output':output},indent=2),'pipeline_graph.json','application/json')
        upload=st.file_uploader('Graph JSON',type=['json'],key='graph_import',disabled=locked,help='Upload a previously exported graph definition to reuse its steps.')
        if st.button('Load graph definition',disabled=locked or upload is None):
            try:
                if len(upload.getvalue())>100000:raise ValueError('Graph definition must be smaller than 100 KB.')
                imported=json.loads(upload.getvalue());validate_graph(imported)
                if imported['input_columns']!=source:raise ValueError('The graph input columns must match this study’s predictor columns and order.')
                S.graph_draft=imported;S.graph_schemas={'input':source}
                for key in list(S):
                    if key.startswith('graph_') and key not in ('graph_draft','graph_schemas'):del S[key]
                reset_graph_controls()
                invalidate_from(S,'pipeline');save_project('Graph definition imported');st.rerun()
            except (ValueError,KeyError,TypeError) as error:st.error(str(error))

PARAMETER_HELP = {
    'add_indicator':'Add flags for columns with missing training values.',
    'clip':'Keep future values inside the chosen scaling range.',
    'degree':'Highest polynomial degree or degree of each spline segment.',
    'drop':'Omit one category when encoding to avoid redundant columns.',
    'encode':'Represent bins with ordered numbers or separate binary columns.',
    'extrapolation':'Choose how to extend a spline outside the fitted range.',
    'function':'Choose the mathematical operation to apply to each number.',
    'gamma':'Controls how quickly similarity decreases with distance.',
    'handle_unknown':'Choose what happens when prediction data contains a new category.',
    'include_bias':'Include a constant column of ones.',
    'interaction_only':'Use products of distinct features without repeated powers.',
    'keep_original':'Retain the input columns alongside the new values.',
    'kernel':'Choose how similarity between observations is calculated.',
    'knots':'Space spline breakpoints evenly or by training percentiles.',
    'left':'First operand, or numerator for division.',
    'right':'Second operand, or denominator for division.',
    'lower_quantile':'Lower percentile used to limit extremes or measure spread.',
    'upper_quantile':'Upper percentile used to limit extremes or measure spread.',
    'max_categories':'Maximum encoded categories per feature, grouping rare values.',
    'maximum':'Upper endpoint of the scaled training range.',
    'minimum':'Lower endpoint of the scaled training range.',
    'method':'Choose the power transformation. Box-Cox requires positive inputs.',
    'n_bins':'Number of intervals to divide each numeric column into.',
    'n_components':'Number of new dimensions to generate.',
    'n_knots':'Number of breakpoints that define the spline.',
    'n_neighbors':'Number of nearby observations used to estimate missing values.',
    'n_quantiles':'Number of points used to estimate the training distribution.',
    'name':'Choose a unique name for the resulting feature.',
    'norm':'Choose the measure of row length used for normalization.',
    'output_distribution':'Map ranks to a uniform or normal distribution.',
    'standardize':'Center and scale the result after applying the power transformation.',
    'strategy':'Choose how to estimate replacement values or determine bin boundaries.',
    'threshold':'Cutoff used to divide values or remove low-variance features.',
    'unknown_value':'Code assigned to a previously unseen category.',
    'weights':'Give each neighbor equal influence or favor closer observations.',
    'whiten':'Rescale principal components to have unit variance.',
    'with_centering':'Subtract the training median.',
    'with_mean':'Subtract the training average.',
    'with_scaling':'Divide by the spread between the chosen training percentiles.',
    'with_std':'Divide by the training standard deviation.',
}
