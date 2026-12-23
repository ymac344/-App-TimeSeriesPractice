"""Plain-language descriptions of committed workflow actions."""

def format_activity(entries):
    """Write one timestamped line per event for both local and ZIP logs."""
    def single_line(value):
        return " ".join(str(value).split())

    return "".join(f"[{single_line(row['time'])}] {single_line(row['message'])}\n" for row in entries)


def describe_change(reason,state):
    study=state.get('study') or {}
    if reason=='Dataset selected':
        data=state.get('selected_data')
        return f"Selected dataset {state.get('selected_source','uploaded data')} with {len(data):,} rows and {len(data.columns)} columns." if data is not None else 'Selected the project dataset.'
    if reason=='Study created':
        return f"Created a {study['task'].lower()} study to predict {study['target']}, using {study.get('split_strategy','Random').lower()} splitting and {study.get('evaluation','Validation set').lower()}. Assigned {len(study['train']):,} training, {len(study['val']):,} validation and {len(study['test']):,} test rows; reset downstream progress."
    if reason.startswith('Trained ') and state.get('runs'):
        run=state['runs'][-1]
        return f"Trained {run['name']} using {run.get('search_method','fixed parameters')} across {run.get('search_candidates',1)} candidate(s), evaluated with {run.get('evaluation','validation')} using {run['cv_metric']}."
    if reason=='Quick pipeline applied':
        cfg=state['config']
        return f"Applied Quick settings with {len(cfg['numeric'])} numeric and {len(cfg['categorical'])} categorical predictors; numeric imputation: {cfg['imputation']}, scaling: {cfg['scaling']}, categorical encoding: {cfg['encoding']}."
    if reason=='Batch prediction completed':
        batch=state['batch_result']
        return f"Predicted {batch['n']:,} rows with {batch['model']} and computed input drift diagnostics"+(' and labeled performance comparisons.' if batch.get('performance') else '; observed-target performance was unavailable.')
    if reason.startswith('Graph '):
        graph=state.get('graph_draft',{})
        labels={n['id']:n['label'] for n in graph.get('nodes',[])}
        output=labels.get(graph.get('output'),'Original features')
        return reason.rstrip('.')+f". The graph now has {len(labels)} created node(s); the final node is {output}."
    descriptions={
        'Before changing the project dataset':'Saved the previous workflow before replacing its dataset.',
        'Missing-value markers applied':'Applied custom missing-value markers and reset exploration and downstream progress.',
        'Feature pairs ranked':'Ranked feature pairs by separation between target classes.',
        'Scikit-learn pipeline generated':'Generated and applied the graph pipeline, with a preview fitted on training rows.',
        'Final test evaluated — study frozen':'Committed the selected model, evaluated the final test set, and locked further training for this study.',
        'Model bundle exported':'Downloaded the final model bundle.',
        'Model bundle loaded':'Loaded a model bundle for prediction and monitoring.',
        'Manual workflow snapshot':'Saved the current workflow to the project.',
        'Before opening a new project':'Saved this workflow before creating another project.',
        'Before switching projects':'Saved this workflow before switching projects.',
    }
    return descriptions.get(reason,reason.rstrip('.')+'.')
