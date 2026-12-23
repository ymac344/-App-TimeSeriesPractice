"""Persisted workflow completion, independent of transient widget state."""
WORKFLOW = [
    ('project','Project details'),('dataset','1 · Dataset selection'),
    ('split','2 · Split & evaluation'),('explore','3 · Explore'),
    ('pipeline','4 · Build pipeline'),('train','5 · Train & compare'),
    ('inspect','6 · Model inspection'),('final','7 · Final test'),
    ('predict','8 · Predict'),('export','9 · Export')]
STAGES=[label for _,label in WORKFLOW]


def available_stages(state):
    """Show the confirmed prefix and the first step still to do."""
    if not state.get('project'):
        return STAGES[:1]
    done = set(state.get('completed_steps', []))
    for i, (key, _) in enumerate(WORKFLOW):
        if key not in done:
            return STAGES[:i+1]
    return STAGES[:]


def restore_progress(state):
    """Respect explicit invalidations, even when older experiments still exist."""
    if 'completed_steps' not in state:
        state['completed_steps'] = inferred_progress(state)
    complete(state, 'project')
    # Earlier versions let users skip Explore or train with the default pipeline.
    done = set(state['completed_steps'])
    # Frozen projects from before the inspection step retain prediction access.
    if 'final' in done:
        complete(state, 'inspect')
    if state.get('study') and done.intersection({'pipeline','train','final','predict'}):
        complete(state, 'explore')
    if state.get('runs') and 'train' in done:
        complete(state, 'pipeline')


def complete(state,*steps):
    state['review_steps']=[k for k in state.get('review_steps',[]) if k not in steps]
    done=set(state.get('completed_steps',[]));done.update(steps)
    state['completed_steps']=[key for key,_ in WORKFLOW if key in done]


def invalidate_from(state,step):
    order=[key for key,_ in WORKFLOW];cut=order.index(step)
    stale=set(state.get('review_steps',[])) | set(state.get('completed_steps',[])).intersection(order[cut:])
    state['review_steps']=[key for key in order if key in stale]
    state['completed_steps']=[key for key in state.get('completed_steps',[]) if key in order[:cut]]


def reset_dataset(state):
    invalidate_from(state,'split')
    for key in ('draft_controls','pending_edits','_last_controls','_draft_dirty','report_plots','archived_plots'):
        state.pop(key,None)
    for key,value in {'study':None,'runs':[],'final':None,'config':None,'loaded':None,'batch_result':None,'single_result':None,'source_data':None}.items():state[key]=value
    for key in list(state):
        if key.startswith(('cfg_','run_','compare_','_inspection_','test_','pred_','artifact_','eda_','missing_','graph_','generated_','split_')) or key in ('_restored_seal','training_controls'):del state[key]
    state['completed_steps']=['project','dataset']


def inferred_progress(state):
    done=['project'] if state.get('project') else []
    if state.get('selected_data') is not None or state.get('source_data') is not None:done.append('dataset')
    if state.get('study'):done+=['dataset','split']
    if state.get('generated_pipeline') is not None:done.append('pipeline')
    if state.get('runs'):done+=['pipeline','train']
    if state.get('final'):done+=['pipeline','train','inspect','final']
    if state.get('batch_result') or state.get('single_result'):done.append('predict')
    return list(dict.fromkeys(done))
