"""Keep editable choices independent of Streamlit's page-scoped widget lifetime."""
from ml_lab.progress import WORKFLOW, STAGES

# Only editable inputs. Never restore uploads, buttons, previews or test consent.
PREFIXES = {
    'project': ('details_name', 'details_description'),
    'split': ('split_',),
    'explore': ('eda_embedding_', 'eda_pca_', 'eda_tsne_', 'eda_umap_', 'missing_editor_', 'missing_scope',
                'eda_distribution', 'eda_pair_x', 'eda_pair_y', 'eda_suggested_pair', 'eda_category'),
    'pipeline': ('cfg_feature_', 'cfg_formula_', 'cfg_lag_', 'cfg_builder_mode', 'cfg_quick_',
                 'cfg_numeric', 'cfg_categorical', 'graph_selected_node', 'graph_action_',
                 'graph_transform_', 'graph_param_', 'graph_copies_', 'graph_merge_', 'graph_rename_'),
    'train': ('run_include_', 'run_benchmark_', 'run_tune_', 'run_values_', 'run_search_', 'run_iterations_',
              'run_sampling_', 'run_nn_', 'run_label', 'run_note', 'compare_run'),  # Also accept legacy training drafts.
    'inspect': ('compare_run', 'compare_class_', 'compare_feature_'),
    'final': ('test_choice', 'test_reason'),
    'predict': ('pred_one_', 'pred_drift_feature', 'pred_compare_metric'),
}
OUTPUTS = {'cfg_feature_preview', 'cfg_formula_scores', 'cfg_lag_preview', 'cfg_lag_counts'}


def remember_controls(state, stage):
    step = WORKFLOW[STAGES.index(stage)][0]
    prefixes = PREFIXES.get(step, ())
    state['_visible_step'] = step
    state['_last_controls'] = {
        key: state[key] for key in state
        if key.startswith(prefixes) and key not in OUTPUTS and not key.startswith('eda_embedding_plot_')
    }


def sync_controls(state, stage, save):
    """Read changes before dispatch, including a last edit delivered with navigation."""
    previous = state.get('_visible_step')
    step = WORKFLOW[STAGES.index(stage)][0]
    drafts = state.setdefault('draft_controls', {})
    pending = state.setdefault('pending_edits', {})
    for key, old in state.get('_last_controls', {}).items():
        if key not in state or state[key] == old:
            continue
        drafts.setdefault(previous, {})[key] = state[key]
        state['_draft_dirty'] = True
        state['_resave_needed'] = True
        if (key.startswith(('split_', 'missing_editor_', 'run_', 'graph_param_'))
                or (key.startswith('cfg_') and key != 'cfg_builder_mode')):
            baseline = pending.setdefault(previous, {})
            if state[key] == baseline.setdefault(key, old):
                del baseline[key]
            if not baseline:
                del pending[previous]
    if previous != step and state.get('_draft_dirty'):
        save('Autosaved choices')
    for key, value in drafts.get(step, {}).items():
        if key not in state and key.startswith(PREFIXES.get(step, ())):
            state[key] = value


def clear_drafts(state, steps):
    for step in steps:
        state.get('draft_controls', {}).pop(step, None)
        state.get('pending_edits', {}).pop(step, None)
    state.pop('_last_controls', None)


def review_steps(state):
    """Overlay reversible edits on the stale steps left by committed changes."""
    review = set(state.get('review_steps', []))
    pending = state.get('pending_edits', {})
    affected = False
    for step, _ in WORKFLOW:
        if step in pending:
            affected = True
            review.add(step)
        elif affected and step in state.get('completed_steps', []):
            review.add(step)
    return review
