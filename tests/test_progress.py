from ml_lab.drafts import remember_controls, review_steps, sync_controls
from ml_lab.progress import STAGES, WORKFLOW, complete, invalidate_from, reset_dataset


def test_split_change_only_flags_completed_dependents_and_can_be_undone():
    state = {'split_dedup': False}
    complete(state, 'project', 'dataset', 'split', 'pipeline', 'train', 'export')
    remember_controls(state, STAGES[2])
    state['split_dedup'] = True
    actions = []
    sync_controls(state, STAGES[3], actions.append)
    assert actions == ['Autosaved choices']
    assert review_steps(state) == {'split', 'pipeline', 'train', 'export'}
    remember_controls(state, STAGES[3])
    del state['split_dedup']
    sync_controls(state, STAGES[2], actions.append)
    assert state['split_dedup']
    remember_controls(state, STAGES[2])
    state['split_dedup'] = False
    sync_controls(state, STAGES[2], actions.append)
    assert not review_steps(state)


def test_new_dataset_clears_choices_and_retains_review_until_each_step_is_done():
    state = {'draft_controls': {'split': {'split_dedup': True}}, 'split_dedup': True}
    complete(state, *(key for key, _ in WORKFLOW))
    reset_dataset(state)
    assert 'draft_controls' not in state and 'split_dedup' not in state
    assert review_steps(state) == {key for key, _ in WORKFLOW[2:]}
    invalidate_from(state, 'explore')
    complete(state, 'split', 'explore', 'pipeline')
    assert review_steps(state) == {'train', 'final', 'predict', 'export'}


def test_embedding_checkbox_is_saved_without_marking_model_results_stale():
    state = {'eda_pca_whiten': False, 'eda_embeddings': {'PCA': object()}}
    complete(state, 'explore', 'pipeline', 'train')
    remember_controls(state, STAGES[3])
    state['eda_pca_whiten'] = True
    sync_controls(state, STAGES[4], lambda reason: None)
    assert state['draft_controls']['explore'] == {'eda_pca_whiten': True}
    assert not review_steps(state)
