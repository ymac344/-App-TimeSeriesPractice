from ml_lab.drafts import remember_controls, review_steps, sync_controls
from ml_lab.progress import STAGES, WORKFLOW, complete, invalidate_from, reset_dataset


def test_split_change_only_flags_completed_dependents_and_can_be_undone():
    state = {'split_dedup': False}
    complete(state, 'project', 'dataset', 'split', 'pipeline', 'train', 'predict')
    remember_controls(state, STAGES[2])
    state['split_dedup'] = True
    actions = []
    sync_controls(state, STAGES[3], actions.append)
    assert actions == ['Autosaved choices']
    assert review_steps(state) == {'split', 'pipeline', 'train', 'predict'}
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
    assert review_steps(state) == {'train', 'inspect', 'final', 'predict'}


def test_embedding_checkbox_is_saved_without_marking_model_results_stale():
    state = {'eda_pca_whiten': False, 'eda_embeddings': {'PCA': object()}}
    complete(state, 'explore', 'pipeline', 'train')
    remember_controls(state, STAGES[3])
    state['eda_pca_whiten'] = True
    sync_controls(state, STAGES[4], lambda reason: None)
    assert state['draft_controls']['explore'] == {'eda_pca_whiten': True}
    assert not review_steps(state)


def test_only_next_step_is_available_and_invalidation_hides_later_steps():
    from ml_lab.progress import available_stages
    state = {'project': {'name': 'In progress'}}
    for i, (step, _) in enumerate(WORKFLOW):
        assert available_stages(state) == STAGES[:i+1]
        complete(state, step)
    assert available_stages(state) == STAGES
    invalidate_from(state, 'train')
    assert available_stages(state) == STAGES[:6]
    complete(state, 'train')
    assert available_stages(state) == STAGES[:7]


def test_restore_honors_saved_progress_even_with_historical_results():
    from ml_lab.progress import available_stages, restore_progress
    state = dict(project={'name':'Study'}, study={'target':'y'}, runs=[{'id':'R01'}],
                 completed_steps=['project','dataset','split','explore','pipeline'],
                 review_steps=['train'])
    restore_progress(state)
    assert available_stages(state) == STAGES[:6]
    # Before progressive navigation, users could go directly to training.
    state['completed_steps'] = ['project','dataset','split','pipeline','train']
    restore_progress(state)
    assert available_stages(state) == STAGES[:7]


def test_old_export_snapshot_resumes_at_predict():
    from ml_lab.progress import available_stages, restore_progress
    state = dict(project={"name": "Finished"}, completed_steps=[key for key, _ in WORKFLOW] + ["export"])
    restore_progress(state)
    assert available_stages(state)[-1] == "8 · Predict"
    assert "export" not in state["completed_steps"]
