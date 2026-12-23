"""ModelPractice project chooser and local repository browser."""
from html import escape
import streamlit as st
from ml_lab import repository as repo
from ml_lab.progress import complete

STATE_KEYS = ('study','runs','final','config','loaded','batch_result','study_number','source_data','selected_data','selected_source',
              'graph_draft','graph_schemas','graph_preview','generated_pipeline','graph_preview_pipeline',
              'eda_embeddings','eda_pair_ranking','completed_steps','training_controls','draft_controls','pending_edits','review_steps')


def save_project(reason='Saved manually'):
    S=st.session_state
    if not S.get('project'):return False
    try:
        state={key:S[key] for key in STATE_KEYS if key in S}
        snapshot=repo.save_snapshot(S.project['id'],state,reason)
        S.pop('_draft_dirty',None)
        S.project={**S.project,'latest_snapshot':snapshot['id'],'updated_utc':snapshot['created_utc']}
        S.project_last_save=snapshot['created_utc'];S.project_save_error=None
        return True
    except Exception as error:
        S.project_save_error=str(error)
        st.error('Project could not be saved to disk: '+str(error))
        return False


def activate_project(meta,state=None):
    repo.write_activity_log(meta['id'])
    S=st.session_state
    for key in list(S):
        if key != repo.SESSION_DIRECTORY and not key.startswith('_test_'):del S[key]
    S.project=meta
    for key,value in (state or {}).items():S[key]=value
    complete(S,'project')
    S['_next_stage']='1 · Dataset selection' if not S.get('study') else '3 · Explore'
    st.rerun()


def repository_page():
    st.header('Welcome to ModelPractice')
    new_tab,existing_tab=st.tabs(['New project','Existing project'])
    with new_tab:
        new_project_panel()
    with existing_tab:
        existing_project_panel()


def new_project_panel():
    S=st.session_state
    st.caption('Create a project for your dataset, pipelines, and models.')
    with st.form('create_project_form'):
        name=st.text_input('Project name',value='',help='Choose a recognizable name to find this project later in the session.')
        description=st.text_area('Project description (optional)',help='Describe the dataset and the question you want to answer.')
        create=st.form_submit_button('Create project',type='primary')
    if create:
        try:
            if S.get('project') and not save_project('Before opening a new project'):return
            activate_project(repo.create_project(name,description))
        except (ValueError,OSError) as error:st.error(str(error))
    if S.get('study') and not S.get('project'):
        if st.button('Save existing session as a project'):
            try:
                S.project=repo.create_project(name or 'Recovered ModelPractice session',description)
                if save_project('Recovered existing session'):
                    S['_next_stage']='3 · Explore';st.rerun()
            except (ValueError,OSError) as error:st.error(str(error))
    return


def existing_project_panel():
    S=st.session_state
    if S.get('project'):
        st.caption('Currently open: '+S.project['name'])
        if st.button('Continue current project'):
            S['_next_stage']='3 · Explore' if S.get('study') else '1 · Dataset selection';st.rerun()
    projects=repo.list_projects()
    st.subheader('Choose a saved project')
    if not projects:st.info('No saved ModelPractice projects yet.')
    else:
        by_id={p['id']:p for p in projects}
        selected=st.selectbox('Saved project',list(by_id),format_func=lambda key:by_id[key]['name']+' · '+by_id[key]['updated_utc'][:19]+' · '+key[:8],key='project_selected',help='Choose a project to inspect its saved versions or reopen it.')
        meta=by_id[selected]
        if meta['description']:st.write(meta['description'])
        with st.expander('Project storage details'):
            st.caption('Project folder: '+str(repo.repository_root()/selected))
        snapshots=repo.list_snapshots(selected)
        snapshot_id=None
        if snapshots:
            by_snapshot={snap['id']:snap for snap in snapshots}
            snapshot_id=st.selectbox('Saved workflow',list(by_snapshot),format_func=lambda key:by_snapshot[key]['created_utc'][:26]+' · '+by_snapshot[key]['reason']+' · '+key[-8:],key='project_snapshot',help='Choose a snapshot to restore its dataset, settings and results.')
            with st.expander('Objects in this workflow'):
                st.dataframe(by_snapshot[snapshot_id]['inventory'],hide_index=True,width='stretch')
        a,b=st.columns(2)
        if a.button('Open selected project',type='primary'):
            try:
                if S.get('project') and S.project['id']!=selected and not save_project('Before switching projects'):return
                meta,state=repo.load_snapshot(selected,snapshot_id)
                activate_project(meta,state)
            except Exception as error:st.error('Could not open project: '+str(error))
        if b.button('Delete selected project',help='Permanently deletes this project and all its saved data, workflows, models, and activity log.'):
            try:
                repo.delete_project(selected)
                if S.get('project') and S.project['id']==selected:
                    for key in list(S):
                        if key != repo.SESSION_DIRECTORY and not key.startswith('_test_'):del S[key]
                st.rerun()
            except (ValueError,OSError) as error:st.error(str(error))
        st.caption('Deletion is permanent and removes all datasets, workflows, models, and the activity log for this project.')


def activity_panel():
    S=st.session_state
    st.markdown('**Recent activity**')
    if not S.get('project'):
        st.caption('Create or open a project to view its activity log.')
        return
    try:
        entries=repo.activity_entries(S.project['id'])
        st.download_button('Download activity log', repo.activity_text(S.project['id']).encode('utf-8'),
                           'activity.log', 'text/plain', on_click='ignore', icon=':material/download:',
                           help='Download the full timestamped history for this project.')
        with st.container(height=300):
            items=[]
            for entry in reversed(entries[-15:]):
                timestamp=escape(entry['time'][:19].replace('T',' ')+' UTC')
                message=escape(entry['message'])
                items.append(f'<div style="margin:0 0 7px;line-height:1.3;font-size:12px;overflow-wrap:anywhere"><span style="font-size:10px;opacity:0.65">{timestamp}</span><br>{message}</div>')
            st.markdown('<div aria-label="Recent project activity">'+''.join(items)+'</div>',unsafe_allow_html=True)
        st.caption('Latest 15 actions · full history saved as activity.log in the project folder.')
    except (OSError,ValueError) as error:st.warning('Could not read the activity log: '+str(error))
