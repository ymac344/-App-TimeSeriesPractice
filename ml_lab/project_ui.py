"""ModelPractice project chooser and local repository browser."""
from datetime import datetime, timedelta, timezone
from html import escape
import os
from ml_lab.portable import read_project, STATE_KEYS
import streamlit as st
from ml_lab import repository as repo
from ml_lab.progress import available_stages, restore_progress



EST = timezone(timedelta(hours=-5), 'EST')


def sidebar_time(timestamp):
    instant = datetime.fromisoformat(timestamp)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(EST).strftime('%Y-%m-%d %H:%M:%S %Z')


def save_indicator(state):
    if state.get('_resave_needed') or state.get('project_save_error'):
        label, symbol, color = 'Save again to include changes', '↻', '#B65C00'
    elif state.get('project_last_save'):
        label, symbol, color = 'Workflow saved', '✓', '#00866A'
    else:
        return
    st.markdown(
        f'<span role="img" aria-label="{label}" title="{label}" '
        f'style="color:{color};font-size:1.5rem;font-weight:700;cursor:help">{symbol}</span>',
        unsafe_allow_html=True,
    )


def save_project(reason='Saved manually'):
    S=st.session_state
    if not S.get('project'):return False
    try:
        details=S.get('draft_controls',{}).get('project',{})
        if details:
            name=details.get('details_name',S.project['name'])
            description=details.get('details_description',S.project['description'])
            S.project=repo.update_details(S.project['id'],name,description)
            S.draft_controls.pop('project')
        state={key:S[key] for key in STATE_KEYS if key in S}
        snapshot=repo.save_snapshot(S.project['id'],state,reason)
        S.pop('_draft_dirty',None)
        if reason in ('Manual workflow snapshot','Saved manually','Updated project details','Exported project ZIP'):
            S['_resave_needed']=False
        elif not reason.startswith('Moved to '):
            S['_resave_needed']=True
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
    if meta.get("latest_snapshot"):S.project_last_save=meta["updated_utc"]
    for key,value in (state or {}).items():S[key]=value
    restore_progress(S)
    S['_next_stage']=available_stages(S)[-1]
    st.rerun()


def reset_project():
    """Return to a blank workspace without deleting local projects."""
    S=st.session_state
    for key in list(S):
        if key!=repo.SESSION_DIRECTORY and not key.startswith('_test_'):
            del S[key]
    S['_next_stage']='Project details'
    st.rerun()


def repository_page():
    S=st.session_state
    project=S.get('project')
    st.header('Project details')
    if project:
        with st.container(border=True):
            st.text_input('Project name',value=project['name'],key='details_name',help='Name shown in the sidebar and on exports.')
            st.text_area('Project description (optional)',value=project['description'],key='details_description',help='Describe the dataset and the question you want to answer.')
            update=st.button('Save project details')
        if update and save_project('Updated project details'):st.rerun()
        if st.button('Continue current project',type='primary'):
            S['_next_stage']=available_stages(S)[-1]
            st.rerun()
        st.caption('Download a project ZIP from the sidebar before resetting if you want to resume this work later.')
        if st.button('Reset and start a new project',help='Clear the active workspace and return to the start screen. Saved local projects stay on disk.'):
            reset_project()
    else:
        st.caption('Start a new project or resume from a ModelPractice ZIP.')
        action=st.radio('How would you like to start?', ['Create new project','Load project'],horizontal=True,
                        key='project_action',help='Create an empty workspace or reopen an exported project.')
        if action=='Create new project':
            with st.form('create_project_form'):
                name=st.text_input('Project name',help='Name shown in the sidebar and on exports.')
                description=st.text_area('Project description (optional)',help='Describe the dataset and the question you want to answer.')
                create=st.form_submit_button('Create project',type='primary')
            if create:
                try:activate_project(repo.create_project(name,description))
                except (ValueError,OSError) as error:st.error(str(error))
        else:
            load_panel()
    if project:
        with st.expander('Load another project from ZIP'):
            load_panel()
    if os.environ.get('ML_LAB_PROJECTS_DIR') and repo.list_projects():
        with st.expander('Saved local projects'):
            existing_project_panel()


def load_panel():
    upload=st.file_uploader('Project ZIP',type=['zip'],max_upload_size=200,
                            help='Select the complete ZIP generated by ModelPractice. Models are refitted from saved settings.')
    if st.button('Load project',type='primary',disabled=upload is None):
        try:
            with st.spinner('Reading project and rebuilding fitted models…'):
                details,state=read_project(upload.getvalue())
                meta=repo.create_project(details['name'],details['description'],details.get('activity'))
                try:
                    snapshot=repo.save_snapshot(meta['id'],state,'Loaded project from ZIP')
                except Exception:
                    repo.delete_project(meta['id'])
                    raise
                meta.update(latest_snapshot=snapshot['id'],updated_utc=snapshot['created_utc'])
                activate_project(meta,state)
        except Exception as error:
            st.error('Could not load this project. Choose an intact ModelPractice ZIP. '+str(error)[:240])


def existing_project_panel():
    S=st.session_state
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
        with st.container(height=300):
            items=[]
            for entry in reversed(entries[-15:]):
                timestamp=escape(sidebar_time(entry['time']))
                message=escape(entry['message'])
                items.append(f'<div style="margin:0 0 7px;line-height:1.3;font-size:12px;overflow-wrap:anywhere"><span style="font-size:10px;opacity:0.65">{timestamp}</span><br>{message}</div>')
            st.markdown('<div aria-label="Recent project activity">'+''.join(items)+'</div>',unsafe_allow_html=True)
        st.caption('Latest 15 actions')
    except (OSError,ValueError) as error:st.warning('Could not read the activity log: '+str(error))
