"""Download the current workflow as a notebook and the complete project log."""
import streamlit as st
from ml_lab import repository as repo
from ml_lab.notebook_export import build_notebook
from ml_lab.project_ui import STATE_KEYS, save_project
from ml_lab.progress import complete


def exported(kind):
    complete(st.session_state,'export')
    if save_project('Exported '+kind) and st.session_state.get('export_notebook'):
        st.session_state.export_notebook['snapshot']=st.session_state.project.get('latest_snapshot')


def export_page():
    S=st.session_state
    st.header('8 · Export your work')
    if not S.get('project'):
        st.info('Create or open a project first.')
        return
    st.subheader('Google Colab / Jupyter notebook')
    st.write('Download a documented notebook with the current workflow’s datasets, pipeline code, experiments, plots, saved results, and project history. It runs in Google Colab or Jupyter without importing this app’s Python files.')
    st.caption('The notebook includes data. Its setup cell installs the required packages; use a Python 3.12+ CPU runtime. Earlier workflow versions are summarized; open a previous version before exporting to reproduce that version. Models are refitted from saved settings, and full search reruns are optional.')
    if st.button('Generate Jupyter notebook',type='primary'):
        try:
            with st.spinner('Building the standalone notebook…'):
                state={key:S[key] for key in STATE_KEYS if key in S}
                history=[{key:entry[key] for key in ('id','created_utc','reason')} for entry in repo.list_snapshots(S.project['id'])]
                data=build_notebook(state,S.project,repo.activity_text(S.project['id']),history)
                S.export_notebook={'data':data,'project':S.project['id'],'snapshot':S.project.get('latest_snapshot')}
        except Exception as error:st.error('Could not generate notebook: '+str(error))
    notebook=S.get('export_notebook')
    if notebook and notebook['project']==S.project['id']:
        stale=notebook['snapshot']!=S.project.get('latest_snapshot')
        if stale:st.info('The project has changed since this notebook was generated. Generate it again to include the latest saved work.')
        st.download_button('Download Jupyter notebook (.ipynb)',notebook['data'],'ml_workflow.ipynb','application/x-ipynb+json',disabled=stale,on_click=exported,args=('Jupyter notebook',))
    st.link_button('Open Google Colab','https://colab.research.google.com/')
    st.caption('In Colab, choose File → Upload notebook, select the downloaded file, and run the setup cell first. If prompted, restart the session before running all cells.')
    st.subheader('Activity log')
    st.caption('The complete timestamped history of saved project actions, in a plain-text file.')
    st.download_button('Download activity log',repo.activity_text(S.project['id']).encode('utf-8'),'activity.log','text/plain',on_click=exported,args=('activity log',))
