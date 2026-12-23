"""Export the current project as a readable, reloadable archive."""

import re
import streamlit as st
from ml_lab import repository as repo
from ml_lab.archive import build_archive
from ml_lab.project_ui import STATE_KEYS, save_project
from ml_lab.progress import complete


def exported(backup):
    state = st.session_state
    if not backup:
        complete(state, "export")
    if save_project("Exported project ZIP"):
        state.export_zip["snapshot"] = state.project["latest_snapshot"]


def export_page():
    state = st.session_state
    st.header("8 · Export your work")
    if not state.get("project"):
        st.info("Create or load a project first.")
        return
    st.subheader("Project ZIP")
    st.write(
        "Open report.xlsx for the workflow, scores and plots. The ZIP also contains raw and preprocessed CSV files, Python preprocessing code and a project folder for reloading."
    )
    st.caption(
        "To resume, open Project details → Load project and select the entire ZIP. Only completed work is included in the report. Draft settings are preserved for editing."
    )
    archive_controls()


def archive_controls(backup=False):
    state = st.session_state
    st.warning(
        "This ZIP includes your data and any test labels. Keep it private. Download before leaving or refreshing the session."
    )
    if not state.get("study"):
        st.info("Create a study to include train and test files and preprocessing code.")
    if st.button("Generate project ZIP", type="primary"):
        try:
            with st.spinner("Preparing files and rendering plots…"):
                work = {k: state[k] for k in STATE_KEYS if k in state}
                content, notes = build_archive(
                    state.project,
                    work,
                    repo.activity_entries(state.project["id"]),
                    state.get("report_plots", {}),
                )
                state.export_zip = dict(
                    data=content, notes=notes, snapshot=state.project.get("latest_snapshot")
                )
        except Exception as error:
            st.error("Could not generate the ZIP. " + str(error))
    archive = state.get("export_zip")
    if archive:
        stale = archive["snapshot"] != state.project.get("latest_snapshot")
        if stale:
            st.info("The project has changed. Generate a new ZIP for the latest work.")
        for message in archive["notes"]:
            st.warning(message)
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", state.project["name"]).strip("_") or "project"
        st.download_button(
            "Download project ZIP",
            archive["data"],
            name + "_ModelPractice.zip",
            "application/zip",
            disabled=stale,
            on_click=exported,
            args=(backup,),
        )
