"""Export the current project as a readable, reloadable archive."""

import re
import streamlit as st
from ml_lab import repository as repo
from ml_lab.archive import build_archive
from ml_lab.project_ui import STATE_KEYS, save_project
from ml_lab.progress import complete


def exported():
    state = st.session_state
    if "predict" in state.completed_steps:
        complete(state, "export")
    save_project("Exported project ZIP")


def archive_bytes(project, work, activity, plots):
    """Build on the download thread without accessing Streamlit session state."""
    return build_archive(project, work, activity, plots)[0]


def export_page():
    state = st.session_state
    st.header("9 · Export your work")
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
    st.warning(
        "This ZIP includes your data and any test labels. Keep it private. Download before leaving or refreshing the session."
    )
    if not state.get("study"):
        st.info("Create a study to include train and test files and preprocessing code.")
    archive_controls()


def archive_controls(sidebar=False):
    state = st.session_state
    location = "sidebar" if sidebar else "export"
    project = state.project.copy()
    details = state.get("draft_controls", {}).get("project", {})
    for field in ("name", "description"):
        if "details_" + field in details:
            project[field] = details["details_" + field].strip()
    if not 1 <= len(project["name"]) <= 120:
        st.warning("Enter a project name of 1–120 characters before downloading.")
        return
    work = {k: state[k] for k in STATE_KEYS if k in state}
    if "predict" in work["completed_steps"]:
        complete(work, "export")
    plots = state.get("report_plots", {}).copy()
    activity = repo.activity_entries(project["id"])
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", project["name"]).strip("_") or "project"
    st.download_button(
        "Download project ZIP",
        data=lambda: archive_bytes(project, work, activity, plots),
        file_name=name + "_ModelPractice.zip",
        mime="application/zip",
        key=f"{location}_download_zip",
        on_click=exported,
        type="secondary" if sidebar else "primary",
        help="Save the workflow and download a ZIP including your data and any test labels. Keep it private.",
    )
