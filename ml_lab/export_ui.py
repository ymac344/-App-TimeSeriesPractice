"""Export the current project as a readable, reloadable archive."""

import re

import streamlit as st

from ml_lab import repository as repo
from ml_lab.archive import build_archive
from ml_lab.project_ui import STATE_KEYS, save_project


def exported():
    save_project("Exported project ZIP")


def archive_bytes(project, work, activity, plots):
    """Build on the download thread without accessing Streamlit session state."""
    return build_archive(project, work, activity, plots)[0]


def archive_controls():
    state = st.session_state
    project = state.project.copy()
    details = state.get("draft_controls", {}).get("project", {})
    for field in ("name", "description"):
        if "details_" + field in details:
            project[field] = details["details_" + field].strip()
    if not 1 <= len(project["name"]) <= 120:
        st.warning("Enter a project name of 1–120 characters before downloading.")
        return
    work = {k: state[k] for k in STATE_KEYS if k in state}
    plots = state.get("report_plots", {}).copy()
    activity = repo.activity_entries(project["id"])
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", project["name"]).strip("_") or "project"
    st.download_button(
        "Download project ZIP",
        data=lambda: archive_bytes(project, work, activity, plots),
        file_name=name + "_ModelPractice.zip",
        mime="application/zip",
        key="sidebar_download_zip",
        width="stretch",
        on_click=exported,
        type="secondary",
        help="Save and download a private backup with your data (including test labels), settings, results, plots, preprocessing code and activity log. Open report.xlsx to review your work or select the complete ZIP in Project details → Load project to resume.",
    )
