from streamlit.testing.v1 import AppTest


def test_public_projects_are_session_scoped(monkeypatch):
    monkeypatch.delenv("ML_LAB_PROJECTS_DIR", raising=False)
    script = """
import streamlit as st
from ml_lab import repository as repo
if st.button("Create"):
    repo.create_project("First session")
st.text(str(repo.repository_root()))
st.text(str(len(repo.list_projects())))
"""
    first = AppTest.from_string(script).run(timeout=30)
    first.button[0].click().run()
    first.run()
    second = AppTest.from_string(script).run(timeout=30)
    assert not first.exception and not second.exception
    assert first.text[0].value != second.text[0].value
    assert first.text[1].value == "1"
    assert second.text[1].value == "0"
