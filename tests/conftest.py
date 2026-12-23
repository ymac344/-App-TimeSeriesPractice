import pytest

@pytest.fixture(autouse=True)
def isolated_project_repository(tmp_path,monkeypatch):
    monkeypatch.setenv('ML_LAB_PROJECTS_DIR',str(tmp_path/'projects'))
