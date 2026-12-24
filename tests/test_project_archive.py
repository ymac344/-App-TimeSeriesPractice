import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import openpyxl
import pandas as pd
import pytest

from ml_lab.archive import build_archive
from ml_lab.engine import default_config, final_fit, split_study
from ml_lab.missing import apply_study_markers
from ml_lab.portable import read_project
from ml_lab.sample import sample_data
from ml_lab.search import train_search


def example(mode="Validation set", builder="features"):
    frame = sample_data(110)
    frame.loc[0, "feature_1"] = -999
    frame.loc[2, "category"] = "=Unsafe"
    study = split_study(frame, "target", "Regression", evaluation=mode)
    study = apply_study_markers(study, {"all": ["-999"]})
    cfg = default_config(study)
    if builder == "features":
        cfg.update(
            graph=None,
            feature_rules={
                "feature_1": dict(missing="Exclude row", steps=["Standard"]),
                "feature_2": dict(missing="Median", steps=["Square"]),
                "category": dict(missing="Most frequent", steps=["One-hot"]),
            },
            formulas=[dict(name="total", formula="feature_1 + feature_2", missing="Zero", steps=[])],
        )
    elif builder == "quick":
        cfg.update(graph=None, encoding="One-hot", imputation="median", scaling="Standard")
    return dict(
        study=study,
        config=cfg,
        selected_data=frame,
        source_data=frame,
        draft_controls={"split": {"split_dedup": True}},
        runs=[],
    )


@pytest.mark.parametrize(
    "mode,builder",
    [("Validation set", "features"), ("Cross-validation", "quick"), ("Validation set", "graph")],
)
def test_portable_preprocessing(tmp_path, mode, builder):
    state = example(mode, builder)
    data, notes = build_archive({"name": "Test"}, state, [], {})
    assert not notes
    with ZipFile(io.BytesIO(data)) as z:
        assert ("data/preprocessed/validation.csv" in z.namelist()) == (mode == "Validation set")
        assert ("data/raw/validation.csv" in z.namelist()) == (mode == "Validation set")
        assert b"'=Unsafe" in z.read("data/raw/source.csv")
        assert z.read("LICENSE") == (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
        z.extractall(tmp_path)
    folder = tmp_path / "data" / "preprocessed"
    expected = {path.name: pd.read_csv(path) for path in folder.glob("*.csv")}
    for path in folder.glob("*.csv"):
        path.unlink()
    subprocess.run([sys.executable, "-E", "preprocess.py"], cwd=tmp_path, check=True)
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(frame, pd.read_csv(folder / name))
    assert len(expected["all_rows.csv"]) == (109 if builder == "features" else 110)
    if builder == "features":
        assert abs(expected["train.csv"]["feature_1"].mean()) < 1e-10
    meta, restored = read_project(data)
    assert restored["draft_controls"] == state["draft_controls"]
    pd.testing.assert_frame_equal(state["study"]["data"], restored["study"]["data"])


def test_locked_project_and_report():
    state = example()
    run = train_search(state["study"], state["config"], "Linear / logistic", {"alpha": [0.1, 1.0]})
    run.update(id="R01", label="Best", note="=Unsafe")
    state["runs"] = [run]
    state["final"] = final_fit(state["study"], run)
    state["final"]["reasoning"] = "Strong validation result"
    state["completed_steps"] = ["project", "dataset", "split", "pipeline", "train", "final"]
    data, notes = build_archive({"name": "Forecast", "description": "Original"}, state, [], {})
    assert not notes
    meta, loaded = read_project(data)
    assert meta["frozen"] and meta["description"] == "Original"
    assert loaded["final"]["candidate"] is loaded["runs"][0]
    assert loaded["runs"][0]["val_metrics"] == run["val_metrics"]
    test = loaded["study"]["data"].iloc[loaded["final"]["test_ids"]]
    np.testing.assert_allclose(loaded["final"]["pipeline"].predict(test), state["final"]["predictions"])
    with ZipFile(io.BytesIO(data)) as z:
        book = openpyxl.load_workbook(io.BytesIO(z.read("report.xlsx")))
    assert {
        "Training statistics",
        "Models",
        "Transformations",
        "Evaluation",
        "Candidates",
        "Hyperparameters",
        "Final test",
    } <= set(book.sheetnames)
    assert book["Models"]["D4"].data_type == "s"


def test_reload_rejects_unsafe_paths_and_extra_state():
    data, _ = build_archive({"name": "Blank"}, {}, [], {})
    for mode in ("path", "state"):
        output = io.BytesIO()
        with ZipFile(io.BytesIO(data)) as source, ZipFile(output, "w") as dest:
            for name in source.namelist():
                contents = source.read(name)
                if mode == "state" and name == "project/workflow.json":
                    contents = json.dumps({"map": {"project": {"map": {"id": "unexpected"}}}})
                dest.writestr(name, contents)
            if mode == "path":
                dest.writestr("../other.txt", b"")
        with pytest.raises(ValueError):
            read_project(output.getvalue())


def test_reloaded_project_preserves_activity_and_plots():
    from PIL import Image
    from unittest.mock import patch
    from ml_lab import repository

    output = io.BytesIO()
    Image.new("RGB", (850, 460), "white").save(output, format="PNG")
    activity = [dict(time="2026-01-01", message="Original study")]
    with patch("ml_lab.archive.render_plots", return_value=[("Histogram", output.getvalue())]):
        data, _ = build_archive({"name": "History"}, example(), activity, {})
    meta, state = read_project(data)
    project = repository.create_project(meta["name"], meta["description"], meta["activity"])
    repository.save_snapshot(project["id"], state, "Loaded project from ZIP")
    entries = repository.activity_entries(project["id"])
    assert entries[0] == activity[0]
    exported, notes = build_archive(project, state, entries, {})
    assert not notes
    with ZipFile(io.BytesIO(exported)) as z:
        assert z.read("activity.log").decode("utf-8") == repository.activity_text(project["id"])
        assert b"Original study" in z.read("activity.log")
        assert b"Loaded project from ZIP" in z.read("activity.log")
        assert z.read("plots/figure_01.png") == output.getvalue()
        book = openpyxl.load_workbook(io.BytesIO(z.read("report.xlsx")))
        assert len(book["Plots"]._images) == 1
        assert any(cell.hyperlink for cell in book["Overview"]["A"])


def test_sequential_order_round_trip():
    frame = sample_data(80)
    order = [{"column": "category", "ascending": True}, {"column": "feature_2", "ascending": False}]
    study = split_study(frame, "target", "Regression", split_strategy="Sequential", sort_order=order)
    state = dict(study=study, config=default_config(study), selected_data=frame, source_data=frame, runs=[])
    payload, notes = build_archive({"name": "Ordered"}, state, [], {})
    assert not notes
    _, restored = read_project(payload)
    assert restored["study"]["sort_order"] == order
    with ZipFile(io.BytesIO(payload)) as z:
        report = openpyxl.load_workbook(io.BytesIO(z.read("report.xlsx")))
        assert ("Sort order", "category (increasing) → feature_2 (decreasing)") in list(report["Overview"].values)
        for key, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
            raw = pd.read_csv(z.open(f"data/raw/{name}.csv"))
            np.testing.assert_array_equal(raw["study_row"], study[key])
            np.testing.assert_array_equal(restored["study"][key], study[key])
