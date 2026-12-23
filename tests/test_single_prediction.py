from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ml_lab import repository
from ml_lab.engine import default_config, final_fit, split_study
from ml_lab.prediction_ui import comparison_chart
from ml_lab.search import train_search

APP = Path(__file__).resolve().parents[1] / "app.py"


def frozen_example(task):
    n = 90
    frame = pd.DataFrame(
        {
            "price": np.arange(n, dtype=float),
            "sku": ["A", "B", "C"] * 30,
            "sale": ["yes", "no"] * 45,
            "day": pd.date_range("2025-01-01", periods=n).astype(str),
        }
    )
    frame["target"] = frame.price * 3 if task == "Regression" else np.where(frame.price % 3 == 0, "A", "B")
    study = split_study(frame, "target", task)
    cfg = default_config(study)
    cfg.update(
        graph=None,
        feature_rules={
            "price": dict(missing="Exclude row", steps=["Standard"]),
            "sale": dict(kind="Binary", levels=["no", "yes"], missing="Zero", steps=[]),
            "day": dict(date_parts={"Month": "Numerical"}, missing="Most frequent", steps=[]),
            "sku": dict(missing="Most frequent", steps=["One-hot"]),
        },
        formulas=[],
    )
    run = train_search(study, cfg, "Linear / logistic", {})
    run.update(id="R01", label="Test", note="")
    final = final_fit(study, run)
    final["reasoning"] = ""
    return dict(
        study=study,
        config=cfg,
        source_data=frame,
        selected_data=frame,
        runs=[run],
        final=final,
        completed_steps=["project", "dataset", "split", "explore", "pipeline", "train", "final"],
    )


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("task", ["Regression", "Classification"])
def test_single_prediction_and_row_loading(task):
    state = frozen_example(task)
    project = repository.create_project("Single")
    repository.save_snapshot(project["id"], state, "Frozen")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    click(at, "Open selected project")
    assert at.sidebar.radio[0].value == "8 · Predict"
    assert [t.label for t in at.tabs] == ["Single observation", "Batch prediction"]
    assert len(at.get("plotly_chart")) == 4
    at.number_input(key="pred_one_row").set_value(7)
    click(at, "Load observation")
    assert at.number_input(key="pred_one_field_0").value == 6.0
    assert at.selectbox(key="pred_one_field_1").value == "A"
    assert at.selectbox(key="pred_one_field_2").value == "yes"
    assert at.text_input(key="pred_one_field_3").value == "2025-01-07"
    click(at, "Predict observation")
    single = at.session_state["single_result"]
    assert "target" not in single["inputs"]
    raw = state["source_data"].iloc[[6]]
    model = state["final"]["pipeline"]
    assert single["prediction"] == model.predict(raw)[0]
    if task == "Classification":
        np.testing.assert_allclose(list(single["probabilities"].values()), model.predict_proba(raw)[0])
    assert "predict" in at.session_state["completed_steps"]
    assert len(at.sidebar.radio[0].options) == 10
    assert len(at.metric) == 1
    at.number_input(key="pred_one_field_0").set_value(128.0).run()
    assert not at.metric
    assert any("Outside the training range" in c.value for c in at.caption)
    click(at, "Predict observation")
    assert at.session_state["single_result"]["inputs"]["price"] == 128.0
    click(at, "Clear inputs")
    assert not at.metric
    assert at.number_input(key="pred_one_field_0").value is None
    next(b for b in at.button if b.label == "Predict observation").click().run()
    assert any("excludes this row" in e.value for e in at.error)


def test_histograms_and_rare_category():
    numeric, summary = comparison_chart(pd.Series([0, 1, 2, 3, np.nan]), 1, "Numeric")
    assert sum(numeric.data[0].y) == 4
    assert numeric.layout.shapes[0].x0 == 1
    assert "50.000%" in summary
    category, summary = comparison_chart(pd.Series(list("abcdefghijk")), "k", "Categorical")
    assert "k" in category.layout.xaxis.ticktext
    assert sum(category.data[0].y) == 11
    assert "9.091%" in summary
    _, summary = comparison_chart(pd.Series(["a", "b"]), "unseen", "Categorical")
    assert "absent" in summary
