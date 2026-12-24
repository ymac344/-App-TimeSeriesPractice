import json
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
    assert len(at.get("plotly_chart")) == 5
    at.number_input(key="pred_one_row").set_value(7)
    click(at, "Load observation")
    assert at.number_input(key="pred_one_field_0").value == 6.0
    assert at.selectbox(key="pred_one_field_1").value == "A"
    assert at.selectbox(key="pred_one_field_2").value == "yes"
    assert at.text_input(key="pred_one_field_3").value == "2025-01-07"
    click(at, "Predict observation")
    single = at.session_state["single_result"]
    assert "target" not in single["inputs"]
    plots = at.session_state["report_plots"]
    target = json.loads(next(v for k, v in plots.items() if "Training target" in k))
    marker = target["layout"]["shapes"][0]
    assert marker["line"]["dash"] == "dash"
    if task == "Regression":
        assert marker["x0"] == pytest.approx(single["prediction"])
    else:
        assert marker["x0"] == str(single["prediction"])
    averages = at.session_state["pred_training_averages"][2]
    assert list(averages.index) == list(state["study"]["train"])
    raw = state["source_data"].iloc[[6]]
    model = state["final"]["pipeline"]
    assert single["prediction"] == model.predict(raw)[0]
    if task == "Classification":
        np.testing.assert_allclose(list(single["probabilities"].values()), model.predict_proba(raw)[0])
    assert "predict" in at.session_state["completed_steps"]
    assert len(at.sidebar.radio[0].options) == 9
    assert len(at.metric) == 1
    at.number_input(key="pred_one_field_0").set_value(128.0).run()
    assert not at.metric
    assert any("Predict the observation to mark" in c.value for c in at.caption)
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
    assert "k" in category.layout.xaxis.categoryarray
    assert sum(category.data[0].y) == 11
    assert "9.091%" in summary
    _, summary = comparison_chart(pd.Series(["a", "b"]), "unseen", "Categorical")
    assert "absent" in summary


def test_training_averages_follow_histogram_bins_and_ignore_missing_values():
    x = pd.Series([10.0, 20.0, 10.0, 20.0, np.nan], index=[9, 5, 2, 1, 7])
    outcomes = pd.DataFrame(
        {"Observed": [2.0, 4.0, 6.0, 8.0, 90.0], "Predicted": [1.0, 3.0, 5.0, 7.0, 99.0]}, index=x.index
    )
    chart, _ = comparison_chart(x, 13.0, "Numeric", outcomes)
    assert list(chart.data[0].y) == [50, 50]
    assert list(chart.data[1].y) == [4.0, 6.0]
    assert list(chart.data[2].y) == [3.0, 5.0]
    assert chart.layout.shapes[0].x0 == 13.0
    labels = pd.Series(["A", "B", "A", "B", None], index=x.index)
    chart, _ = comparison_chart(labels, "C", "Categorical", outcomes)
    assert list(chart.data[0].y) == [50, 50, 0]
    np.testing.assert_allclose(chart.data[-1].y, [3.0, 5.0, np.nan])


def test_class_averages_without_probabilities():
    from sklearn.svm import SVC

    from ml_lab.prediction_ui import training_outcomes

    train = pd.DataFrame({"x": [1, 2, 3, 4], "class": ["a", "a", "b", "b"]})
    model = SVC().fit(train[["x"]], train["class"])
    rates = training_outcomes(model, train, "class", "a")
    assert list(rates["Observed share"]) == [1, 1, 0, 0]
    assert list(rates["Predicted share"]) == list(model.predict(train[["x"]]) == "a")

@pytest.mark.parametrize("kind", ["Numeric", "Binary"])
def test_indicator_frequencies_and_averages_use_discrete_categories(kind):
    x = pd.Series([1.0, 0.0, 1.0, 1.0, np.nan])
    outcomes = pd.DataFrame({"Observed": [3, 2, 6, 9, 99], "Predicted": [2, 1, 5, 8, 99]})
    fig, summary = comparison_chart(x, 1.0, kind, outcomes)
    assert fig.layout.xaxis.type == "category"
    assert list(fig.data[0].x) == ["0", "1"]
    assert list(fig.data[0].y) == [25, 75]
    assert list(fig.data[0].text) == ["1", "3"]
    assert fig.layout.yaxis.ticksuffix == "%"
    assert fig.layout.yaxis2.ticksuffix is None
    assert fig.layout.shapes[0].x0 == "1"
    assert list(fig.data[1].y) == [75]
    assert "75.000%" in summary
    assert list(fig.data[2].y) == [2, 6]
    assert list(fig.data[3].y) == [1, 5]
    assert all(t.mode == "markers" for t in fig.data[2:])
