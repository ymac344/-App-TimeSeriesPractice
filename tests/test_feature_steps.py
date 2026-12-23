import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from ml_lab.artifacts import export_bundle, load_bundle, manifest
from ml_lab.engine import default_config, final_fit, split_study, validate_config
from ml_lab.feature_steps import FeatureSteps, formula_values
from ml_lab.search import train_search


def test_per_feature_fitting_and_formula_order():
    raw = pd.DataFrame({"unit price": [1., 2., 3.], "qty": [2., 4., 6.], "zone": ["a", "b", None]})
    model = FeatureSteps(["unit price", "qty"], ["zone"], {
        "unit price": dict(missing="Median", steps=["Square", "Min–max"]),
        "qty": dict(missing="Zero", steps=["Standard"]),
        "zone": dict(missing="Most frequent", steps=["One-hot"])}, [
        dict(name="ratio", formula=r"\frac{[unit price]}{qty}", missing="Zero", steps=["Standard"]),
        dict(name="derived", formula=r"\sqrt{ratio^2} + 2 \times [unit price]", missing="Zero", steps=[])])
    fitted = clone(model).fit(raw)
    batch = pd.DataFrame({"unit price": [None, 5.], "qty": [None, 2.], "zone": ["unknown", None]}, index=[4, 7])
    out = fitted.transform(batch)
    assert out.index.equals(batch.index)
    np.testing.assert_allclose(out["unit price"], [3/8, 3])
    np.testing.assert_allclose(out["derived"], [4, 12.5])
    assert out.zone_a.tolist() == [0, 1]
    assert out.zone_b.tolist() == [0, 0]


@pytest.mark.parametrize("expression", ["target", "group", "x.__class__", "__import__('os')",
    "x +", "x[0]", "x + (2", "2", "x" * 501, "x; print(x)", r"\frac{x}"])
def test_formula_only_accepts_numeric_inputs_and_math(expression):
    with pytest.raises(ValueError):
        formula_values(expression, {"x": np.array([1., 2.])})


def test_fitted_pipeline_round_trip():
    frame = pd.DataFrame({"x": np.arange(90.), "label": ["a", "b"] * 45, "target": np.arange(90.)**2})
    study = split_study(frame, "target", "Regression", evaluation="Cross-validation", folds=3)
    cfg = default_config(study)
    cfg.update(graph=None, feature_rules={"x":dict(missing="Mean",steps=["Robust"]),
                    "label":dict(missing="Missing label", steps=["One-hot"])},
               formulas=[dict(name="squared",formula="x^{2}",missing="Median",steps=["Standard"])])
    run = train_search(study, cfg, "Linear / logistic", {"alpha": [0.1, 1.]})
    final = final_fit(study, run)
    model, meta = load_bundle(export_bundle(final["pipeline"], manifest(study, final)))
    assert meta["features"] == ["x", "label"]
    np.testing.assert_allclose(model.predict(frame[meta["features"]]), final["pipeline"].predict(frame))
    cfg["formulas"][0]["name"] = "target"
    with pytest.raises(ValueError, match="unique"):
        validate_config(study, cfg)


def test_data_entry_widgets_have_help():
    root = Path(__file__).resolve().parents[1]
    widgets = set("radio checkbox selectbox text_input text_area multiselect number_input file_uploader slider select_slider toggle pills date_input data_editor".split())
    for file in [root/"app.py", root/"serve_model.py", root/"ml_lab/monitoring.py", *(root/"ml_lab").glob("*ui.py")]:
        for call in ast.walk(ast.parse(file.read_text())):
            if isinstance(call, ast.Call) and getattr(call.func, "attr", "") in widgets:
                assert any(k.arg == "help" for k in call.keywords), (file, call.lineno)
