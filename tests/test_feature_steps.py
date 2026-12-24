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
    for file in [root/"explanatory_app.py", root/"serve_model.py", root/"ml_lab/monitoring.py", *(root/"ml_lab").glob("*ui.py")]:
        for call in ast.walk(ast.parse(file.read_text())):
            if isinstance(call, ast.Call) and getattr(call.func, "attr", "") in widgets:
                assert any(k.arg == "help" for k in call.keywords), (file, call.lineno)


def test_date_parts_and_training_only_replacement():
    spec = dict(missing="Most frequent", steps=[], date_parts={
        "Year": "Numerical", "Month": "Binary", "Day of week": "Numerical", "Day of month": "Ignored"})
    builder = FeatureSteps([], ["when"], {"when": spec}, [])
    builder.fit(pd.DataFrame({"when": ["2024-01-01", "2024-01-01", "2024-01-02"]}))
    out = builder.transform(pd.DataFrame({"when": ["bad date", "2023-12-31"]}))
    assert out.when_year.tolist() == [2024, 2023]
    assert out.when_day_of_week.tolist() == [1, 7]
    assert "when_day_of_month" not in out
    assert sum(out[f"when_month_bit{i}"]*2**i for i in range(4)).tolist() == [1,12]


@pytest.mark.parametrize("evaluation", ["Validation set", "Cross-validation"])
def test_missing_exclusion_stays_aligned(evaluation):
    from ml_lab.artifacts import predict_batch
    from ml_lab.feature_steps import filtered_study
    frame = pd.DataFrame({"day": pd.date_range("2023-01-01", periods=100).astype(str),
                          "x": np.arange(100.), "target": np.arange(100.)*2})
    frame.loc[::6, "x"] = np.nan
    frame.loc[::7, "day"] = "invalid"
    study = split_study(frame, "target", "Regression", evaluation=evaluation, folds=3)
    cfg = default_config(study)
    cfg.update(graph=None,feature_rules={"x":dict(missing="Exclude row",steps=["Standard"]),
               "day":dict(missing="Exclude row",steps=[], date_parts={"Day of month":"Numerical"})},
               formulas=[])
    filtered = filtered_study(study,cfg,("train","val","test"))
    for part in ("train","val","test"):
        expected = [i for i in study[part] if i%6 and i%7]
        assert list(filtered[part]) == expected
    run=train_search(study,cfg,'Linear / logistic',{'alpha':[.1]})
    final=final_fit(study,run)
    meta=manifest(study,final)
    assert meta["test_rows"] == len(filtered["test"])
    np.testing.assert_array_equal(final["test_ids"], filtered["test"])
    model, saved = load_bundle(export_bundle(final["pipeline"],meta))
    batch = predict_batch(model,saved,frame.iloc[study["test"]])
    assert list(batch.index) == list(filtered["test"])
    np.testing.assert_allclose(batch.prediction, final["predictions"])
    assert len(study["test"]) == 20


def test_binary_mapping_missing_values_and_unseen_labels():
    rule = dict(kind="Binary", levels=["No", "Yes"], missing="Most frequent", steps=[])
    builder = FeatureSteps([], ["flag"], {"flag": rule},
        [dict(name="bonus", formula="[flag] * 5", missing="Zero", steps=[])])
    builder.fit(pd.DataFrame({"flag": ["Yes", "No", "Yes", None]}))
    out = builder.transform(pd.DataFrame({"flag": ["No", None, "Yes", "No"]}))
    assert out.flag.tolist() == [0, 1, 1, 0]
    assert out.bonus.tolist() == [0, 5, 5, 0]
    with pytest.raises(ValueError, match="unexpected binary value"):
        builder.transform(pd.DataFrame({"flag": ["Maybe"]}))
    rule.update(levels=["0", "1"], missing="Keep missing")
    raw = pd.DataFrame({"flag": [0., 1., np.nan]})
    np.testing.assert_allclose(builder.fit_transform(raw).flag, raw.flag)
    rule.update(levels=["No", "Yes", "Maybe"])
    with pytest.raises(ValueError, match="exactly two"):
        builder.fit(raw)


def test_temporal_sort_multiple_lags_and_batch_history():
    cfg = {"day":dict(input_only=True, steps=[],missing="Keep missing")}
    for source, periods in [("price",1),("volume",2)]:
        cfg[source] = dict(steps=[], missing="Keep missing",
                           lag=dict(time="day", name=f"{source}_lag_{periods}", kind="Numeric",
                                    periods=periods, steps=[], missing="Keep missing"))
    builder = FeatureSteps(["price","volume"], ["day"], cfg, [])
    train = pd.DataFrame({"day":["2025-02-10","2025-01-01","2025-02-05"],
                          "price":[50,10,30], "volume":[5,1,3]},index=[7,3,4])
    preview = builder.fit_transform(train)
    np.testing.assert_allclose(preview.price_lag_1,[30,np.nan,10],equal_nan=True)
    np.testing.assert_allclose(preview.volume_lag_2,[1,np.nan,np.nan],equal_nan=True)
    pd.testing.assert_frame_equal(preview,builder.transform(train))
    new = pd.DataFrame({"day":["2025-04-01","2025-02-01"],"price":[80,20],"volume":[8,2]})
    scored=builder.transform(new)
    assert scored.price_lag_1.tolist()==[50,10]
    assert scored.volume_lag_2.iloc[0]==3
    assert np.isnan(scored.volume_lag_2.iloc[1])
    with pytest.raises(ValueError,match="valid date"):
        builder.transform(new.assign(day="invalid"))


def test_lags_match_composite_ids_and_do_not_jump_over_missing_periods():
    from ml_lab.feature_steps import lag_preview
    rules = {c: dict(input_only=True, steps=[], missing="Keep missing") for c in ["week","sku","store","price"]}
    rules["price"]["lag"] = dict(time="week",match=["sku","store"],name="prior",periods=1,
                                 kind="Numeric",steps=[],missing="Keep missing")
    raw = pd.DataFrame({"week":[3,1,1,2,1,2,3], "sku":["A","A","B","B","A","A","A"],
                        "store":[1,1,1,1,2,2,2], "price":[13,11,31,32,21,22,23]})
    builder = FeatureSteps(["price","week"],["sku","store"],rules,[])
    preview = builder.fit_transform(raw)
    np.testing.assert_allclose(preview.prior,[np.nan,np.nan,np.nan,31,np.nan,21,22],equal_nan=True)
    history,counts = lag_preview(builder.fitted_,rules)
    assert counts == {"prior":3}
    assert history.week.is_monotonic_increasing
    assert history["Matched period (lag 1)"].notna().sum() == 3
    batch = pd.DataFrame({"week":[4,4,4,4], "sku":["A","A","B","C"], "store":[2,1,1,1], "price":[24,14,34,41]})
    np.testing.assert_allclose(builder.transform(batch).prior,[23,13,np.nan,np.nan],equal_nan=True)
    with pytest.raises(ValueError,match="duplicate combinations"):
        builder.transform(pd.concat([batch,batch]))
    with pytest.raises(ValueError,match="missing matching values"):
        builder.transform(batch.assign(sku=None))
    with pytest.raises(ValueError,match="duplicate combinations"):
        clone(builder).fit(pd.concat([raw,raw.iloc[:1]]))


def test_duplicate_id_and_period_across_splits_rejected():
    df = pd.DataFrame({"week":np.arange(60),"sku":["A"]*60,"price":np.arange(60),"y":np.arange(60)})
    study = split_study(df,"y","Regression",split_strategy="Sequential")
    cfg = default_config(study)
    cfg.update(graph=None,feature_rules={c:dict(missing="Keep missing", steps=[]) for c in ["week","sku","price"]},formulas=[])
    cfg["feature_rules"]["price"]["lag"] = dict(time="week",match=["sku"],name="lag",periods=1,
                                              kind="Numeric",steps=[],missing="Median")
    validate_config(study,cfg)
    study["data"].loc[59,"week"] = 1
    with pytest.raises(ValueError,match="duplicate combinations"):
        validate_config(study,cfg)


@pytest.mark.parametrize("evaluation", ["Validation set", "Cross-validation"])
def test_cumulative_lags_exclude_incomplete_rows_without_losing_history(evaluation):
    from ml_lab.artifacts import predict_batch
    from ml_lab.feature_steps import filtered_study
    from ml_lab.archive import build_archive
    from ml_lab.portable import read_project
    from io import BytesIO
    from zipfile import ZipFile

    frame = pd.DataFrame({"week": np.arange(100), "price": np.arange(100, dtype=float), "y": np.arange(100)})
    frame.loc[8, "price"] = np.nan
    study = split_study(frame, "y", "Regression", split_strategy="Sequential", evaluation=evaluation)
    cfg = default_config(study)
    rules = {c: dict(input_only=True, steps=[], missing="Keep missing") for c in ("week", "price")}
    rules["price"]["lag"] = dict(time="week", match=[], name="price_lag_2", periods=2,
                                 cumulative=True, kind="Numeric", steps=[], missing="Exclude row")
    cfg.update(graph=None, feature_rules=rules, formulas=[])
    split = filtered_study(study, cfg, ("train", "val", "test"))
    assert set(study["train"]) - set(split["train"]) == {0, 1, 9, 10}
    np.testing.assert_array_equal(split["val"], study["val"])
    np.testing.assert_array_equal(split["test"], study["test"])
    run = train_search(study, cfg, "Linear / logistic", {})
    run.update(id="R01", label="Test", note="")
    builder = run["pipeline"].named_steps["features"]
    assert list(builder.get_feature_names_out()) == ["price_lag_1", "price_lag_2"]
    values = builder.transform(frame.iloc[[2, 11]])
    assert values.values.tolist() == [[1, 0], [10, 9]]
    assert len(builder.fitted_["lag_history"]["week"]) == len(study["train"])
    final = final_fit(study, run)
    meta = manifest(study, final)
    model, _ = load_bundle(export_bundle(final["pipeline"], meta))
    assert model.named_steps["features"].transform(frame.iloc[[80]]).values.tolist() == [[79, 78]]
    new = pd.DataFrame({"week":[80,81,82,83], "price":[np.nan,81.,82.,83.]})
    scored = predict_batch(model, meta, new)
    assert list(scored.index) == [0, 3]
    assert "price_lag_1" not in scored
    assert predict_batch(model, meta, frame.iloc[[0]]).empty
    state = dict(study=study, config=cfg, source_data=frame, runs=[run], final=final)
    payload, notes = build_archive({"name": "Lag test"}, state, [], {})
    assert not notes
    with ZipFile(BytesIO(payload)) as z:
        train = pd.read_csv(z.open("data/preprocessed/train.csv"))
        test = pd.read_csv(z.open("data/preprocessed/test.csv"))
        assert list(train.study_row) == list(split["train"])
        assert list(train.price_lag_2[:2]) == [0, 1]
        assert list(test.price_lag_1[:2]) == [79, 80]
    _, restored=read_project(payload)
    np.testing.assert_allclose(restored["final"]["pipeline"].predict(frame.iloc[study["test"]]), final["predictions"])
