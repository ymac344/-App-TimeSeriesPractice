import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC

from ml_lab.inspection import dependence, response, shap_importance


def test_linear_shap_matches_exact_contributions_and_dependence():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "other": [1.0, 0.0, 0.0, 1.0]})
    model = LinearRegression().fit(train, 2 * train.x + train.other)
    sample = train.iloc[[0, 3]]
    importance = shap_importance(model, train, sample, None, 42).set_index("Feature")
    np.testing.assert_allclose(
        importance.loc[["x", "other"], "Mean absolute SHAP"], [3, 0.5]
    )
    curve = dependence(model, sample, "x", None, True)
    np.testing.assert_allclose(curve["Average output"], [1, 7])
    assert list(sample.x) == [0, 3]


def test_svm_decision_score_explains_either_class():
    frame = pd.DataFrame({"x": [-3.0, -2.0, 1.0, 2.0]})
    model = SVC().fit(frame, ["low", "low", "high", "high"])
    scores = response(model, frame, 1)
    np.testing.assert_allclose(response(model, frame, 0), -scores)
    assert np.all(model.classes_[(scores > 0).astype(int)] == model.predict(frame))
