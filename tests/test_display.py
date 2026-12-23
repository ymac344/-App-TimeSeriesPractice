from unittest.mock import patch

import pandas as pd
import plotly.express as px

from ml_lab.display import dataframe, plot, summary_html


def test_summary_explains_each_row_and_escapes_uploaded_text():
    frame = pd.DataFrame({"x": [1.23456, 2.0, None], "<b>label</b>": ["<img>", "<img>", "b"]})
    html = summary_html(frame)
    assert html.count("<span tabindex=") == len(frame.describe(include="all")) == 11
    assert "training data only" in html and "Median." in html
    assert "<td>1.617</td>" in html and "<td>2</td>" in html
    assert "<td>—</td>" in html
    assert "&lt;img&gt;" in html and "&lt;b&gt;label&lt;/b&gt;" in html
    assert "<img>" not in html and "<b>label" not in html


def test_precision_is_display_only():
    frame = pd.DataFrame({"score": [0.123456], "count": [3]})
    with patch("ml_lab.display.st.dataframe") as render:
        dataframe(frame)
        config = render.call_args.kwargs["column_config"]
        assert set(config) == {"score"}
        assert config["score"]["type_config"]["format"] == "%.3f"
        assert render.call_args.args[0].score.iloc[0] == 0.123456
    fig = px.scatter(frame, x="count", y="score")
    with patch("ml_lab.display.st.plotly_chart"):
        plot(fig)
    assert fig.layout.yaxis.hoverformat == ".3f"
    assert fig.layout.xaxis.hoverformat is None
    assert fig.data[0].y[0] == 0.123456


def test_target_association_types_and_missing_pairs():
    from ml_lab.feature_ui import target_association
    x = pd.Series([1., 2., None, 4.])
    y = pd.Series([4., 3., 100., 1.])
    assert target_association(x, y, 'Numeric', 'Regression')[0] == 'r = -1.000'
    a = pd.Series(['no','yes','no','yes'])
    b = pd.Series([0.,1.,0.,1.])
    assert target_association(a, b, 'Binary', 'Regression', ['yes','no'])[0] == 'r = -1.000'
    assert target_association(a, b, 'Categorical', 'Regression')[0] == 'η = 1.000'
    assert target_association(a, a, 'Categorical', 'Classification')[0] == 'V = 1.000'
    assert target_association(b, a, 'Numeric', 'Classification')[0] == 'r = 1.000'
    assert target_association(b, b*0, 'Numeric', 'Regression')[0] == '—'


def test_feature_summary_ignores_held_out_outcomes():
    from ml_lab.feature_ui import distribution
    from unittest.mock import Mock
    label = Mock()
    study = dict(data=pd.DataFrame({'x':[1,2,3,4,5], 'y':[1,2,3,-80,-90]}),
                 train=[0,1,2], val=[3], test=[4], target='y', task='Regression')
    distribution(label,study,'x','Numeric')
    assert 'r = 1.000' in label.html.call_args.args[0]
    assert label.caption.call_args.args[0].startswith('Missing: Train')
