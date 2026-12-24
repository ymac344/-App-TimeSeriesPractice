"""Presentation helpers. Keep numerical inputs and downloads at full precision."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st


STATISTICS = {
    "count": "Number of non-missing values.",
    "unique": "Number of distinct non-missing values.",
    "top": "Most frequent value. If several tie, one is shown.",
    "freq": "Number of times the most frequent value occurs.",
    "mean": "Arithmetic average of the non-missing values.",
    "std": "Sample standard deviation measures how spread out the values are around the mean.",
    "min": "Smallest observed value.",
    "25%": "First quartile. About a quarter of the values fall at or below this point.",
    "50%": "Median. Half the values fall at or below this point and half at or above it.",
    "75%": "Third quartile. About three quarters of the values fall at or below this point.",
    "max": "Largest observed value.",
}


def display_value(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.3f}"
    return str(value)


def summary_html(frame):
    # Streamlit's grid supports column help only. Use a tooltip for each row label.
    headers = "".join(f'<th scope="col">{escape(str(c))}</th>' for c in frame.columns)
    rows = []
    for name, series in frame.describe(include="all").iterrows():
        help_text = STATISTICS[name]
        cells = []
        for value in series:
            if name in ("count", "unique", "freq") and pd.notna(value):
                value = int(value)
            cells.append(f"<td>{escape(display_value(value))}</td>")
        rows.append(
            f'<tr><th scope="row"><div>{name} '
            f'<span tabindex="0" title="{help_text}" aria-label="{help_text}">?</span>'
            f'</div></th>{"".join(cells)}</tr>'
        )
    return """
    <style>
    .mp-stats {overflow:auto; border:1px solid #bac9e4; border-radius:8px}
    .mp-stats table {width:100%; border-collapse:separate; border-spacing:0;
                     font-size:.875rem; font-variant-numeric:tabular-nums}
    .mp-stats th, .mp-stats td {padding:.45rem .75rem; text-align:right;
                    white-space:nowrap; border-bottom:1px solid #d5dff1}
    .mp-stats th {background:var(--st-secondary-background-color, #fff)}
    .mp-stats thead th {background:#001e5f; color:white; border-bottom:3px solid #ffd82b}
    .mp-stats th:first-child {position:sticky; left:0; text-align:left}
    .mp-stats th div { display:flex; align-items:center;
                       justify-content:space-between; gap:.75rem}
    .mp-stats th span {cursor:help;border:1px solid currentColor; border-radius:50%;
                       width:1.25rem; line-height:1.125rem; text-align:center; color:#021bc3}
    .mp-stats th span:hover {background:#021bc3; color:white}
    </style>
    <div class="mp-stats" tabindex="0"><table aria-label="Summary statistics (training data only)">
    """ + f'<thead><tr><th scope="col">Statistic</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def dataframe(frame, **kwargs):
    formats = {str(c): st.column_config.NumberColumn(format="%.3f")
               for c in frame.select_dtypes(include="floating").columns}
    return st.dataframe(frame, column_config=formats, **kwargs)


def plot(fig, *, container=st, report_title=None, record=True, **kwargs):
    """Format continuous values without changing categorical axes or integer counts."""
    for trace in fig.data:
        for axis in ("x", "y", "z"):
            values = getattr(trace, axis, None)
            if values is None or np.asarray(values).dtype.kind != "f":
                continue
            if axis == "z":
                trace.zhoverformat = ".3f"
            else:
                update = fig.update_xaxes if axis == "x" else fig.update_yaxes
                update(hoverformat=".3f", tickformat=".3~f")
        if trace.hovertemplate and "%{marker.color}" in trace.hovertemplate:
            trace.hovertemplate = trace.hovertemplate.replace("%{marker.color}", "%{marker.color:.3f}")
    if fig.layout.coloraxis.colorscale:
        fig.update_coloraxes(colorbar_tickformat=".3~f")
    if record and st.session_state.get('study'):
        stage=st.session_state.get('stage','')
        run=st.session_state.get('_plot_run','') if stage.startswith(('6','7')) else ''
        axes=' vs '.join(str(t) for t in (fig.layout.xaxis.title.text,fig.layout.yaxis.title.text) if t)
        fallback='Training correlations' if stage.startswith('3') else 'Pipeline'
        title=report_title or fig.layout.title.text or axes or fallback
        label=' · '.join(filter(None,(stage,run,fig.data[0].type if fig.data else '',title)))
        plots=st.session_state.setdefault('report_plots',{})
        spec=fig.to_json()
        if plots.get(label)!=spec:
            plots[label]=spec
    return container.plotly_chart(fig, **kwargs)


def generalization_table(run, final=None):
    """Use the original run's measurements, including only recorded fold metrics."""
    metric = run['cv_metric']
    cross_validation = run.get('evaluation') == 'Cross-validation' or not run['val_metrics']
    scores = {'Training': run['train_metrics']}
    if cross_validation:
        scores['Cross-validation mean'] = {metric: np.mean(run['cv_scores'])}
    else:
        scores['Validation'] = run['val_metrics']
    if final is not None:
        scores['Final test'] = final['metrics']
        scores['Baseline test'] = final['baseline_metrics']
    table = pd.DataFrame(scores)
    return table.loc[[metric, *table.index.drop(metric)]].rename_axis('Metric').reset_index()


def show_generalization(run, final=None):
    table = generalization_table(run, final)
    metric = run['cv_metric']
    selection = table.columns[2]
    st.subheader('How well does the model generalize?' if final else 'Selected experiment scores',
                 help='Compare unseen rows with training. A much worse score on unseen rows can signal overfitting.')
    dataframe(table, hide_index=True, width='stretch')
    if selection == 'Cross-validation mean':
        st.caption(f'Only {metric} was scored across folds. Blank cells indicate unavailable scores.')
    if final is None:
        return
    gap = final['metrics'][metric] - table.at[0, selection]
    direction = 'lower' if metric == 'MAE' else 'higher'
    if abs(gap) < 0.0005:
        st.write(f'Test {metric} differs from the {selection.lower()} score by less than 0.001.')
    else:
        better = gap < 0 if metric == 'MAE' else gap > 0
        change = 'better' if better else 'worse'
        st.write(f"Test {metric} is {abs(gap):.3f} {'higher' if gap > 0 else 'lower'} than the {selection.lower()} score ({change}).")
    benchmark = 'development mean' if metric == 'MAE' else 'development class frequencies'
    st.caption(f'For {metric}, {direction} is better. Both test columns use models refitted on all development rows. The baseline uses the {benchmark}. Differences can reflect the refit and the new sample.')
