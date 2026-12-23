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
    # Streamlit's grid supports column help only. Native disclosures also work on touch.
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
            f'<tr><th scope="row"><details><summary title="{help_text}">'
            f'{name} <span aria-label="Explain {name}">?</span></summary>'
            f'<div>{help_text}</div></details></th>{"".join(cells)}</tr>'
        )
    return """
    <style>
    .mp-stats {overflow:auto; border:1px solid #dce6eb; border-radius:8px}
    .mp-stats table {width:100%; border-collapse:separate; border-spacing:0;
                     font-size:.875rem; font-variant-numeric:tabular-nums}
    .mp-stats th, .mp-stats td {padding:.45rem .75rem; text-align:right;
                    white-space:nowrap; border-bottom:1px solid #e6ebef}
    .mp-stats th {background:var(--st-secondary-background-color, #fff)}
    .mp-stats th:first-child {position:sticky; left:0; text-align:left}
    .mp-stats summary {cursor:pointer; display:flex; align-items:center;
                       justify-content:space-between; gap:.75rem}
    .mp-stats summary span {border:1px solid currentColor; border-radius:50%;
                       width:1.25rem; line-height:1.125rem; text-align:center; color:#007e87}
    .mp-stats summary:hover span, .mp-stats details[open] span {background:#007e87; color:white}
    .mp-stats details div {white-space:normal; width:min(15rem, 45vw);
                           font-weight:400; margin-top:.35rem}
    </style>
    <div class="mp-stats" tabindex="0"><table aria-label="Summary statistics (training data only)">
    """ + f'<thead><tr><th scope="col">Statistic</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def dataframe(frame, **kwargs):
    formats = {str(c): st.column_config.NumberColumn(format="%.3f")
               for c in frame.select_dtypes(include="floating").columns}
    return st.dataframe(frame, column_config=formats, **kwargs)


def plot(fig, *, container=st, **kwargs):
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
    return container.plotly_chart(fig, **kwargs)
