"""Readable Excel report for a ModelPractice project."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import plotly.io as pio
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from ml_lab.display import generalization_table
from ml_lab.engine import score_table


def render_plots(plots):
    """Render the figures recorded by this running app, never uploaded Plotly specs."""
    if not plots:
        return []
    with TemporaryDirectory() as folder:
        paths = [Path(folder) / f"{i}.png" for i in range(len(plots))]
        figures = [pio.from_json(spec) for spec in plots.values()]
        import kaleido

        kaleido.write_fig_from_object_sync(
            [
                dict(fig=fig, path=path, opts=dict(format="png", width=850, height=460))
                for fig, path in zip(figures, paths)
            ],
            kopts={"mathjax": False},
        )
        return [(label, path.read_bytes()) for label, path in zip(plots, paths)]


def report(project, state, settings, raw, processed, images, activity):
    book = Workbook()
    book.remove(book.active)
    navy, teal = "153B50", "007E87"

    def cell_at(ws, row, col, value):
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            value = None
        cell = ws.cell(row, col)
        if isinstance(value, str):
            cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)[:32767]
            cell.data_type = "s"
        else:
            cell.value = value
        if isinstance(value, float):
            cell.number_format = "#,##0.000"
        return cell

    def sheet(name, subtitle, table):
        frame = pd.DataFrame(table)
        if frame.empty:
            return
        ws = book.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.sheet_properties.tabColor = teal
        ws.freeze_panes = "B4"
        n = len(frame.columns)
        widths = []
        for i, col in enumerate(frame.columns, 1):
            width = min(72, max(18, len(str(col)) + 5, max(len(str(v)) for v in frame.iloc[:80, i - 1]) + 3))
            if n <= 3:
                width = max(width, 35 if i == 1 else 55)
            widths.append(width)
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(2, n))
        cell = cell_at(ws, 1, 1, "ModelPractice   /   " + name)
        cell.font = Font(size=15, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=navy)
        cell.alignment = Alignment(vertical="center", indent=1)
        ws.row_dimensions[1].height = 33
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max(2, n))
        note = cell_at(ws, 2, 1, subtitle)
        note.font = Font(italic=True, color=navy)
        note.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[2].height = 36
        for i, col in enumerate(frame.columns, 1):
            cell = cell_at(ws, 3, i, str(col))
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=teal)
        ws.row_dimensions[3].height = 21
        for r, values in enumerate(frame.itertuples(index=False, name=None), 4):
            lines = 1
            for i, value in enumerate(values, 1):
                cell = cell_at(ws, r, i, value)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if r % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EDF6F6")
                lines = max(lines, 1 + len(str(cell.value)) // max(1, int(widths[i - 1] * 0.85)))
            ws.row_dimensions[r].height = min(240, lines * 16 + 4)
        ws.auto_filter.ref = f"A3:{get_column_letter(n)}{len(frame) + 3}"
        ws.sheet_view.zoomScale = 90

    study = state.get("study")
    final = state.get("final")
    runs = state.get("runs", [])
    details = {
        "Project": project["name"],
        "Description": project.get("description", ""),
        "Data source": state.get("selected_source", ""),
        "Experiments": len(runs),
        "Final test": "Frozen" if final else "Not evaluated",
    }
    if study:
        details.update(
            {
                k.replace("_", " ").capitalize(): study[k]
                for k in (
                    "target",
                    "task",
                    "evaluation",
                    "split_strategy",
                    "seed",
                    "evaluation_folds",
                    "evaluation_repeats",
                    "dropped_target",
                    "duplicates_removed",
                )
            }
        )
        if study.get("group"):
            details["Group"] = study["group"]
        if study.get("split_strategy") == "Sequential":
            details["Sort order"] = " → ".join(
                item["column"] + (" (increasing)" if item["ascending"] else " (decreasing)")
                for item in study.get("sort_order", [])
            ) or "Uploaded row order"
        details["Applied pipeline"] = (
            "Committed run " + final["candidate"]["id"] if final else "Current applied settings"
        )
    sheet(
        "Overview",
        "Use the worksheet tabs to review the workflow. Filters start on row 3.",
        [{"Item": k, "Value": v} for k, v in details.items()],
    )
    if study and settings:
        sheet(
            "Partitions",
            "Rows removed by preprocessing remain in the raw split files.",
            [
                {
                    "Partition": k,
                    "Raw rows": len(v),
                    "Processed rows": len(processed[k]),
                    "Excluded rows": len(v) - len(processed[k]),
                }
                for k, v in raw.items()
            ],
        )
        cfg = settings["pipeline"]
        rows = []
        for name in raw["train"]:
            role = (
                "Target"
                if name == study["target"]
                else "Numeric"
                if name in cfg["numeric"]
                else "Categorical"
                if name in cfg["categorical"]
                else "Excluded"
            )
            rule = cfg.get("feature_rules", {}).get(name, {})
            rows.append(
                {
                    "Input": name,
                    "Role": "Matching only"
                    if rule.get("input_only")
                    else "Date"
                    if "date_parts" in rule
                    else rule.get("kind", role),
                    "Missing values": rule.get(
                        "missing",
                        cfg.get("imputation" if role == "Numeric" else "categorical_imputation", "")
                        if role in ("Numeric", "Categorical") and not cfg.get("graph")
                        else "",
                    ),
                    "Steps": " → ".join(rule.get("steps", []))
                    or (
                        cfg.get("scaling", "")
                        if role == "Numeric" and not rule and not cfg.get("graph")
                        else ""
                    ),
                    "Encoding or dates": rule.get(
                        "date_parts",
                        rule.get(
                            "levels",
                            cfg.get("encoding", "")
                            if role == "Categorical" and not rule and not cfg.get("graph")
                            else "",
                        ),
                    ),
                    "Lag": rule.get("lag", ""),
                    "Training gaps": raw["train"][name].isna().sum(),
                }
            )
        sheet(
            "Transformations",
            "Input types and per-feature settings. See Pipeline for shared rules and graph operations.",
            rows,
        )
        sheet(
            "Pipeline",
            "The Python script reads these settings from pipeline.json.",
            [{"Setting": k, "Value": v} for k, v in cfg.items()],
        )
        sheet("Formulas", "Custom feature expressions in calculation order.", cfg.get("formulas", []))
        sheet("Graph", "Operations, dependencies and parameters.", (cfg.get("graph") or {}).get("nodes", []))
        sheet(
            "Outputs",
            "Predictors after training-only fitting. The target passes through unchanged.",
            [
                {
                    "Column": k,
                    "Role": "Target" if k == study["target"] else "Predictor",
                    "Type": str(v.dtype),
                    "Missing in training": v.isna().sum(),
                }
                for k, v in processed["train"].items()
            ],
        )
        sheet(
            "Training statistics",
            "Descriptive statistics for the raw training partition.",
            raw["train"].describe(include="all").T.rename_axis("Feature").reset_index(),
        )
    if runs:
        sheet(
            "Evaluation",
            "Original training and selection scores. Lower MAE and higher balanced accuracy are better.",
            score_table(runs),
        )
        sheet(
            "Models",
            "Each run retains its own applied pipeline.",
            [
                {
                    "Run": r["id"],
                    "Model": r["name"],
                    "Label": r.get("label"),
                    "Hypothesis": r.get("note"),
                    "Search": r.get("search_method"),
                    "Best parameters": r["params"],
                    "Warnings": r.get("warnings"),
                }
                for r in runs
            ],
        )
        sheet(
            "Hyperparameters",
            "Fitted estimator settings including fixed defaults.",
            [
                {
                    "Run": r["id"],
                    "Model": r["name"],
                    "Parameter": k,
                    "Value": v,
                    "Candidate values": r.get("tuning_grid", {}).get(k, ""),
                }
                for r in runs
                for k, v in r.get("model_parameters", r["params"]).items()
            ],
        )
        sheet(
            "Run pipelines",
            "Preprocessing in effect when each experiment was trained.",
            [{"Run": r["id"], "Setting": k, "Value": v} for r in runs for k, v in r["config"].items()],
        )
        sheet(
            "Candidates",
            "Selection scores and ranks within each model search.",
            [{"Run": r["id"], **row} for r in runs for row in r.get("search_results", [])],
        )
        sheet(
            "Fold scores",
            "A validation study has one selection score. Repeated folds appear in evaluation order.",
            [
                {
                    "Run": r["id"],
                    "Evaluation": r.get("evaluation"),
                    "Fold": i,
                    "Metric": r["cv_metric"],
                    "Score": score,
                }
                for r in runs
                for i, score in enumerate(r["cv_scores"], 1)
            ],
        )
    if final:
        sheet(
            "Final test",
            " · ".join(filter(None, ("Committed run " + final["candidate"]["id"], final.get("reasoning", "").strip()))),
            generalization_table(final["candidate"], final),
        )
    single = state.get("single_result")
    if single:
        sheet("Single prediction","Last scored observation and the model output.",
              [{"Field":k,"Value":v} for k,v in single["inputs"].items()]
              + [{"Field":"Prediction","Value":single["prediction"]}]
              + [{"Field":"Probability of "+str(k),"Value":v} for k,v in single["probabilities"].items()])
    sheet("Activity", "Saved project actions in chronological order.", activity)
    if images:
        ws = book.create_sheet("Plots")
        ws.sheet_view.showGridLines = False
        ws.column_dimensions["A"].width = 125
        ws.sheet_view.zoomScale = 85
        for i, (title, data) in enumerate(images):
            row = i * 26 + 1
            cell = cell_at(ws, row, 1, title)
            cell.font = Font(bold=True, color="FFFFFF", size=13)
            cell.fill = PatternFill("solid", fgColor=navy)
            ws.row_dimensions[row].height = 26
            pic = Image(BytesIO(data))
            pic.width, pic.height = 850, 460
            ws.add_image(pic, f"A{row + 1}")
    overview = book["Overview"]
    start = overview.max_row + 3
    cell_at(overview, start, 1, "Workbook contents").font = Font(bold=True, color=teal, size=12)
    from openpyxl.worksheet.hyperlink import Hyperlink

    for i, ws in enumerate(book.worksheets[1:], start + 1):
        link = cell_at(overview, i, 1, ws.title)
        link.hyperlink = Hyperlink(ref=link.coordinate, location=f"'{ws.title}'!A1")
        link.style = "Hyperlink"
        caption = cell_at(
            overview,
            i,
            2,
            ws["A2"].value if ws.title != "Plots" else "Figures from the workflow in viewing order.",
        )
        caption.alignment = Alignment(wrap_text=True, vertical="top")
        overview.row_dimensions[i].height = 44
    result = BytesIO()
    book.save(result)
    return result.getvalue()
