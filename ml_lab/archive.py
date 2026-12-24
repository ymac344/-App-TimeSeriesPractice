"""Build a self-contained handoff for one active project."""

from base64 import b64decode
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ml_lab.activity import format_activity
from ml_lab.missing import replace_markers
from ml_lab.portable import LIMIT, project_files
from ml_lab.preprocess import transform_splits, write_csv
from ml_lab.report import report, render_plots

ROOT = Path(__file__).parent
GUIDE = """ModelPractice project

Start with report.xlsx. It summarizes the current workflow, experiments and plots.
Read activity.log for the complete timestamped history.
To resume, choose Load project in ModelPractice and upload this entire ZIP.
Keep project/ intact. JSON files restore settings and data. PNG files preserve previous charts.
Saved scores are retained. Models are refitted from their recorded settings.

data/raw/source.csv contains the imported table before study preparation.
If a study exists, split files contain the assigned rows before preprocessing.
The first column identifies rows in the study. It is not a predictor.
Validation files appear only for a validation split.
data/preprocessed/all_rows.csv combines eligible rows in study order.
Preprocessing is fitted on training data only, including for a frozen study.
The final evaluated estimator is separately refitted on all development rows.
The target passes through without predictor transformations.
Spreadsheet-sensitive text is prefixed with an apostrophe in CSV files.

To reproduce the split transformations, extract this folder. In a Python 3.12+
environment, run the following commands if pipeline.json is present.
    python -m pip install -r requirements.txt
    python preprocess.py
pipeline.json describes the applied settings. ml_lab/ contains supporting code.
When preprocessing code is included, LICENSE contains its MIT terms. It does
not grant rights to the uploaded data.
Unapplied drafts are saved for editing only. Missing sections indicate work
that has not been completed yet. This archive includes data and test labels.
"""


def prepare(state):
    study = state["study"]
    cfg = state["final"]["candidate"]["config"] if state.get("final") else state["config"]
    frame = study.get("missing_original_data", study["data"])
    if "missing_original_data" in study:
        frame = frame.loc[
            replace_markers(frame, study["missing_rules"])[study["target"]].notna()
        ].reset_index(drop=True)
    raw = {
        name: frame.iloc[study[key]]
        for key, name in (("train", "train"), ("val", "validation"), ("test", "test"))
        if len(study[key])
    }
    row_id = "study_row"
    while row_id in frame:
        row_id = "_" + row_id
    settings = dict(
        target=study["target"],
        task=study["task"],
        seed=study["seed"],
        pipeline=cfg,
        types={name: str(t) for name, t in frame.dtypes.items()},
        splits=list(raw),
        row_id=row_id,
    )
    processed = transform_splits(raw, settings)
    while settings["row_id"] in processed["train"]:
        settings["row_id"] = "_" + settings["row_id"]
    return settings, raw, processed


def build_archive(project, state, activity, plots):
    data = BytesIO()
    settings, raw, processed = ({}, {}, {})
    notes = []
    if state.get("study"):
        try:
            settings, raw, processed = prepare(state)
        except (ValueError, TypeError, OverflowError) as error:
            # Keep unfinished projects recoverable even when a transform fails.
            study = state["study"]
            raw = {
                name: study["data"].iloc[study[key]]
                for key, name in (("train", "train"), ("val", "validation"), ("test", "test"))
                if len(study[key])
            }
            notes.append("Preprocessed files unavailable. Review the pipeline. " + str(error))
    try:
        images = render_plots(plots)
    except Exception as error:
        images = []
        notes.append("Plot images unavailable. Check Chrome or Chromium on the server. " + str(error)[:220])
    prior = {key: b64decode(value) for key, value in state.get("archived_plots", {}).items()}
    prior.update(images)
    images = list(prior.items())
    files = project_files(project, state, activity, images)
    if sum(len(v) for v in files.values()) + sum(len(png) for _, png in images) > LIMIT or len(images) > 960:
        raise ValueError("Project reload data exceeds the 200 MB or 960 plot limit.")
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as out:

        def csv(name, frame, index=None):
            with out.open(name, "w") as destination:
                write_csv(frame, destination, index)

        for name, content in files.items():
            out.writestr(name, content)
        source = state.get("selected_data")
        if source is None:
            source = state.get("source_data")
        if source is not None:
            csv("data/raw/source.csv", source)
        for part, frame in raw.items():
            csv(f"data/raw/{part}.csv", frame, settings.get("row_id", "study_row"))
        if settings:
            for part, frame in processed.items():
                csv(f"data/preprocessed/{part}.csv", frame, settings["row_id"])
            out.writestr("pipeline.json", json.dumps(settings, indent=2, ensure_ascii=False))
            out.write(ROOT.parent / "LICENSE", "LICENSE")
            out.write(ROOT / "preprocess.py", "preprocess.py")
            out.writestr("ml_lab/__init__.py", "")
            for module in ("engine", "features", "feature_steps", "graph", "missing"):
                out.write(ROOT / (module + ".py"), f"ml_lab/{module}.py")
            out.writestr(
                "requirements.txt",
                "".join(f"{p}=={version(p)}\n" for p in ("numpy", "pandas", "scipy", "scikit-learn")),
            )
        if state.get("batch_result"):
            csv("data/batch_predictions.csv", state["batch_result"]["predictions"])
        for i, (_, png) in enumerate(images, 1):
            out.writestr(f"plots/figure_{i:02}.png", png)
        out.writestr("activity.log", format_activity(activity))
        out.writestr("report.xlsx", report(project, state, settings, raw, processed, images, activity))
        out.writestr("README.txt", GUIDE + "\n" + "\n".join(notes))
    if data.tell() > LIMIT:
        raise ValueError("Project ZIP exceeds 200 MB.")
    return data.getvalue(), notes
