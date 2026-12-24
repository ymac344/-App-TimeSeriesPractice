"""Data-only project interchange. Never extract files or load uploaded estimators."""

from base64 import b64encode
from datetime import datetime
import io
import json
import math
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.base import clone
from ml_lab.engine import MAX_COLUMNS, MAX_ROWS, make_pipeline, validate_config
from ml_lab.feature_steps import filtered_study, remember_history
from ml_lab.graph import compile_graph, validate_graph
from ml_lab.search import parameter_specs
from ml_lab.drafts import PREFIXES

STATE_KEYS = (
    "study",
    "runs",
    "final",
    "config",
    "loaded",
    "batch_result",
    "single_result",
    "study_number",
    "source_data",
    "selected_data",
    "selected_source",
    "graph_draft",
    "graph_schemas",
    "graph_preview",
    "generated_pipeline",
    "graph_preview_pipeline",
    "eda_embeddings",
    "eda_pair_ranking",
    "completed_steps",
    "training_controls",
    "draft_controls",
    "pending_edits",
    "review_steps",
    "archived_plots",
)


FORMAT = "ModelPractice-1"
LIMIT = 200 * 1024**2
TYPES = {
    "int64",
    "int32",
    "float64",
    "float32",
    "object",
    "str",
    "string",
    "bool",
    "datetime64[ns]",
    "datetime64[us]",
    "datetime64[ms]",
    "datetime64[s]",
}
SKIP = {"archived_plots", "loaded", "generated_pipeline", "graph_preview_pipeline"}


def encode(value):
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": str(value)}
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, datetime):
        return {"timestamp": value.isoformat()}
    if isinstance(value, dict):
        return {"map": {str(k): encode(v) for k, v in value.items()}}
    if isinstance(value, tuple):
        return {"tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, np.ndarray):
        return {"array": encode(value.tolist())}
    if isinstance(value, pd.DataFrame):
        return {
            "frame": [
                encode(list(value.columns)),
                encode(list(value.index)),
                [str(d) for d in value.dtypes],
                [encode(value.iloc[:, i].tolist()) for i in range(value.shape[1])],
            ]
        }
    return value


def decode(value):
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "map" in value:
        return {k: decode(v) for k, v in value["map"].items()}
    if "tuple" in value:
        return tuple(decode(value["tuple"]))
    if "array" in value:
        return np.asarray(decode(value["array"]))
    if "timestamp" in value:
        return pd.Timestamp(value["timestamp"])
    if "float" in value:
        return float(value["float"])
    names, index, types, cols = value["frame"]
    if len(cols) > 10000 or len(index) > 100000 or not len(cols) == len(names) == len(types):
        raise ValueError("Invalid table dimensions.")
    if any(t not in TYPES for t in types) or any(len(c) != len(index) for c in cols):
        raise ValueError("Invalid table schema.")
    return pd.DataFrame(
        {name: pd.Series(decode(c), dtype=t).array for name, t, c in zip(decode(names), types, cols)},
        index=decode(index),
    )


def project_files(project, state, activity, images):
    work = {k: v for k, v in state.items() if k not in SKIP}
    work["runs"] = [{k: v for k, v in run.items() if k != "pipeline"} for run in state.get("runs", [])]
    if state.get("final"):
        final = state["final"]
        work["final"] = {k: v for k, v in final.items() if k not in ("pipeline", "reference", "candidate")}
        work["final"]["run_id"] = final["candidate"]["id"]
    meta = dict(
        format=FORMAT,
        activity=activity,
        figures=[title for title, _ in images],
        name=project["name"],
        description=project.get("description", ""),
        frozen=bool(state.get("final")),
        generated=state.get("generated_pipeline") is not None,
    )
    return {
        "project/manifest.json": json.dumps(meta, indent=2),
        "project/workflow.json": json.dumps(encode(work), allow_nan=False, separators=(",", ":")),
    }


def rebuild(state, meta):
    if not set(state) <= set(STATE_KEYS) - SKIP:
        raise ValueError("Unsupported project settings.")
    if bool(state.get("final")) != meta["frozen"] or len(state.get("runs", [])) > 30:
        raise ValueError("Invalid project history.")
    if any(not k.startswith(PREFIXES["train"]) for k in state.get("training_controls", {})):
        raise ValueError("Invalid training controls.")
    for step, controls in state.get("draft_controls", {}).items():
        if any(not k.startswith(PREFIXES.get(step, ())) for k in controls):
            raise ValueError("Invalid draft controls.")
    for k in ("selected_data", "source_data"):
        if state.get(k) is not None and (len(state[k]) > MAX_ROWS or state[k].shape[1] > MAX_COLUMNS):
            raise ValueError("Project exceeds the dataset limits.")
    study = state.get("study")
    if study:
        data = study["data"]
        ids = np.concatenate([study[k] for k in ("train", "val", "test")])
        if (
            len(data) > MAX_ROWS
            or data.shape[1] > MAX_COLUMNS
            or not np.array_equal(np.sort(ids), np.arange(len(data)))
        ):
            raise ValueError("Invalid study partitions.")
        for k in ("train", "val", "test"):
            study[k] = study[k].astype(int)
        validate_config(study, state["config"])
        if state.get("graph_draft"):
            validate_graph(state["graph_draft"])
        if meta.get("generated") and state.get("graph_preview"):
            graph = state["graph_preview"]["graph"]
            validate_graph(graph)
            pipeline = compile_graph(graph, study.get("missing_rules"), study["seed"])
            state["generated_pipeline"] = pipeline
            state["graph_preview_pipeline"] = clone(pipeline).fit(data.iloc[study["train"]])
    for run in state.get("runs", []):
        cfg = run["config"]
        validate_config(study, cfg)
        params = run["params"]
        if set(params) - set(parameter_specs(study["task"], run["name"])):
            raise ValueError("Unsupported model parameters.")
        model = make_pipeline(cfg, study["task"], run["name"], {}, study["seed"])
        model.named_steps["model"].set_params(**params)
        split = filtered_study(study, cfg)
        train = split["data"].iloc[split["train"]]
        run["pipeline"] = remember_history(model.fit(train, train[study["target"]]), split)
    if state.get("final"):
        final = state["final"]
        key = final.pop("run_id")
        run = next(r for r in state["runs"] if r["id"] == key)
        split = filtered_study(study, run["config"], ("train", "val", "test"))
        dev = split["data"].iloc[np.concatenate([split["train"], split["val"]])]
        final.update(
            candidate=run, reference=dev, pipeline=remember_history(clone(run["pipeline"]).fit(dev, dev[study["target"]]), split, development=True)
        )
    return state


def read_project(payload):
    if len(payload) > LIMIT:
        raise ValueError("Project ZIP exceeds 200 MB.")
    with ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if (
            len(names) > 1000
            or len(set(names)) != len(names)
            or any(
                not re.fullmatch(r"[a-zA-Z0-9_./-]+", n) or n.startswith("/") or ".." in n.split("/")
                for n in names
            )
        ):
            raise ValueError("Unexpected ZIP contents.")
        members = [archive.getinfo("project/" + name + ".json") for name in ("manifest", "workflow")]
        if sum(m.file_size for m in members) > LIMIT:
            raise ValueError("Project reload data exceeds 200 MB.")
        meta = json.loads(archive.read(members[0]))
        if meta["format"] != FORMAT:
            raise ValueError("Unsupported ModelPractice version.")
        state = decode(json.loads(archive.read(members[1])))
        history = meta.get("activity", [])
        if not isinstance(history, list) or any(
            not isinstance(row.get(k), str) for row in history for k in ("time", "message")
        ):
            raise ValueError("Invalid project history.")
        if not isinstance(meta.get("figures", []), list):
            raise ValueError("Invalid figure list.")
        pictures = {}
        size = sum(m.file_size for m in members)
        for i, title in enumerate(meta.get("figures", []), 1):
            filename = f"plots/figure_{i:02}.png"
            if filename not in names:
                continue
            member = archive.getinfo(filename)
            size += member.file_size
            if size > LIMIT or not isinstance(title, str):
                raise ValueError("Invalid project figures.")
            png = archive.read(member)
            from PIL import Image

            with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
                if image.size != (850, 460):
                    raise ValueError("Unexpected plot size.")
                image.verify()
            pictures[title] = b64encode(png).decode("ascii")
    state = rebuild(state, meta)
    if pictures:
        state["archived_plots"] = pictures
    return meta, state
