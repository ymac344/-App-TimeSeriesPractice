"""Run python preprocess.py from an extracted ModelPractice project.

Fit preprocessing on training rows only. Apply that same transformer to
validation and test rows. The target is carried through separately.
"""

from pathlib import Path
import json
import pandas as pd

from ml_lab.engine import make_pipeline
from ml_lab.feature_steps import prepare_rows
from ml_lab.missing import replace_markers


def transform_splits(raw, settings):
    cfg = settings["pipeline"]
    target = settings["target"]
    transformer = make_pipeline(cfg, settings["task"], "Baseline", {}, settings["seed"])[:-1]
    results = {}
    history = None
    for part in ("train", "validation", "test"):
        if part not in raw:
            continue
        frame = replace_markers(raw[part], cfg.get("missing_rules"))
        frame, history = prepare_rows(frame, cfg, history)
        if frame.empty:
            raise ValueError(f"No {part} rows remain after applying the missing-value rules.")
        if part == "train":
            transformer.fit(frame, frame[target])
        values = transformer.transform(frame)
        if not isinstance(values, pd.DataFrame):
            names = transformer.named_steps["prepare"].get_feature_names_out()
            values = pd.DataFrame(values, columns=names, index=frame.index)
        else:
            values = values.set_axis(frame.index).copy()
        if target in values:
            raise ValueError("A transformed column has the same name as the target.")
        values[target] = frame[target]
        results[part] = values
    results["all_rows"] = pd.concat(results.values()).sort_index()
    return results


def write_csv(frame, destination, row_id=None):
    # Preserve values that spreadsheet software might interpret as formulas.
    def safe(value):
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "'", "\t", "\r", "\n")):
            return "'" + value
        return value

    output = frame.copy()
    for name in frame.select_dtypes(include=["object", "string"]).columns:
        output[name] = frame[name].map(safe)
    output.columns = [safe(c) for c in output.columns]
    output.to_csv(destination, index=row_id is not None, index_label=row_id)


def read_split(path, settings):
    frame = pd.read_csv(path, index_col=0, dtype=str, keep_default_na=False)
    frame.columns = [c.removeprefix("'") for c in frame.columns]
    frame.index = frame.index.astype(int)
    for name, kind in settings["types"].items():
        col = frame[name].str.removeprefix("'").replace("", float("nan"))
        if kind.startswith("datetime"):
            frame[name] = pd.to_datetime(col, format="mixed")
        elif kind == "bool":
            frame[name] = col.map({"True": True, "False": False})
        else:
            frame[name] = col.astype(kind)
    return frame


def main():
    folder = Path(__file__).resolve().parent
    settings = json.loads((folder / "pipeline.json").read_text(encoding="utf-8"))
    raw = {part: read_split(folder / "data" / "raw" / f"{part}.csv", settings) for part in settings["splits"]}
    output = folder / "data" / "preprocessed"
    output.mkdir(exist_ok=True, parents=True)
    for part, frame in transform_splits(raw, settings).items():
        write_csv(frame, output / f"{part}.csv", settings["row_id"])
        print(f"{part}: {len(frame)} rows, {frame.shape[1] - 1} predictors")


if __name__ == "__main__":
    main()
