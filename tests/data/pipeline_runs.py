"""Helpers the training pipeline's tests share: run an experiment into a record folder, read its files back, and
load a script of the pipeline from its file."""

import copy
import importlib.util
import json
import pickle
from pathlib import Path

import pandas as pd

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.treatment import apply_treatment

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT


def run(tmp_path: Path, settings: dict | None = None, df: pd.DataFrame | None = None, name="record", **tuner):
    """Run the experiment of settings, or of a deep copy of EXPERIMENT, on df, or on experiment_rows(), into
    tmp_path / name, and return its metrics table. A ``tuner=`` given is passed to ``run_experiment``.
    """
    settings = copy.deepcopy(EXPERIMENT) if settings is None else settings
    df = experiment_rows() if df is None else df
    return pipeline.run_experiment(settings, df, tmp_path / name, **tuner)


def read_json(path: Path):
    """The JSON file at path, read back."""
    return json.loads(path.read_text(encoding="utf-8"))


def saved_model(folder: Path):
    """The model a record folder saved as model.pkl."""
    with open(folder / "model.pkl", "rb") as file:
        return pickle.load(file)


def model_scores(model, folder: Path, df: pd.DataFrame) -> pd.Series:
    """The model's predict_proba of the positive class for the rows of df, their EXPERIMENT features treated by the
    record folder's treatment.json, as the owner scores new rows. ``model`` is often ``saved_model(folder)``."""
    x = apply_treatment(df[EXPERIMENT["features"]], read_json(folder / "treatment.json"))
    return pd.Series(model.predict_proba(x)[:, 1], index=df.index)


def load_script(path: Path):
    """The module of a script, such as scripts/job_entry.py, loaded from its file, as the job and the owner run it."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
