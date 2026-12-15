"""Helpers the training pipeline's tests share: run an experiment into a record folder, and read its files back."""

import copy
import json
import pickle
from pathlib import Path

import pandas as pd

from at_ds_toolkit import pipeline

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
