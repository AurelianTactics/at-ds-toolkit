"""The register stage's plain parts: the stops before a run's model is registered, and what is registered with it.

The register stage registers the exact fitted model of one finished run in
the Snowflake Model Registry, with no refit, so the registered model is the
one that was evaluated. The job entry, scripts/job_entry.py, reads the
run's files back and registers the model through the Snowflake module;
nothing here imports Snowflake, so it runs and is tested with no connection.
"""

import json
import pickle
import zipfile
from pathlib import Path

import pandas as pd

import at_ds_toolkit

from .treatment import apply_treatment

# The number of the table's rows, treated, handed to the Model Registry with the model to show it what a row is.
SAMPLE_ROWS = 100

# The status of a run that ended as finished, and of one that ended as failed, as Snowflake writes them.
FINISHED = "FINISHED"
FAILED = "FAILED"

# The algorithms whose model cannot be registered in this version, each with how a line names its model.
NOT_REGISTRABLE = {"woe": "a WoE model", "iv": "an IV model"}


def check_registrable(run: str, algorithm: str) -> None:
    """Raise a ValueError with one line when the run ``run`` fitted a model that cannot be registered in this version.

    ``algorithm`` is the ``algorithm`` setting the run's resolved settings
    give. A model fitted by logistic regression, the scorecard or LightGBM
    can be registered; a WoE model or an IV model, a plain dict of learned
    tables that the Model Registry has no way to take, cannot.
    """
    if algorithm in NOT_REGISTRABLE:
        raise ValueError(
            f"The run {run} fitted {NOT_REGISTRABLE[algorithm]}, which cannot be registered in this version."
        )


def run_status(statuses: pd.DataFrame, run: str) -> str | None:
    """Return the status of the run ``run``, or None when ``statuses`` has no run of that name.

    ``statuses`` is the ``run_name`` and ``status`` of each run of the
    Snowflake experiment, as ``snowflake.read_run_statuses`` reads them.
    The name is read in upper case, as Snowflake reads a plain name.
    """
    found = statuses.loc[statuses["run_name"] == run.upper(), "status"]
    return None if found.empty else found.iloc[0]


def check_run_finished(run: str, status: str | None, snowflake_experiment: str) -> None:
    """Raise a ValueError with one line unless the run ``run``, whose status is ``status``, ended as finished.

    ``status`` is None when the Snowflake experiment ``snowflake_experiment``
    holds no run of that name. A failed run, and a run still running,
    paused or cancelled, each stop the stage with their own line.
    """
    if status is None:
        raise ValueError(f"No run {run} in the Snowflake experiment {snowflake_experiment}.")
    if status == FAILED:
        raise ValueError(f"The run {run} failed, so its model cannot be registered.")
    if status != FINISHED:
        raise ValueError(
            f"The run {run} is not finished: its status is {status}. Only a finished run's model can be registered."
        )


def read_model(path: str | Path):
    """Return the fitted model a record saved with Python's pickle, as ``model.pkl``, read back from ``path``.

    Nothing is fitted: the model is the one the run fitted and evaluated.
    """
    with open(path, "rb") as file:
        return pickle.load(file)


def read_treatment(path: str | Path) -> list[dict]:
    """Return the learned values of the treatment steps, in order, read back from a record's ``treatment.json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_rows(df: pd.DataFrame, run_settings: dict, learned_steps: list[dict]) -> pd.DataFrame:
    """Return the first ``SAMPLE_ROWS`` rows of ``df`` as the run's model sees a row: its features, treated.

    ``df`` is the table the run's resolved settings, ``run_settings``, name,
    and ``learned_steps`` the run's learned treatment values. The Model
    Registry reads from these rows the columns and dtypes the model takes.
    """
    return apply_treatment(df[run_settings["features"]].head(SAMPLE_ROWS), learned_steps)


def code_folder(folder: str | Path) -> Path:
    """Return a folder that holds the pipeline's code, the toolkit's package ``at_ds_toolkit``, to save with a model.

    Where the toolkit is imported from a folder, as on the owner's machine
    and in CI, that folder is returned. Inside a job the toolkit is
    imported from a zip file, so the zip is extracted into ``folder``, a
    new or empty folder, and the package's folder in it is returned.
    """
    package = Path(at_ds_toolkit.__file__).parent
    if package.is_dir():
        return package
    with zipfile.ZipFile(package.parent) as archive:
        archive.extractall(folder)
    return Path(folder) / package.name


def registration_comment(run: str, snowflake_experiment: str) -> str:
    """Return the comment a registered model is given: the run, and the Snowflake experiment, its model came from."""
    return f"The fitted model of the run {run} of the Snowflake experiment {snowflake_experiment}, not refitted."
