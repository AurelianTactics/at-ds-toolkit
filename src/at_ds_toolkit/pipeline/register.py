"""The register stage's plain parts: the stops before a run's model is registered, and what is registered with it.

The register stage registers the exact fitted model of one finished run in
the Snowflake Model Registry, with no refit, so the registered model is the
one that was evaluated. The job entry, scripts/job_entry.py, reads the
run's files back and registers the model through the Snowflake module;
nothing here imports Snowflake, so it runs and is tested with no connection.
The Model Registry is given the model's signature, built from the dtypes the
run's run facts recorded, and no row (ADR 0009), so the stage reads no table.
"""

import pickle
import zipfile
from pathlib import Path

import pandas as pd

import at_ds_toolkit

from .record import FAILED_STATUS, FINISHED_STATUS

# The Model Registry's types a feature is given in a model's signature: a category as text, an integer as an integer,
# any other number as a decimal. Each is the name of one of snowflake-ml-python's DataType values, in lower case.
TEXT_TYPE = "string"
INTEGER_TYPE = "int64"
DECIMAL_TYPE = "double"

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
    if status == FAILED_STATUS:
        raise ValueError(f"The run {run} failed, so its model cannot be registered.")
    if status != FINISHED_STATUS:
        raise ValueError(
            f"The run {run} is not finished: its status is {status}. Only a finished run's model can be registered."
        )


def read_model(path: str | Path):
    """Return the fitted model a record saved with Python's pickle, as ``model.pkl``, read back from ``path``.

    Nothing is fitted: the model is the one the run fitted and evaluated.
    """
    with open(path, "rb") as file:
        return pickle.load(file)


def feature_dtypes(run: str, run_facts: dict) -> dict[str, str]:
    """Return the dtype of each treated column the run ``run`` fitted its model on, by its name, from its run facts.

    ``run_facts`` is the run's ``run_facts.yaml``, read back. A run recorded
    before the run facts held the dtypes, ``feature_dtypes``, raises a
    ValueError with one line that says to run its experiment again.
    """
    if "feature_dtypes" not in run_facts:
        raise ValueError(
            f"The run {run} recorded no dtypes of its features, which its model's signature is built from: "
            "run its experiment again, and register the new run."
        )
    return run_facts["feature_dtypes"]


def signature_type(dtype: str) -> str:
    """Return the Model Registry's type for a treated column of the pandas dtype named ``dtype``, such as ``int64``.

    A category, which the ``categories`` step makes of text, is text; an
    integer dtype of any width is an integer; any other dtype, a number,
    is a decimal.
    """
    if dtype == "category":
        return TEXT_TYPE
    if pd.api.types.is_integer_dtype(pd.api.types.pandas_dtype(dtype)):
        return INTEGER_TYPE
    return DECIMAL_TYPE


def signature_inputs(dtypes: dict[str, str]) -> list[tuple[str, str]]:
    """Return the inputs of the model's signature, as a list of pairs: each feature's name, in the order fitted, with
    the Model Registry's type for it, such as ``("tenure_months", "int64")``.

    ``dtypes`` is the dtype of each treated column, by its name, as the
    run's run facts recorded it (``feature_dtypes``). It is plain data, no
    snowflake-ml-python object: the Snowflake module makes of it the
    signature of each function the model is registered with
    (``snowflake.function_signatures``), and the Model Registry is given
    that, and no row, to learn the columns the model takes.
    """
    return [(name, signature_type(dtype)) for name, dtype in dtypes.items()]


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
