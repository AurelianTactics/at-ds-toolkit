"""The features stage: the project's feature functions, applied in order to a table. It never fits anything."""

from pathlib import Path

import pandas as pd

from .project import apply_project_functions
from .settings import check_features_settings


def run_features(settings: dict, df: pd.DataFrame, project_folder: str | Path) -> pd.DataFrame:
    """Apply the feature functions to ``df``, the table the settings name, and return the table with its features.

    ``settings`` is the features stage's settings, checked first by
    ``check_features_settings``; a fault stops the stage before any
    function is applied. Then the functions that ``feature_functions``
    names are looked up in the project's one Python file, ``functions.py``
    in ``project_folder``, and applied in order, each to what the one
    before it returned (``apply_project_functions``). A name that is not in
    the file, or a function that returns something other than a DataFrame,
    stops the stage with one line that names it. Reading ``read_table`` and
    writing the table under ``write_table`` are left to the caller.

    A feature function never fits anything (ADR 0006): the table holds
    every row set's rows, so anything learned here would learn from the
    validation and test rows too.
    """
    check_features_settings(settings)
    return apply_project_functions(df, project_folder, settings["feature_functions"])
