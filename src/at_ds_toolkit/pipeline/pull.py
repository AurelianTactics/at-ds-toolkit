"""The pull stage: the project's treatment functions, applied in order to the rows the pull's SQL returned."""

from pathlib import Path

import pandas as pd

from .project import apply_project_functions
from .settings import check_pull_settings


def run_pull(settings: dict, df: pd.DataFrame, project_folder: str | Path) -> pd.DataFrame:
    """Apply the pull's treatment functions to ``df``, the rows its SQL returned, and return the treated rows.

    ``settings`` is the pull's settings, checked first by
    ``check_pull_settings``; a fault stops the pull before any function is
    applied. Then the functions that ``treatment_functions`` names are
    looked up in the project's one Python file, ``functions.py`` in
    ``project_folder``, and applied in order, each to what the one before
    it returned (``apply_project_functions``). A name that is not in the
    file, or a function that returns something other than a DataFrame,
    stops the pull with one line that names it. Running the SQL and writing
    the table under ``write_table`` are left to the caller.
    """
    check_pull_settings(settings)
    return apply_project_functions(df, project_folder, settings["treatment_functions"])
