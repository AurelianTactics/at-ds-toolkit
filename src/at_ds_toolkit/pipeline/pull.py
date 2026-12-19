"""The pull stage: the project's treatment functions, applied in order to the rows the pull's SQL returned, then its PII columns dropped."""

from pathlib import Path

import pandas as pd

from at_ds_toolkit.eda.pandas_eda.pii import _pii_reasons

from .project import apply_project_functions
from .settings import check_pull_settings


def run_pull(settings: dict, df: pd.DataFrame, project_folder: str | Path) -> pd.DataFrame:
    """Apply the pull's treatment functions to ``df``, the rows its SQL returned, and return the treated rows, PII columns dropped.

    ``settings`` is the pull's settings, checked first by
    ``check_pull_settings``; a fault stops the pull before any function is
    applied. Then the functions that ``treatment_functions`` names are
    looked up in the project's one Python file, ``functions.py`` in
    ``project_folder``, and applied in order, each to what the one before
    it returned (``apply_project_functions``). A name that is not in the
    file, or a function that returns something other than a DataFrame,
    stops the pull with one line that names it.

    Then the columns ``pii_columns`` names are dropped, after the treatment
    functions, so a function can still read one. A name in ``pii_columns``
    or ``not_pii`` that the treated rows do not have stops the pull, naming
    it (``_check_rows_have``), and so does any column left that looks like
    PII and that ``not_pii`` does not name (``_check_no_undeclared_pii``).
    Nothing is masked. Running the SQL and writing the table under
    ``write_table`` are left to the caller.
    """
    check_pull_settings(settings)
    treated = apply_project_functions(df, project_folder, settings["treatment_functions"])
    _check_rows_have(treated, settings["pii_columns"], "pii_columns")
    _check_rows_have(treated, settings["not_pii"], "not_pii")
    kept = treated.drop(columns=settings["pii_columns"])
    _check_no_undeclared_pii(kept, settings["not_pii"])
    return kept


def _check_rows_have(df: pd.DataFrame, names: list[str], setting: str) -> None:
    """Raise a ValueError naming the setting and each of its names that is not a column of df, so a misspelt name is caught."""
    missing = [name for name in names if name not in df.columns]
    if len(missing) == 1:
        raise ValueError(f"Setting {setting!r} names a column the rows do not have: {missing[0]!r}.")
    if missing:
        raise ValueError(
            f"Setting {setting!r} names columns the rows do not have: {', '.join(repr(name) for name in missing)}."
        )


def _check_no_undeclared_pii(df: pd.DataFrame, not_pii: list[str]) -> None:
    """Raise a ValueError naming each column of df that looks like PII and that ``not_pii`` does not name.

    A column looks like PII by the pandas EDA package's test of its name
    and, for a text column, its values (``_pii_reasons``, which ``screen_pii``
    also uses). The message gives each column with its reasons, in column
    order, and quotes no value.
    """
    flagged = []
    for name in df.columns:
        if name in not_pii:
            continue
        reasons = _pii_reasons(df, name)
        if reasons:
            flagged.append(f"{name} ({', '.join(reasons)})")
    if flagged:
        raise ValueError(
            f"These columns look like PII and are in neither pii_columns nor not_pii: {', '.join(flagged)}. "
            "Add each to pii_columns, to drop it, or to not_pii."
        )
