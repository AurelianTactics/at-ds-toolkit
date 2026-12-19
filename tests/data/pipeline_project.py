"""Hand-built data for the pull and features stages: a project's one Python file, its rows and its settings.

``PROJECT_FUNCTIONS`` is the text of a project's ``functions.py``, which
``write_project`` writes into a folder. Applied to ``ROWS``:

- ``drop_negative_amounts`` keeps ids 1 and 3 (amounts 5.0 and 2.0);
- ``double_amount`` then ``add_one`` gives 2 * amount + 1: 11.0 and 5.0;
- ``add_one`` then ``double_amount`` gives 2 * (amount + 1): 12.0 and 6.0,
  so the order of the functions shows in the result;
- ``add_amount_band`` adds ``amount_band``, "high" for an amount of 5 or
  more and "low" below it, and fits nothing;
- ``add_email_domain`` adds ``email_domain``, the text after the ``@`` of
  ``email``, so a treatment function can read a PII column.

``returns_a_list`` returns something other than a DataFrame, and
``LIMIT`` is a name of the file that is not a function.
"""

from pathlib import Path

PROJECT_FUNCTIONS = '''\
"""A test project's treatment and feature functions."""

import pandas as pd

LIMIT = 3


def drop_negative_amounts(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["amount"] >= 0]


def double_amount(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(amount=df["amount"] * 2)


def add_one(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(amount=df["amount"] + 1)


def add_amount_band(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(amount_band=df["amount"].ge(5).map({True: "high", False: "low"}))


def add_email_domain(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(email_domain=df["email"].str.split("@").str[1])


def returns_a_list(df: pd.DataFrame) -> list:
    return list(df.columns)
'''

ROWS = {"id": [1, 2, 3], "amount": [5.0, -1.0, 2.0]}

PULL = {
    "sql": "pull.sql",
    "treatment_functions": ["drop_negative_amounts", "double_amount", "add_one"],
    "write_table": "CHURN",
    "overwrite": False,
    "max_rows": 1_000,
    "pii_columns": [],
    "not_pii": [],
}

FEATURES = {
    "read_table": "CHURN",
    "feature_functions": ["add_amount_band"],
    "write_table": "CHURN_FEATURES_V1",
    "overwrite": False,
}


def write_project(folder: Path) -> Path:
    """Write ``PROJECT_FUNCTIONS`` as the project's ``functions.py`` in folder, and return folder."""
    (folder / "functions.py").write_text(PROJECT_FUNCTIONS, encoding="utf-8")
    return folder
