"""Checks before fitting: each stops an experiment with one line that names the column or the row set at fault."""

import pandas as pd

from ..eda.pandas_eda._helpers import _check_columns_exist, _check_target


def check_table(df: pd.DataFrame, settings: dict) -> None:
    """Stop the experiment when the table ``df`` cannot be fitted on as ``settings`` describe it; return nothing.

    ``settings`` is the experiment's checked settings. Raises a ValueError
    with one line, in this order, when:

    - the target is not in ``df``, holds anything but 0/1 integers or
      True/False (the toolkit's target rules), or has a missing value;
    - the key is not in ``df``, or has a duplicate key (a value that more
      than one row has; missing values are left out);
    - a listed feature is not in ``df``, naming every such feature.
    """
    _check_binary_target(df, settings["target"])
    _check_unique_key(df, settings["key"])
    _check_features_in_table(df, settings["features"])


def _check_binary_target(df: pd.DataFrame, target: str) -> None:
    """Raise a ValueError when the target is not in df, is not 0/1 or True/False, or has a missing value."""
    _check_target(df, target)
    n_missing = int(df[target].isna().sum())
    if n_missing > 0:
        raise ValueError(f"Target {target!r} has {n_missing:,} missing values.")


def _check_unique_key(df: pd.DataFrame, key: str) -> None:
    """Raise a ValueError naming the key, its count of duplicate keys and the one whose second row comes first."""
    _check_columns_exist(df, [key])
    values = df[key].dropna()
    duplicate_keys = values[values.duplicated()].unique()
    if len(duplicate_keys) > 0:
        raise ValueError(f"Key {key!r} has {len(duplicate_keys):,} duplicate keys, such as {duplicate_keys[0]!r}.")


def _check_features_in_table(df: pd.DataFrame, features: list[str]) -> None:
    """Raise a ValueError naming every listed feature that is not in df, in the order they are listed."""
    absent = [feature for feature in features if feature not in df.columns]
    if absent:
        raise ValueError(f"Features not in the DataFrame: {_names(absent)}.")


def _names(names: list[str]) -> str:
    """The names written as one line of quoted names, such as 'plan', 'income'."""
    return ", ".join(repr(name) for name in names)
