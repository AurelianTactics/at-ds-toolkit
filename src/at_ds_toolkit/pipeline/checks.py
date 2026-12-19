"""Checks before fitting: each stops an experiment with one line that names the column or the row set at fault."""

import pandas as pd

from ..eda.pandas_eda._helpers import _check_columns_exist, _check_target
from .row_sets import ROW_SETS


def check_table(df: pd.DataFrame, settings: dict) -> None:
    """Stop the experiment when the table ``df`` cannot be fitted on as ``settings`` describe it; return nothing.

    ``settings`` is the experiment's checked settings, their defaults filled.
    Raises a ValueError with one line, in this order, when:

    - the target is not in ``df``, holds anything but 0/1 integers or
      True/False (the toolkit's target rules), or has a missing value;
    - the key is not in ``df``, or has a duplicate key (a value that more
      than one row has; missing values are left out);
    - the key is among the features or the segments, so that its values are
      never written into the record as levels;
    - a listed feature is not in ``df``, naming every such feature.
    """
    _check_binary_target(df, settings["target"])
    _check_unique_key(df, settings["key"])
    _check_key_is_not_a_feature_or_segment(settings["key"], settings["features"], settings["segments"])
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


def _check_key_is_not_a_feature_or_segment(key: str, features: list[str], segments: list[str]) -> None:
    """Raise a ValueError naming the key when it is among the features, or else among the segments."""
    if key in features:
        raise ValueError(f"Key {key!r} is among the features: the key is never a feature.")
    if key in segments:
        raise ValueError(f"Key {key!r} is among the segments: the key is never a segment.")


def _check_features_in_table(df: pd.DataFrame, features: list[str]) -> None:
    """Raise a ValueError naming every listed feature that is not in df, in the order they are listed."""
    absent = [feature for feature in features if feature not in df.columns]
    if absent:
        raise ValueError(f"Features not in the DataFrame: {_names(absent)}.")


def check_row_sets(df: pd.DataFrame, settings: dict, row_sets: pd.Series) -> None:
    """Stop the experiment when a row set cannot be fitted on or judged; return nothing.

    ``df`` is the table, already through ``check_table``, ``settings`` the
    experiment's checked settings and ``row_sets`` each row's row set, as
    ``assign_row_sets`` returns it. Raises a ValueError with one line, in
    this order, when:

    - a row set has no rows, or its target holds a single class (named 0
      or 1), naming the first such row set in the order test,
      training, validation;
    - a listed feature is a constant column in the training rows (a
      single distinct non-missing value), naming every such feature.
    """
    _check_both_classes_in_each_row_set(df[settings["target"]], row_sets)
    _check_no_constant_features(df.loc[row_sets == "training", settings["features"]])


def _check_both_classes_in_each_row_set(target: pd.Series, row_sets: pd.Series) -> None:
    """Raise a ValueError naming the first row set that has no rows or whose target holds a single class."""
    y = target.astype("int64")
    for row_set in ROW_SETS:
        classes = y[row_sets == row_set].unique()
        if len(classes) == 0:
            raise ValueError(f"Row set {row_set!r} has no rows.")
        if len(classes) == 1:
            raise ValueError(f"Row set {row_set!r} holds a single class, {classes[0]}: it needs both.")


def _check_no_constant_features(training: pd.DataFrame) -> None:
    """Raise a ValueError naming every feature that has a single distinct non-missing value in the training rows."""
    constant = [feature for feature in training.columns if training[feature].nunique() == 1]
    if constant:
        raise ValueError(f"Features that are constant columns in the training rows: {_names(constant)}.")


def _names(names: list[str]) -> str:
    """The names written as one line of quoted names, such as 'plan', 'income'."""
    return ", ".join(repr(name) for name in names)
