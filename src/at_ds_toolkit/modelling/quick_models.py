"""Quick models of a pandas DataFrame against a binary target."""

import pandas as pd
from IPython.display import display
from sklearn.tree import DecisionTreeClassifier

from ..eda.pandas_eda._helpers import (
    _check_columns,
    _check_target,
    _display_form,
    _numeric_columns,
    _rows_with_known_target,
)


def _check_both_classes(known: pd.DataFrame, target: str) -> None:
    """Raise a ValueError unless the rows with a known target hold both classes.

    known holds those rows, with target as 0/1 integers.
    """
    if known[target].nunique() < 2:
        raise ValueError(f"Target {target!r} has a single class: a model needs both classes.")


def _numeric_features(df: pd.DataFrame, target: str, columns: list[str] | None) -> list[str]:
    """Name the numeric features: every numeric column other than target, in column order.

    With ``columns``, those columns, after checking each is a numeric feature.
    """
    features = [name for name in _numeric_columns(df) if name != target]
    if columns is None:
        return features
    _check_columns(df, columns, features, "numeric feature")
    return list(columns)


def _best_split(known: pd.DataFrame, target: str, name: str, min_rows_pct: float) -> list:
    """One row of best_single_splits' table for the feature name.

    known holds the rows with a known target, as 0/1 integers. A tree of
    depth 1 is fitted on the rows where the feature is present, each side
    holding at least min_rows_pct percent of them. When it finds no cut,
    every value but the feature's name and n_missing is missing.
    """
    present = known[known[name].notna()]
    n_missing = len(known) - len(present)
    no_split = [name] + [float("nan")] * 6 + [n_missing]
    if present.empty:
        return no_split
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=min_rows_pct / 100)
    tree.fit(present[[name]], present[target])
    # A tree with one node found no cut: a single value, too few rows, or one class.
    if tree.tree_.node_count == 1:
        return no_split
    threshold = float(tree.tree_.threshold[0])
    # The rows the tree sent to its left (at or under the threshold) side.
    below = tree.apply(present[[name]]) == tree.tree_.children_left[0]
    rate_below = present.loc[below, target].mean()
    rate_above = present.loc[~below, target].mean()
    return [
        name,
        threshold,
        below.sum(),
        rate_below,
        (~below).sum(),
        rate_above,
        abs(rate_below - rate_above),
        n_missing,
    ]


def best_single_splits(
    df: pd.DataFrame,
    target: str,
    columns: list[str] | None = None,
    min_rows_pct: float = 5,
) -> pd.DataFrame:
    """Display and return, for each numeric feature, the one cut that best separates the classes.

    Says where each numeric feature turns. The target follows the rules of
    target_rate_table: a binary 0/1 or True/False ``target`` (anything else
    raises a ValueError), with rows with a missing target left out. A
    target with a single class raises a ValueError. The features are the
    numeric columns other than the target, or only the named ``columns``
    (each must be one of them); categorical and date columns are left out.

    For each feature, a scikit-learn decision tree of depth 1 (one cut, by
    Gini impurity) is fitted on all the rows where the feature is present,
    none held out, with each side holding at least ``min_rows_pct`` percent
    of those rows.

    One row per feature, with a plain 0..n index:

    - ``feature``: the feature's name
    - ``threshold``: the cut, midway between two neighbouring values
    - ``n_below`` and ``target_rate_below``: the rows at or under the
      threshold, and the share of them in the positive class
    - ``n_above`` and ``target_rate_above``: the same for the rows over it
    - ``rate_gap``: the absolute difference of the two target rates
    - ``n_missing``: the rows where the feature is missing, left out of
      the cut

    A feature with a single value, too few rows to give each side its
    share, or values in the rows of one class only, has no cut: every
    value but ``feature`` and ``n_missing`` is missing. Rows are ordered by ``rate_gap``, largest first, ties in
    column order, features with no cut last. Displays the table rounded to
    3 decimals; returns it at full precision.
    """
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    _check_both_classes(known, target)
    features = _numeric_features(df, target, columns)
    rows = [_best_split(known, target, name, min_rows_pct) for name in features]
    table = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "threshold",
            "n_below",
            "target_rate_below",
            "n_above",
            "target_rate_above",
            "rate_gap",
            "n_missing",
        ],
    )
    table = table.astype(
        {
            "threshold": "float64",
            "n_below": "float64",
            "target_rate_below": "float64",
            "n_above": "float64",
            "target_rate_above": "float64",
            "rate_gap": "float64",
            "n_missing": "int64",
        }
    )
    table = table.sort_values("rate_gap", ascending=False, kind="stable", ignore_index=True)
    display(_display_form(table))
    return table
