"""Quick models of a pandas DataFrame against a binary target."""

from itertools import combinations

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ..eda.pandas_eda._helpers import (
    _categorical_levels,
    _check_columns,
    _check_target,
    _display_form,
    _numeric_columns,
    _rows_with_known_target,
    _target_features,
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


def _held_out_split(known: pd.DataFrame, target: str, test_pct: float, seed: int) -> list[np.ndarray]:
    """Choose the held-out rows: return the positions in known of the fitting rows and of the held-out rows.

    test_pct percent of the rows are held out, chosen at random with seed,
    each class keeping its share. known holds the rows with a known target.
    """
    positions = np.arange(len(known))
    return train_test_split(positions, test_size=test_pct / 100, stratify=known[target], random_state=seed)


def _tree_input(known: pd.DataFrame, name: str, n_levels: int) -> np.ndarray:
    """The columns the feature name enters a tree as: one row per row of known, as floats.

    A numeric feature enters as itself, with missing values left missing
    for the tree to handle. A categorical feature enters as one yes/no
    (1/0) column per level: its n_levels most frequent levels, (other) and
    (missing), by the level rules of the target rate tables.
    """
    if name in _numeric_columns(known):
        return known[[name]].astype("float64").to_numpy()
    row_levels, order = _categorical_levels(known[name], n_levels)
    return np.column_stack([(row_levels == level).to_numpy(dtype="float64") for level in order])


def _tree_auc(
    x: np.ndarray, y: np.ndarray, fit_rows: np.ndarray, held_rows: np.ndarray, max_depth: int, seed: int
) -> float:
    """Fit one small tree on the fitting rows of x and y, and score it by AUC on the held-out rows.

    The tree is at most max_depth deep, with no leaf smaller than 1% of the
    fitting rows. Each held-out row is scored by the share of the positive
    class in the leaf it falls in.
    """
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=0.01, random_state=seed)
    tree.fit(x[fit_rows], y[fit_rows])
    return float(roc_auc_score(y[held_rows], tree.predict_proba(x[held_rows])[:, 1]))


def _paired_features(features: list[str], auc_alone: dict[str, float], max_features: int) -> list[str]:
    """Name the features to pair, in the order of features.

    With max_features features or fewer, all of them. With more, only the
    max_features with the highest AUC alone (ties to the one that comes
    first), and one printed line says how many were left out.
    """
    if len(features) <= max_features:
        return features
    best = sorted(features, key=lambda name: auc_alone[name], reverse=True)[:max_features]
    print(
        f"{len(features) - max_features:,} of {len(features):,} features were left out of the pairs: "
        f"only the {max_features:,} with the highest AUC alone were paired."
    )
    return [name for name in features if name in best]


def _scan_pairs(
    known: pd.DataFrame,
    target: str,
    features: list[str],
    max_depth: int,
    max_features: int,
    n_levels: int,
    test_pct: float,
    seed: int,
) -> list[list]:
    """The rows of top_feature_pairs' table, one per pair, before sorting.

    known holds the rows with a known target, as 0/1 integers. Fits and
    scores a tree for each feature alone, then one for each pair of the
    features _paired_features keeps, and prints how many trees were fitted
    on how many rows.
    """
    fit_rows, held_rows = _held_out_split(known, target, test_pct, seed)
    y = known[target].to_numpy()
    inputs = {name: _tree_input(known, name, n_levels) for name in features}
    auc_alone = {name: _tree_auc(inputs[name], y, fit_rows, held_rows, max_depth, seed) for name in features}
    rows = []
    for a, b in combinations(_paired_features(features, auc_alone, max_features), 2):
        auc = _tree_auc(np.hstack([inputs[a], inputs[b]]), y, fit_rows, held_rows, max_depth, seed)
        rows.append([a, b, auc, auc_alone[a], auc_alone[b], auc - max(auc_alone[a], auc_alone[b])])
    print(
        f"Fitted {len(features) + len(rows):,} trees on {len(fit_rows):,} rows "
        f"and scored them on {len(held_rows):,} held-out rows."
    )
    return rows


def top_feature_pairs(
    df: pd.DataFrame,
    target: str,
    columns: list[str] | None = None,
    top_n: int = 10,
    max_depth: int = 3,
    max_features: int = 50,
    n_levels: int = 10,
    test_pct: float = 30,
    seed: int = 0,
) -> pd.DataFrame:
    """Display and return the pairs of features whose small tree gains most over either feature alone.

    Finds features that work together, including ones that say little
    alone. The target follows the rules of target_rate_table: a binary 0/1
    or True/False ``target`` (anything else raises a ValueError), with rows
    with a missing target left out. A target with a single class raises a
    ValueError. The features are the categorical and numeric columns other
    than the target, or only the named ``columns`` (each must be one of
    them); date columns are never features.

    ``test_pct`` percent of the rows are held out, chosen at random with
    ``seed``, each class keeping its share; the rest are the fitting rows.
    One scikit-learn decision tree is fitted for every pair of features
    and one for each feature alone, all at most ``max_depth`` deep, on the
    same fitting rows, with no leaf smaller than 1% of them. Each tree is
    scored by its AUC on the held-out rows, each row scored by the share
    of the positive class in the leaf it falls in.

    A numeric feature enters a tree as itself, with missing values handled
    by the tree. A categorical feature enters as one yes/no column per
    level: its ``n_levels`` most frequent levels, ``(other)`` and
    ``(missing)``, by the level rules of the target rate tables.

    With ``max_features`` features or fewer, every pair is fitted. With
    more, only the ``max_features`` features with the highest AUC alone are
    paired, and a printed line says how many were left out. A printed line
    gives the number of trees fitted and the rows fitted and scored.

    One row per pair, with a plain 0..n index:

    - ``feature_a`` and ``feature_b``: the two features, in column order
    - ``auc``: the AUC of the pair's tree
    - ``auc_a`` and ``auc_b``: the AUC of the tree on each feature alone
    - ``auc_gain``: ``auc`` minus the larger of ``auc_a`` and ``auc_b``

    Rows are ordered by ``auc_gain``, largest first, ties in column order,
    and only the first ``top_n`` are kept. Fewer than two features give an
    empty table. The same data and ``seed`` give the same table; no tree
    is kept. Displays the table rounded to 3 decimals; returns it at full
    precision.
    """
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    _check_both_classes(known, target)
    features = _target_features(df, target, columns)
    rows = []
    if len(features) >= 2:
        rows = _scan_pairs(known, target, features, max_depth, max_features, n_levels, test_pct, seed)
    table = pd.DataFrame(rows, columns=["feature_a", "feature_b", "auc", "auc_a", "auc_b", "auc_gain"])
    table = table.astype(
        {
            "feature_a": "object",
            "feature_b": "object",
            "auc": "float64",
            "auc_a": "float64",
            "auc_b": "float64",
            "auc_gain": "float64",
        }
    )
    table = table.sort_values("auc_gain", ascending=False, kind="stable", ignore_index=True).head(top_n)
    display(_display_form(table))
    return table
