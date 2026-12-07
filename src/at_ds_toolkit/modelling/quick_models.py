"""Quick models of a pandas DataFrame against a binary target."""

import numpy as np
import pandas as pd
from IPython.display import display
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ..eda.pandas_eda._helpers import (
    MISSING,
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


def _lightgbm_features(known: pd.DataFrame, features: list[str], n_levels: int) -> pd.DataFrame:
    """The features as LightGBM takes them, one column each, with known's index.

    A numeric feature is itself, as floats. A categorical feature is its
    n_levels most frequent levels, then (other), by the level rules of the
    target rate tables, as a pandas category. Missing values stay missing.
    """
    columns = {}
    for name in features:
        if name in _numeric_columns(known):
            columns[name] = known[name].astype("float64")
        else:
            row_levels, order = _categorical_levels(known[name], n_levels)
            levels = [level for level in order if level != MISSING]
            columns[name] = pd.Categorical(row_levels.where(known[name].notna()), categories=levels)
    return pd.DataFrame(columns, index=known.index)


def _lightgbm_model(method: str, seed: int) -> LGBMClassifier:
    """A LightGBM classifier: a random forest for method "rf", boosted trees for "boosted".

    Any other method raises a ValueError. Both run on one thread with
    LightGBM's deterministic mode, so the same data and seed give the same
    model, and print nothing.
    """
    if method == "rf":
        # Random forest mode fails unless each tree sees a sample of the rows
        # (subsample below 1, with subsample_freq above 0) or of the features.
        return LGBMClassifier(
            boosting_type="rf",
            n_estimators=200,
            subsample=0.632,
            subsample_freq=1,
            colsample_bytree=0.6,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    if method == "boosted":
        return LGBMClassifier(
            boosting_type="gbdt",
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    raise ValueError(f"Method {method!r} is not one of 'rf' or 'boosted'.")


def quick_importance(
    df: pd.DataFrame,
    target: str,
    columns: list[str] | None = None,
    method: str = "rf",
    n_levels: int = 10,
    test_pct: float = 30,
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Display and return how far one model's AUC on held-out rows drops when each feature is shuffled.

    Says what a model would use, and whether the target can be predicted at
    all. The target follows the rules of target_rate_table: a binary 0/1 or
    True/False ``target`` (anything else raises a ValueError), with rows
    with a missing target left out. A target with a single class raises a
    ValueError. The features are the categorical and numeric columns other
    than the target, or only the named ``columns`` (each must be one of
    them); date columns are never features. A categorical feature is its
    ``n_levels`` most frequent levels, then (other), by the level rules of
    the target rate tables, and goes to LightGBM as a category. Missing
    values stay missing; LightGBM handles them. A feature named
    ``(random noise)``, drawn from a generator seeded with ``seed``, is
    added last.

    ``test_pct`` percent of the rows are held out at random with ``seed``,
    each class keeping its share, and one LightGBM model is fitted on the
    other rows. With ``method="rf"`` (the default) it is a random forest:
    200 trees, each fitted on a random 63.2% of the fitting rows
    (``subsample=0.632``, drawn afresh for every tree) and a random 60% of
    the features (``colsample_bytree=0.6``), with its predictions averaged.
    With ``method="boosted"`` it is LightGBM's boosted trees, with its
    default settings (100 trees, learning rate 0.1). Any other method
    raises a ValueError. Trees of both have LightGBM's default size: at
    most 31 leaves, each with at least 20 rows. The model is thrown away
    after the call.

    Prints the model's AUC on the held-out rows, with the rows fitted and
    scored. When that AUC is 0.95 or above, prints a second line saying
    this is rarely real and a feature may hold the target's answer.

    Importance is scikit-learn's permutation importance on the held-out
    rows, scored by AUC: each feature's values are shuffled among them
    ``n_repeats`` times. One row per feature, with a plain 0..n index:

    - ``feature``: the feature's name, or ``(random noise)``
    - ``auc_drop``: the held-out AUC less the AUC with the feature
      shuffled, averaged over the shuffles; it can be below 0
    - ``auc_drop_std``: the standard deviation of that drop over the
      shuffles

    Rows are ordered by ``auc_drop``, largest first; ties keep the
    features' column order (the order given in ``columns``), with
    ``(random noise)`` last among them. The same data and seed give the
    same table. Displays the table rounded to 3 decimals; returns it at
    full precision.
    """
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    _check_both_classes(known, target)
    features = _target_features(df, target, columns)
    model = _lightgbm_model(method, seed)
    x = _lightgbm_features(known, features, n_levels)
    x["(random noise)"] = np.random.default_rng(seed).normal(size=len(x))
    x_fit, x_held_out, y_fit, y_held_out = train_test_split(
        x, known[target], test_size=test_pct / 100, stratify=known[target], random_state=seed
    )
    model.fit(x_fit, y_fit)
    auc = roc_auc_score(y_held_out, model.predict_proba(x_held_out)[:, 1])
    print(
        f"AUC on the held-out rows: {auc:.3f} "
        f"(fitted on {len(x_fit):,} rows, scored on {len(x_held_out):,} held-out rows)"
    )
    if auc >= 0.95:
        print(
            "An AUC of 0.95 or above is rarely real: a feature may hold the target's answer. "
            "Check the top features for leakage."
        )
    shuffled = permutation_importance(
        model, x_held_out, y_held_out, scoring="roc_auc", n_repeats=n_repeats, random_state=seed
    )
    table = pd.DataFrame(
        {
            "feature": list(x.columns),
            "auc_drop": shuffled.importances_mean,
            "auc_drop_std": shuffled.importances_std,
        }
    )
    table = table.sort_values("auc_drop", ascending=False, kind="stable", ignore_index=True)
    display(_display_form(table))
    return table
