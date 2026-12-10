"""Quick models of a pandas DataFrame against a binary target."""

import math
from itertools import combinations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ..eda.pandas_eda._helpers import (
    MISSING,
    _categorical_levels,
    _check_target,
    _display_form,
    _numeric_columns,
    _numeric_features,
    _rows_with_known_target,
    _show_whole,
    _target_features,
)

# The name of the column of random noise that quick_importance adds beside the features.
NOISE = "(random noise)"


def _check_both_classes(known: pd.DataFrame, target: str) -> None:
    """Raise a ValueError unless the rows with a known target hold both classes.

    known holds those rows, with target as 0/1 integers.
    """
    if known[target].nunique() < 2:
        raise ValueError(f"Target {target!r} has a single class: a model needs both classes.")


def _check_test_pct(test_pct: float) -> None:
    """Raise a ValueError naming test_pct unless it is above 0 and below 100, so some rows are held out and some fitted."""
    if not 0 < test_pct < 100:
        raise ValueError(f"test_pct must be above 0 and below 100, not {test_pct!r}.")


def _in_dataset_order(df: pd.DataFrame, names: list[str]) -> list[str]:
    """Return names in the order of df's columns, whatever the order they were given in."""
    return [name for name in df.columns if name in names]


def _best_split(known: pd.DataFrame, target: str, name: str, min_rows_pct: float) -> dict:
    """One row of best_single_splits' table for the feature name, keyed by column.

    known holds the rows with a known target, as 0/1 integers. A tree of
    depth 1 is fitted on the rows where the feature is present, each side
    holding at least min_rows_pct percent of them. When it finds no cut,
    the row holds only the feature's name and n_missing.
    """
    present = known[known[name].notna()]
    n_missing = len(known) - len(present)
    no_split = {"feature": name, "n_missing": n_missing}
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
    return {
        "feature": name,
        "threshold": threshold,
        "n_below": below.sum(),
        "target_rate_below": rate_below,
        "n_above": (~below).sum(),
        "target_rate_above": rate_above,
        "rate_gap": abs(rate_below - rate_above),
        "n_missing": n_missing,
    }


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
    (each must be one of them), in the dataset's column order whatever the
    order named; categorical and date columns are left out.

    For each feature, a scikit-learn decision tree of depth 1 (one cut, by
    Gini impurity) is fitted on all the rows where the feature is present,
    none held out, with each side holding at least ``min_rows_pct`` percent
    of those rows. ``min_rows_pct`` must be above 0 and at most 50 (no cut
    gives both sides more than half the rows); any other raises a
    ValueError.

    One row per feature, with a plain 0..n index:

    - ``feature``: the feature's name
    - ``threshold``: the cut, midway between two neighbouring values
    - ``n_below`` and ``target_rate_below``: the rows at or under the
      threshold, and the share of them in the positive class
    - ``n_above`` and ``target_rate_above``: the same for the rows over it
    - ``rate_gap``: the absolute difference of the two target rates
    - ``n_missing``: the rows where the feature is missing, left out of
      the cut

    The three counts are whole numbers; ``n_below`` and ``n_above`` are
    pandas nullable integers (``Int64``), so a feature with no cut can
    leave them missing (shown as ``<NA>``).

    A feature with a single value, too few rows to give each side its
    share, or values in the rows of one class only, has no cut: every
    value but ``feature`` and ``n_missing`` is missing. Rows are ordered
    by ``rate_gap``, largest first, ties in the dataset's column order,
    features with no cut last. Displays the table whole, rounded to 3 decimals;
    returns it at full precision.
    """
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    _check_both_classes(known, target)
    if not 0 < min_rows_pct <= 50:
        raise ValueError(f"min_rows_pct must be above 0 and at most 50, not {min_rows_pct!r}.")
    features = _in_dataset_order(df, _numeric_features(df, target, columns))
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
            "n_below": "Int64",
            "target_rate_below": "float64",
            "n_above": "Int64",
            "target_rate_above": "float64",
            "rate_gap": "float64",
            "n_missing": "int64",
        }
    )
    table = table.sort_values("rate_gap", ascending=False, kind="stable", ignore_index=True)
    _show_whole(_display_form(table))
    return table


def _lightgbm_features(known: pd.DataFrame, features: list[str], n_levels: int) -> pd.DataFrame:
    """The features as LightGBM takes them, one column each, with known's index.

    A numeric feature is itself, as floats. A categorical feature is its
    n_levels most frequent levels, then (other), by the level rules of the
    target rate tables, as a pandas category whose categories are the
    levels' places (0 for the first). Missing values stay missing.
    """
    numeric = _numeric_columns(known)
    columns = {}
    for name in features:
        if name in numeric:
            columns[name] = known[name].astype("float64")
        else:
            row_levels, order = _categorical_levels(known[name], n_levels)
            n_kept = len([level for level in order if level != MISSING])
            # Code -1 leaves a row missing.
            codes = row_levels.where(known[name].notna(), -1)
            columns[name] = pd.Categorical.from_codes(codes, categories=range(n_kept))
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
    them), in the dataset's column order whatever the order named; date
    columns are never features. A categorical feature is its
    ``n_levels`` most frequent levels, then (other), by the level rules of
    the target rate tables, and goes to LightGBM as a category. Missing
    values stay missing; LightGBM handles them. A feature named
    ``(random noise)``, drawn from a generator seeded with ``seed``, is
    added last; a feature of the data already named ``(random noise)``
    raises a ValueError naming it.

    ``test_pct`` percent of the rows are held out at random with ``seed``,
    each class keeping its share, and one LightGBM model is fitted on the
    other rows. ``test_pct`` must be above 0 and below 100; any other
    raises a ValueError. Too few rows to put both classes among both the fitting
    rows and the held-out rows (such as a class with a single row) raise a
    ValueError naming the target. With ``method="rf"`` (the default) it is a random forest:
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
    dataset's column order (whatever the order named in ``columns``), with
    ``(random noise)`` last among them. The same data and seed give the
    same table. Displays the table whole, rounded to 3 decimals; returns it at
    full precision.
    """
    _check_test_pct(test_pct)
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    _check_both_classes(known, target)
    features = _in_dataset_order(df, _target_features(df, target, columns))
    if NOISE in features:
        raise ValueError(
            f"Feature {NOISE!r} clashes with the generated noise feature of the same name: "
            "rename it, or leave it out of columns."
        )
    model = _lightgbm_model(method, seed)
    x = _lightgbm_features(known, features, n_levels)
    x[NOISE] = np.random.default_rng(seed).normal(size=len(x))
    fit_rows, held_rows = _held_out_split(known, target, test_pct, seed)
    x_fit, y_fit = x.iloc[fit_rows], known[target].iloc[fit_rows]
    x_held_out, y_held_out = x.iloc[held_rows], known[target].iloc[held_rows]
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
    _show_whole(_display_form(table))
    return table


def _held_out_split(known: pd.DataFrame, target: str, test_pct: float, seed: int) -> list[np.ndarray]:
    """Choose the held-out rows: return the positions in known of the fitting rows and of the held-out rows.

    test_pct percent of the rows are held out, chosen at random with seed,
    each class keeping its share. known holds the rows with a known target.
    Raises a ValueError naming target unless the fitting rows and the
    held-out rows each hold a row of both classes, as AUC needs.
    """
    y = known[target]
    too_few = (
        f"Target {target!r} has too few rows to put both classes among both the fitting rows "
        f"and the held-out rows (test_pct={test_pct!r})."
    )
    # scikit-learn holds out test_pct percent of the rows, rounded up, and
    # refuses a class of 1 row or a side with fewer rows than classes.
    n_held = math.ceil(test_pct / 100 * len(known))
    if y.value_counts().min() < 2 or min(n_held, len(known) - n_held) < 2:
        raise ValueError(too_few)
    positions = np.arange(len(known))
    fit_rows, held_rows = train_test_split(positions, test_size=test_pct / 100, stratify=y, random_state=seed)
    # Its rounding can still leave a rare class's rows all on one side.
    if y.iloc[fit_rows].nunique() < 2 or y.iloc[held_rows].nunique() < 2:
        raise ValueError(too_few)
    return [fit_rows, held_rows]


def _tree_inputs(known: pd.DataFrame, features: list[str], n_levels: int) -> dict[str, np.ndarray]:
    """The columns each feature enters a tree as, by feature: one row per row of known, as floats.

    A numeric feature enters as itself, with missing values left missing
    for the tree to handle. A categorical feature enters as one yes/no
    (1/0) column per level: its n_levels most frequent levels, (other) and
    (missing), by the level rules of the target rate tables.
    """
    numeric = _numeric_columns(known)
    inputs = {}
    for name in features:
        if name in numeric:
            inputs[name] = known[[name]].astype("float64").to_numpy()
        else:
            row_levels, order = _categorical_levels(known[name], n_levels)
            yes_no = [(row_levels == place).to_numpy(dtype="float64") for place in range(len(order))]
            inputs[name] = np.column_stack(yes_no)
    return inputs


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
) -> list[dict]:
    """The rows of top_feature_pairs' table, one per pair keyed by column, before sorting.

    known holds the rows with a known target, as 0/1 integers. Fits and
    scores a tree for each feature alone, then one for each pair of the
    features _paired_features keeps, and prints how many trees were fitted
    on how many rows.
    """
    fit_rows, held_rows = _held_out_split(known, target, test_pct, seed)
    y = known[target].to_numpy()
    inputs = _tree_inputs(known, features, n_levels)
    auc_alone = {name: _tree_auc(inputs[name], y, fit_rows, held_rows, max_depth, seed) for name in features}
    rows = []
    for a, b in combinations(_paired_features(features, auc_alone, max_features), 2):
        auc = _tree_auc(np.hstack([inputs[a], inputs[b]]), y, fit_rows, held_rows, max_depth, seed)
        rows.append(
            {
                "feature_a": a,
                "feature_b": b,
                "auc": auc,
                "auc_a": auc_alone[a],
                "auc_b": auc_alone[b],
                "auc_gain": auc - max(auc_alone[a], auc_alone[b]),
            }
        )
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
    them), in the dataset's column order whatever the order named; date
    columns are never features.

    ``test_pct`` percent of the rows are held out, chosen at random with
    ``seed``, each class keeping its share; the rest are the fitting rows.
    ``test_pct`` must be above 0 and below 100; any other raises a
    ValueError. Too few rows to put both classes among both (such as a class with a
    single row) raise a ValueError naming the target. One scikit-learn
    decision tree is fitted for every pair of features and one for each
    feature alone, all at most ``max_depth`` deep, on the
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

    - ``feature_a`` and ``feature_b``: the two features, in the
      dataset's column order
    - ``auc``: the AUC of the pair's tree
    - ``auc_a`` and ``auc_b``: the AUC of the tree on each feature alone
    - ``auc_gain``: ``auc`` minus the larger of ``auc_a`` and ``auc_b``

    Rows are ordered by ``auc_gain``, largest first, ties in the dataset's
    column order, and only the first ``top_n`` are kept. Fewer than two features give an
    empty table. The same data and ``seed`` give the same table; no tree
    is kept. Displays the table whole, rounded to 3 decimals; returns it at full
    precision.
    """
    _check_test_pct(test_pct)
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    _check_both_classes(known, target)
    features = _in_dataset_order(df, _target_features(df, target, columns))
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
    _show_whole(_display_form(table))
    return table
