"""Features of a polars DataFrame against a target."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
import seaborn as sns
from IPython.display import display
from matplotlib.colors import TwoSlopeNorm
from sklearn.metrics import roc_auc_score

from ._helpers import (
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _column_levels,
    _display_form,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _sample_rows,
    _show_and_close,
    _with_sample_note,
)

# Names of the rows and columns that are not a feature's own levels
# (OTHER and MISSING, shared with other topic modules, are in _helpers).
ALL_ROWS = "(all rows)"
ALL_SEGMENTS = "(all)"


def plot_numeric_by_target(
    df: pl.DataFrame, target: str, columns: list[str] | None = None, max_rows: int = 100_000
) -> pd.DataFrame:
    """Draw one 8x4-inch violin plot figure per numeric feature, split by the classes of target.

    Shows which features separate the classes. Each figure is titled with
    the feature's name and has one violin per class, in sorted class order;
    a feature with no values gets an empty figure titled "(all missing)".
    The target's distinct values are the classes whatever its dtype, so a
    0/1 integer target works as it is. The target is never plotted as a
    feature. ``columns`` restricts the plot to those numeric features; by
    default every numeric column other than the target is plotted. Each
    figure is shown and closed before the next is drawn, in column order.

    Displays and returns a pandas table with one row per feature and class,
    in feature order then sorted class order: ``feature``, ``class``, and
    the ``mean`` and ``median`` of the feature's non-missing values in that
    class. The table is computed in polars on all rows, never on a sample.
    It is displayed rounded to 3 decimals and returned at full precision;
    its index is a plain 0..n, so no index column is added.

    Rows where the target is missing are left out of the plot and the table.
    As in pandas, null and NaN both count as missing.

    When more than ``max_rows`` rows have a target, the violins are drawn
    from a seeded random sample of ``max_rows`` of them (the same sample on
    every run) and each figure's title ends "(sample of N of M rows)".

    With no numeric features or no rows, prints a one-line message, draws
    nothing, and displays and returns the empty table.
    """
    _check_columns_exist(df, [target])
    features = [name for name in _numeric_columns(df) if name != target]
    if columns is None:
        columns = features
    else:
        _check_columns(df, columns, features, "numeric feature")
    # Turn NaN into missing (null) so polars matches pandas; then drop rows with no target.
    with_target = df.select(target, *columns).with_columns(cs.float().fill_nan(None))
    with_target = with_target.filter(pl.col(target).is_not_null())
    table = _means_and_medians_by_class(with_target, target, columns)
    if not columns:
        print("No numeric features to plot.")
        display(_display_form(table))
        return table
    if with_target.height == 0:
        print("No rows to plot.")
        display(_display_form(table))
        return table

    sample = _sample_rows(with_target, max_rows)
    # Classes become text so seaborn treats them as categories, in sorted order.
    class_names = [str(value) for value in sample[target]]
    classes = [str(value) for value in table["class"].unique()]
    for name in columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        if sample[name].null_count() < sample.height:
            sns.violinplot(x=class_names, y=sample[name].to_numpy(), order=classes, ax=ax)
            title = name
        else:
            title = f"{name} (all missing)"
        ax.set_title(_with_sample_note(title, sample.height, with_target.height))
        ax.set_xlabel(target)
        ax.set_ylabel("")
        _show_and_close(fig)
    display(_display_form(table))
    return table


def _means_and_medians_by_class(df: pl.DataFrame, target: str, columns: list[str]) -> pd.DataFrame:
    """The mean and median of each feature in columns for each class of target.

    Computed in polars; returned as a pandas DataFrame with one row per
    feature and class, in the order of columns, then classes in sorted
    order, with ``feature``, ``class``, ``mean`` and ``median``. Null
    feature values are ignored; a class with no values of a feature gets
    NaN. NaN must already be null, and rows whose target is missing must
    already be left out (polars keeps a null class, pandas does not). With
    no columns or no rows the table is empty but has the same columns.
    """
    if not columns or df.height == 0:
        empty = pd.DataFrame(columns=["feature", "class", "mean", "median"])
        return empty.astype({"mean": "float64", "median": "float64"})
    parts = []
    for name in columns:
        # Rename the two columns first, so a target named "mean" or "median"
        # cannot clash with the statistics.
        pair = df.select(pl.col(target).alias("class"), pl.col(name).alias("value"))
        stats = pair.group_by("class").agg(
            pl.col("value").mean().alias("mean"), pl.col("value").median().alias("median")
        )
        stats = stats.sort("class")
        part = pd.DataFrame(
            {
                "feature": name,
                "class": stats["class"].to_numpy(),
                "mean": stats["mean"].to_numpy(),
                "median": stats["median"].to_numpy(),
            }
        )
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def target_rate_table(
    df: pl.DataFrame,
    target: str,
    columns: list[str] | None = None,
    top_n: int = 10,
    n_buckets: int = 10,
) -> pd.DataFrame:
    """Display and return the target rate at each level of each feature, as a pandas DataFrame.

    ``target`` must hold only 0/1 integers or True/False, missing values
    aside; 1/True is the positive class. Anything else raises a ValueError
    naming the target. Rows with a missing target are dropped before
    anything is counted. As in pandas, null and NaN both count as missing,
    in the target and in the features.

    The features are every categorical (string, category, boolean) and
    numeric (integer or float) column other than the target, in column
    order, or only the named ``columns``, in the order given. Datetime
    columns are never features.

    The levels of a feature, in the order shown:

    - categorical: its ``top_n`` most frequent values, most frequent first
      (ties go to the value that sorts first as text), then ``(other)`` for
      all the other values, if there are any;
    - numeric with ``n_buckets`` or fewer distinct values: each value, in
      value order (-0.0 is shown as 0.0, one level with it);
    - other numeric: equal-frequency buckets, the same as pandas'
      ``pd.qcut(q=n_buckets, duplicates="drop")`` makes, in value order and
      labelled with pandas' interval text, such as ``(22.0, 28.0]``. A
      bucket that holds no rows (possible when many values tie) is still
      shown, with ``n`` 0;
    - then ``(missing)``, if the feature has missing values.

    Levels are shown as text (``"1"``, ``"True"``, ``"(22.0, 28.0]"``), so
    the values of different features can share one index. An integer
    feature with missing values (even only in rows whose target is missing)
    is shown as floats (``"1.0"``), as pandas, which stores such a column
    as floats, shows it.

    The table is indexed by (``feature``, ``level``). Its first row,
    (``(all rows)``, ``(all rows)``), is the baseline over all rows with a
    known target. The columns are plain numbers:

    - ``n``: the rows at the level
    - ``pct_rows``: ``n`` as a percent (0 to 100) of all rows with a known target
    - ``n_positive``: the rows at the level whose target is the positive class
    - ``target_rate``: ``n_positive / n``, a fraction from 0 to 1

    Edge cases:

    - no rows with a known target (such as an empty frame): only the
      ``(all rows)`` row, with ``n`` and ``n_positive`` 0, and ``pct_rows``
      and ``target_rate`` missing (0 / 0);
    - a target that is all one class: every ``target_rate`` is 0, or every
      one is 1;
    - an all-missing feature: one level, ``(missing)``, holding every row;
    - a constant feature: one level, its value (then ``(missing)``, if any);
    - a single row: the row is the one level of each feature;
    - no features left once the target and datetimes are left out: only the
      ``(all rows)`` row.

    Displays the table with its index as columns (``feature`` and
    ``level``), rounded to 3 decimals; returns it indexed, at full
    precision.
    """
    df = _missing_values_as_in_pandas(df)
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    features = _target_features(df, target, columns)
    feature_levels = _feature_levels(known, features, top_n, n_buckets)
    every_row = pl.Series([True] * known.height, dtype=pl.Boolean)
    table = _counts_at_each_level(known[target], feature_levels, every_row)
    table.insert(1, "pct_rows", table["n"] / known.height * 100)
    table["target_rate"] = table["n_positive"] / table["n"]
    display(_display_form(table))
    return table


def target_rate_by_segment(
    df: pl.DataFrame,
    target: str,
    segment: str,
    columns: list[str] | None = None,
    top_n: int = 10,
    n_buckets: int = 10,
    n_segments: int = 5,
) -> pd.DataFrame:
    """Display and return the target rate at each level of each feature, split by segment, as a pandas DataFrame.

    Shows whether a feature's target rates differ from one segment to
    another (a two-way interaction). The target, the features and their
    levels follow the rules of target_rate_table: a binary 0/1 or
    True/False ``target`` (anything else raises a ValueError), rows with a
    missing target dropped, the categorical and numeric features other than
    the target (or only the named ``columns``), and levels formed with
    ``top_n`` and ``n_buckets``, shown as text. As in pandas, null and NaN
    both count as missing, and an integer column with missing values is
    shown as floats (``"1.0"``).

    The segments are the levels of the feature ``segment``, formed by the
    same rules with ``n_segments`` in place of both ``top_n`` and
    ``n_buckets``: a categorical segment's ``n_segments`` most frequent
    values, then ``(other)``; a numeric segment's values, or its
    ``n_segments`` equal-frequency buckets (the same as pandas' ``pd.qcut``
    makes); then ``(missing)``. The segment and the target are never rows.
    A ``segment`` that is the target, is not a column, or is not
    categorical or numeric (such as a datetime) raises a ValueError, and so
    does naming the segment in ``columns``.

    The table is indexed by (``feature``, ``level``), with the
    (``(all rows)``, ``(all rows)``) baseline first. Its columns have two
    levels, ``segment`` then ``statistic``: first the ``(all)`` column
    group, over all rows, then one column group per segment, in the
    segment's level order. Each column group holds plain numbers:

    - ``n``: the rows at the level in the segment
    - ``target_rate``: the share of them whose target is the positive class,
      a fraction from 0 to 1

    A level with no rows in a segment shows ``n`` 0 and a missing
    ``target_rate``. Small cells are shown as they are; read the rate
    with its ``n``.

    Edge cases, as in target_rate_table:

    - no rows with a known target (such as an empty frame): only the
      ``(all rows)`` row and only the ``(all)`` column group, with ``n`` 0 and
      ``target_rate`` missing (0 / 0);
    - a target that is all one class: every ``target_rate`` is 0, or every
      one is 1, except the missing rates of cells with no rows;
    - an all-missing feature: one level, ``(missing)``; an all-missing
      segment: one segment, ``(missing)``;
    - a constant feature: one level; a constant segment: one segment;
    - a single row: one level of each feature and one segment;
    - an empty bucket of the segment (possible when many values tie): its
      column group is shown, with ``n`` 0 in every row;
    - no features left once the target, the segment and datetimes are left
      out: only the ``(all rows)`` row, with every column group.

    Displays the table with its index as columns (``feature`` and
    ``level``) and its two-level headers flattened to ``segment |
    statistic`` (such as ``(all) | n`` and ``female | target_rate``),
    rounded to 3 decimals; returns it indexed, with its two-level
    columns, at full precision.
    """
    table = _target_rate_by_segment(df, target, segment, columns, top_n, n_buckets, n_segments)
    display(_display_form(table))
    return table


def _target_rate_by_segment(
    df: pl.DataFrame,
    target: str,
    segment: str,
    columns: list[str] | None,
    top_n: int,
    n_buckets: int,
    n_segments: int,
) -> pd.DataFrame:
    """Check the arguments and return the table target_rate_by_segment shows, without showing it."""
    df = _missing_values_as_in_pandas(df)
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    if segment == target:
        raise ValueError(f"Segment {segment!r} is the target.")
    _check_columns(df, [segment], _categorical_and_numeric_columns(df), "categorical or numeric")
    if columns is not None and segment in columns:
        raise ValueError(f"Column {segment!r} is the segment, so it cannot be a feature.")
    features = [name for name in _target_features(df, target, columns) if name != segment]

    feature_levels = _feature_levels(known, features, top_n, n_buckets)
    segment_levels, segments = _column_levels(known, segment, n_segments, n_segments)
    every_row = pl.Series([True] * known.height, dtype=pl.Boolean)
    all_counts = _counts_at_each_level(known[target], feature_levels, every_row)
    column_groups = [_n_and_target_rate(all_counts)]
    for level in segments:
        counts = _counts_at_each_level(known[target], feature_levels, segment_levels == level)
        column_groups.append(_n_and_target_rate(counts))
    return pd.concat(
        column_groups, axis=1, keys=[ALL_SEGMENTS] + segments, names=["segment", "statistic"]
    )


def plot_target_rate_by_segment(
    df: pl.DataFrame,
    target: str,
    segment: str,
    columns: list[str] | None = None,
    top_n: int = 10,
    n_buckets: int = 10,
    n_segments: int = 5,
) -> None:
    """Draw one heatmap per feature of the target rates target_rate_by_segment shows.

    Takes the same arguments as target_rate_by_segment, with the same
    features, levels, segments and errors, and draws from the table that
    function returns, so the plot and the table never disagree. The table
    is counted on all rows, never on a sample, so there is no max_rows.

    One figure per feature, in column order, titled with the feature's
    name: its rows are the feature's levels, its columns ``(all)`` then the
    segments. Each cell is annotated with its target rate and its ``n``; a
    cell with ``n`` 0 is blank. The colours diverge around the overall
    target rate (the ``(all rows)`` baseline): blue from 0 up to it, red
    from it up to 1, each side reaching its full colour, so a level far
    below a low baseline stands out as much as one far above it. Each
    figure is 8 inches wide and grows taller with its number of levels; it
    is shown and closed before the next is drawn. With no features, prints
    a one-line message and draws nothing.

    Returns nothing.
    """
    table = _target_rate_by_segment(df, target, segment, columns, top_n, n_buckets, n_segments)
    _draw_target_rate_heatmaps(table, segment)


def _draw_target_rate_heatmaps(table: pd.DataFrame, segment: str) -> None:
    """Draw one heatmap per feature of table, a table made by _target_rate_by_segment."""
    features = [name for name in table.index.unique("feature") if name != ALL_ROWS]
    if not features:
        print("No features to plot.")
        return
    baseline = table.loc[(ALL_ROWS, ALL_ROWS), (ALL_SEGMENTS, "target_rate")]
    # Blue from 0 up to the baseline, red from the baseline up to 1, each side
    # to its own end colour. TwoSlopeNorm needs 0 < baseline < 1; at a
    # baseline of 0 or 1 every rate equals it, so the empty side is stretched
    # past the scale to keep the baseline's colour neutral.
    colours = TwoSlopeNorm(vcenter=baseline, vmin=0 if baseline > 0 else -1, vmax=1 if baseline < 1 else 2)
    for name in features:
        rates = table.loc[name].xs("target_rate", axis=1, level="statistic")
        counts = table.loc[name].xs("n", axis=1, level="statistic")
        labels = rates.map(lambda rate: f"{rate:.2f}") + counts.map(lambda n: f"\nn={n}")
        fig, ax = plt.subplots(figsize=(8, 1.5 + 0.5 * len(rates)))
        sns.heatmap(
            rates,
            norm=colours,
            cmap="vlag",
            annot=labels,
            fmt="",
            xticklabels=True,
            yticklabels=True,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel(segment)
        ax.set_ylabel("")
        _show_and_close(fig)


def _check_target(df: pl.DataFrame, target: str) -> None:
    """Raise a ValueError unless target is a column of df that holds only 0/1 or True/False.

    Missing values aside: the target must be boolean, or integers or floats
    that are all 0 or 1. The error names the target. NaN must already be
    null (see _missing_values_as_in_pandas).
    """
    _check_columns_exist(df, [target])
    values = df[target].drop_nulls()
    if values.dtype.is_integer() or values.dtype.is_float():
        binary = ((values == 0) | (values == 1)).all()
    else:
        binary = values.dtype in (pl.Boolean, pl.Null)
    if not binary:
        raise ValueError(f"Target {target!r} must hold only 0/1 integers or True/False.")


def _rows_with_known_target(df: pl.DataFrame, target: str) -> pl.DataFrame:
    """Return the rows of df where target is known, with target as 0/1 integers.

    So the target's sum counts the positive class. Check the target with
    _check_target first.
    """
    known = df.filter(pl.col(target).is_not_null())
    return known.with_columns(pl.col(target).cast(pl.Int64))


def _categorical_and_numeric_columns(df: pl.DataFrame) -> list[str]:
    """Name the columns that can be features or a segment, in column order.

    These are the categorical and numeric columns; datetimes are left out.
    """
    usable = _categorical_columns(df) + _numeric_columns(df)
    return [name for name in df.columns if name in usable]


def _target_features(df: pl.DataFrame, target: str, columns: list[str] | None) -> list[str]:
    """Name the features to show against target.

    By default, every categorical and numeric column other than target, in
    column order; datetime columns are never features. With ``columns``,
    those features, after checking each is one of them.
    """
    features = [name for name in _categorical_and_numeric_columns(df) if name != target]
    if columns is None:
        return features
    _check_columns(df, columns, features, "categorical or numeric feature")
    return list(columns)


def _feature_levels(
    known: pl.DataFrame, features: list[str], top_n: int, n_buckets: int
) -> dict[str, tuple[pl.Series, list[str]]]:
    """Map (all rows), then each feature, to its (row_levels, order), as made by _column_levels.

    (all rows) is the baseline: one level, (all rows), holding every row of
    known.
    """
    feature_levels = {ALL_ROWS: (pl.Series([ALL_ROWS] * known.height, dtype=pl.String), [ALL_ROWS])}
    for name in features:
        feature_levels[name] = _column_levels(known, name, top_n, n_buckets)
    return feature_levels


def _counts_at_each_level(
    target: pl.Series, feature_levels: dict[str, tuple[pl.Series, list[str]]], rows: pl.Series
) -> pd.DataFrame:
    """Count n and n_positive at each (feature, level), over the rows where rows is True.

    target holds 0/1 integers; feature_levels comes from _feature_levels;
    rows is True for the rows to count. All are in the same row order.
    Returns a pandas DataFrame with one row per (feature, level), in order,
    indexed by (``feature``, ``level``); a level with no rows gets 0.
    """
    parts = [
        _level_counts(target.filter(rows), row_levels.filter(rows), order)
        for row_levels, order in feature_levels.values()
    ]
    return pd.concat(parts, keys=list(feature_levels), names=["feature", "level"])


def _n_and_target_rate(counts: pd.DataFrame) -> pd.DataFrame:
    """Keep n from counts (made by _counts_at_each_level) and add target_rate, n_positive / n.

    A level with no rows gets a missing rate (0 / 0).
    """
    return pd.DataFrame({"n": counts["n"], "target_rate": counts["n_positive"] / counts["n"]})


def _level_counts(target: pl.Series, row_levels: pl.Series, order: list[str]) -> pd.DataFrame:
    """Count the rows (n) and positive-class rows (n_positive) at each level.

    target holds 0/1 integers and row_levels each row's level, in the same
    row order. Counted in polars; returned as a pandas DataFrame with one
    row per level of order, in that order. A level with no rows gets 0.
    """
    rows = pl.DataFrame({"level": row_levels, "target": target})
    counts = rows.group_by("level").agg(n=pl.len(), n_positive=pl.col("target").sum())
    levels = pl.DataFrame({"level": order}, schema={"level": pl.String})
    counts = levels.join(counts, on="level", how="left", maintain_order="left").fill_null(0)
    return pd.DataFrame(
        {"n": counts["n"].to_numpy(), "n_positive": counts["n_positive"].to_numpy()},
        index=pd.Index(order, name="level"),
    ).astype("int64")


def rank_features(
    df: pl.DataFrame,
    target: str,
    columns: list[str] | None = None,
    top_n: int = 10,
    n_buckets: int = 10,
) -> pd.DataFrame:
    """Display and return every feature scored against a binary target, strongest first, as a pandas DataFrame.

    Says which target rate tables to read first. The target, the features
    and their levels follow the rules of target_rate_table: a binary 0/1 or
    True/False ``target`` (anything else raises a ValueError), rows with a
    missing target left out, the categorical and numeric features other
    than the target (or only the named ``columns``), and levels formed with
    ``top_n`` and ``n_buckets``, ``(other)`` and ``(missing)`` included. As
    in pandas, null and NaN both count as missing.

    One row per feature, with a plain 0..n index:

    - ``feature``: the feature's name
    - ``n_levels``: the number of levels target_rate_table shows for it
    - ``cramers_v``: Cramér's V of the table of its levels against the two
      classes, from 0 to 1, with no bias correction: the square root of
      chi-square over the number of rows, where chi-square is the sum of
      (observed - expected)^2 / expected. A feature with a single level, or
      a target with a single class, scores 0.
    - ``auc``: numeric features only, from the rows where the feature is
      present: the chance that a row of the positive class has a higher
      value than a row of the other class, ties counting half. Above 0.5
      when higher values go with the positive class, below 0.5 when lower
      values do. Missing for a categorical feature, and when either class
      has no rows with a value.
    - ``iv``: the information value, the sum of the ``iv_part`` that
      woe_table shows at each of the feature's levels. 0 or more; 0 for a
      target with a single class.

    Rows are ordered by ``cramers_v``, strongest first; ties keep column
    order. Displays the table rounded to 3 decimals; returns it at full
    precision.
    """
    df = _missing_values_as_in_pandas(df)
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    features = _target_features(df, target, columns)
    numeric = _numeric_columns(known)
    n_positive_rows = int(known[target].sum())
    n_other_rows = known.height - n_positive_rows
    rows = []
    for name in features:
        row_levels, order = _column_levels(known, name, top_n, n_buckets)
        counts = _level_counts(known[target], row_levels, order)
        auc = _auc(known[target], known[name]) if name in numeric else float("nan")
        # Missing iv_parts (a single-class target, a level with no rows) add nothing.
        iv = _woe_and_iv_part(counts, n_positive_rows, n_other_rows)["iv_part"].sum()
        rows.append([name, len(order), _cramers_v(counts), auc, iv])
    table = pd.DataFrame(rows, columns=["feature", "n_levels", "cramers_v", "auc", "iv"])
    table = table.astype(
        {"n_levels": "int64", "cramers_v": "float64", "auc": "float64", "iv": "float64"}
    )
    table = table.sort_values("cramers_v", ascending=False, kind="stable", ignore_index=True)
    display(_display_form(table))
    return table


def _cramers_v(counts: pd.DataFrame) -> float:
    """Cramér's V of a feature's levels against the two classes, from its counts.

    counts comes from _level_counts: n and n_positive at each level. The
    table is each level's positive and other-class rows; chi-square is the
    sum of (observed - expected)^2 / expected, where expected is the level's
    rows times the class's share of all rows. V = sqrt(chi-square / rows),
    with no bias correction. Levels with no rows are left out; fewer than
    two levels or two classes left scores 0.
    """
    counts = counts[counts["n"] > 0]
    observed = np.column_stack([counts["n_positive"], counts["n"] - counts["n_positive"]])
    level_rows = observed.sum(axis=1)
    class_rows = observed.sum(axis=0)
    if len(level_rows) < 2 or (class_rows == 0).any():
        return 0.0
    n_rows = observed.sum()
    expected = np.outer(level_rows, class_rows) / n_rows
    chi_square = ((observed - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi_square / n_rows))


def _auc(target: pl.Series, feature: pl.Series) -> float:
    """The chance that a positive-class row has a higher feature value than an other-class row.

    Ties count half (scikit-learn's ROC AUC). target holds 0/1 integers;
    rows where the feature is missing are left out (NaN must already be
    null). Missing (NaN) when either class has no rows with a value.
    """
    present = feature.is_not_null()
    if target.filter(present).n_unique() < 2:
        return float("nan")
    return float(roc_auc_score(target.filter(present).to_numpy(), feature.filter(present).to_numpy()))


def woe_table(
    df: pl.DataFrame,
    target: str,
    columns: list[str] | None = None,
    top_n: int = 10,
    n_buckets: int = 10,
) -> pd.DataFrame:
    """Display and return the weight of evidence of each level of each feature, as a pandas DataFrame.

    The target, the features and their levels are those of
    target_rate_table: a binary 0/1 or True/False ``target`` (anything else
    raises a ValueError), rows with a missing target left out, the
    categorical and numeric features other than the target (or only the
    named ``columns``), and levels formed with ``top_n`` and ``n_buckets``,
    ``(other)`` and ``(missing)`` included, shown as text. As in pandas,
    null and NaN both count as missing.

    The table is indexed by (``feature``, ``level``), with no ``(all rows)``
    row. The columns are plain numbers:

    - ``n``: the rows at the level
    - ``n_positive``: the rows at the level whose target is the positive class
    - ``pct_positive``: ``n_positive`` as a percent (0 to 100) of all the
      positive class's rows
    - ``pct_other``: the level's other-class rows as a percent of all the
      other class's rows
    - ``woe``: the weight of evidence, the natural log of ``pct_positive``
      over ``pct_other``. Above 0, the level leans towards the positive class.
    - ``iv_part``: the level's part of the feature's information value, the
      difference of the two shares, as fractions, times ``woe``:
      (``pct_positive`` - ``pct_other``) / 100 * ``woe``.

    A level where both classes have rows can be checked by hand from these
    columns. A level where one class has no rows would get an infinite
    ``woe``, so half a row is added to both of its counts for ``woe`` and
    ``iv_part`` only; its counts and percents are shown as counted. A level
    with no rows (an empty bucket) gets a missing ``woe`` and ``iv_part``.
    A target with a single class (or no rows) gives a missing ``woe`` and
    ``iv_part`` at every level. rank_features shows each feature's
    information value, the sum of its ``iv_part``, as ``iv``.

    Displays the table with its index as columns (``feature`` and
    ``level``), rounded to 3 decimals; returns it indexed, at full
    precision.
    """
    df = _missing_values_as_in_pandas(df)
    _check_target(df, target)
    known = _rows_with_known_target(df, target)
    features = _target_features(df, target, columns)
    feature_levels = _feature_levels(known, features, top_n, n_buckets)
    every_row = pl.Series([True] * known.height, dtype=pl.Boolean)
    counts = _counts_at_each_level(known[target], feature_levels, every_row)
    n_rows, n_positive_rows = counts.loc[(ALL_ROWS, ALL_ROWS)]
    counts = counts.drop(index=ALL_ROWS, level="feature")
    table = _woe_and_iv_part(counts, n_positive_rows, n_rows - n_positive_rows)
    display(_display_form(table))
    return table


def _woe_and_iv_part(counts: pd.DataFrame, n_positive_rows: int, n_other_rows: int) -> pd.DataFrame:
    """Add pct_positive, pct_other, woe and iv_part to counts, as woe_table shows them.

    counts is a pandas DataFrame of n and n_positive at each level (from
    _level_counts or _counts_at_each_level); n_positive_rows and
    n_other_rows are the rows of each class over all levels. A level where
    exactly one class has no rows gets half a row added to both of its
    counts for woe and iv_part only. With a class that has no rows at all,
    woe and iv_part are missing.
    """
    n_other = counts["n"] - counts["n_positive"]
    table = counts.copy()
    table["pct_positive"] = counts["n_positive"] / n_positive_rows * 100
    table["pct_other"] = n_other / n_other_rows * 100
    if n_positive_rows == 0 or n_other_rows == 0:
        table["woe"] = float("nan")
        table["iv_part"] = float("nan")
        return table
    one_class_only = (counts["n_positive"] == 0) != (n_other == 0)
    added = one_class_only * 0.5
    positive_share = (counts["n_positive"] + added) / n_positive_rows
    other_share = (n_other + added) / n_other_rows
    table["woe"] = np.log(positive_share / other_share)
    table["iv_part"] = (positive_share - other_share) * table["woe"]
    return table
