"""Features of a polars DataFrame against a target."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
import seaborn as sns
from IPython.display import display

from ._helpers import (
    _categorical_columns,
    _check_columns,
    _display_form,
    _numeric_columns,
    _sample_note,
    _sample_rows,
    _top_counts,
)

# Names of the levels and rows that are not a feature's own values.
ALL_ROWS = "(all rows)"
ALL_SEGMENTS = "(all)"
OTHER = "(other)"
MISSING = "(missing)"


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
    _check_columns(df, [target], df.columns, "target")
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
        if sample.height < with_target.height:
            title = f"{title} ({_sample_note(sample.height, with_target.height)})"
        ax.set_title(title)
        ax.set_xlabel(target)
        ax.set_ylabel("")
        fig.tight_layout()
        plt.show()
        plt.close(fig)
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
    segment_levels, segments = _levels(known, segment, n_segments, n_segments)
    every_row = pl.Series([True] * known.height, dtype=pl.Boolean)
    all_counts = _counts_at_each_level(known[target], feature_levels, every_row)
    column_groups = [_n_and_target_rate(all_counts)]
    for level in segments:
        counts = _counts_at_each_level(known[target], feature_levels, segment_levels == level)
        column_groups.append(_n_and_target_rate(counts))
    table = pd.concat(
        column_groups, axis=1, keys=[ALL_SEGMENTS] + segments, names=["segment", "statistic"]
    )
    display(_display_form(table))
    return table


def _missing_values_as_in_pandas(df: pl.DataFrame) -> pl.DataFrame:
    """Store df's missing values as pandas would, so both packages show the same levels.

    NaN becomes null, so that it counts as missing. An integer column with
    missing values (anywhere, even in rows whose target is missing) becomes
    floats, as pandas stores it, so that its levels read "1.0" in both
    packages.
    """
    df = df.with_columns(cs.float().fill_nan(None))
    with_missing = [
        name for name, dtype in df.schema.items() if dtype.is_integer() and df[name].null_count() > 0
    ]
    return df.with_columns(pl.col(with_missing).cast(pl.Float64))


def _check_target(df: pl.DataFrame, target: str) -> None:
    """Raise a ValueError unless target is a column of df that holds only 0/1 or True/False.

    Missing values aside: the target must be boolean, or integers or floats
    that are all 0 or 1. The error names the target. NaN must already be
    null (see _missing_values_as_in_pandas).
    """
    _check_columns(df, [target], df.columns, "target")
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
    """Map (all rows), then each feature, to its (row_levels, order), as made by _levels.

    (all rows) is the baseline: one level, (all rows), holding every row of
    known.
    """
    feature_levels = {ALL_ROWS: (pl.Series([ALL_ROWS] * known.height, dtype=pl.String), [ALL_ROWS])}
    for name in features:
        feature_levels[name] = _levels(known, name, top_n, n_buckets)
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


def _levels(df: pl.DataFrame, name: str, top_n: int, n_buckets: int) -> tuple[pl.Series, list[str]]:
    """Each row's level of feature name, and the feature's levels in the order to show them.

    A numeric feature is cut into at most n_buckets levels, a categorical
    one keeps its top_n most frequent values (see target_rate_table). Every
    level is text. df must have been through _missing_values_as_in_pandas
    (NaN already null, integers with nulls already floats). Returns a String Series with
    one level per row of df, and the list of levels.
    """
    if name in _numeric_columns(df):
        return _numeric_levels(df[name], n_buckets)
    return _categorical_levels(df[name], top_n)


def _categorical_levels(column: pl.Series, top_n: int) -> tuple[pl.Series, list[str]]:
    """Each row's level of a categorical column, and its levels in order.

    The levels are the top_n most frequent values, most frequent first,
    then (other) and (missing) if any rows have them.
    """
    top = _top_counts(column, top_n)["value"].to_list()
    labels = [str(value) for value in top]
    row_levels = column.to_frame("value").select(
        pl.when(pl.col("value").is_null())
        .then(pl.lit(MISSING))
        .otherwise(pl.col("value").replace_strict(top, labels, default=OTHER, return_dtype=pl.String))
    ).to_series()
    order = labels + [level for level in [OTHER, MISSING] if (row_levels == level).any()]
    return row_levels, order


def _numeric_levels(column: pl.Series, n_buckets: int) -> tuple[pl.Series, list[str]]:
    """Each row's level of a numeric column, and its levels in order.

    With n_buckets or fewer distinct values, each value is a level;
    otherwise the levels are pd.qcut's equal-frequency buckets, labelled
    with their interval text. Both in value order, then (missing) if any
    rows have it. -0.0 is shown as 0.0, so the two zeros make one level.
    NaN must already be null.
    """
    if column.dtype.is_float():
        # -0.0 equals 0.0 but prints as "-0.0", which would split the zeros' rows.
        column = column.replace(-0.0, 0.0)
    values = column.drop_nulls()
    if values.n_unique() <= n_buckets:
        distinct = values.unique().sort().to_list()
        order = [str(value) for value in distinct]
        row_levels = column.replace_strict(distinct, order, default=None, return_dtype=pl.String)
    else:
        edges = _bucket_edges(values, n_buckets)
        order = _bucket_labels(edges)
        # As in pd.qcut, a value goes in the first bucket whose upper edge is
        # at or above it; the inner edges are enough, since every value lies
        # between the first edge and the last.
        inner_edges = pl.Series(edges[1:-1], dtype=pl.Float64)
        bucket = inner_edges.search_sorted(column.cast(pl.Float64), side="left")
        row_levels = pl.Series(order, dtype=pl.String).gather(bucket)
        row_levels = pl.select(pl.when(column.is_not_null()).then(row_levels)).to_series()
    row_levels = row_levels.fill_null(MISSING)
    if column.null_count() > 0:
        order.append(MISSING)
    return row_levels, order


# _bucket_edges, _bucket_labels, _label_precision and _round_edge copy how
# pd.qcut makes and labels its buckets, so the levels match pandas exactly.
# They mirror pandas/core/reshape/tile.py (pandas 2.3): qcut's quantiles, then
# _format_labels, _infer_precision and _round_frac.


def _bucket_edges(values: pl.Series, n_buckets: int) -> list[float]:
    """The edges of the equal-frequency buckets that pd.qcut makes of values, in order.

    pd.qcut takes the 0, 1/n_buckets, ..., 1 quantiles of the values with
    linear interpolation, and drops repeated edges. Its quantiles come from
    numpy's percentile, called on percents; this makes the same call, so the
    edges match pandas to the last bit. (polars' own quantile can differ in
    the last bit, which moves a value that sits on an edge to the next bucket.)
    """
    percents = np.linspace(0, 1, n_buckets + 1) * 100
    edges = np.percentile(values.to_numpy(), percents, method="linear")
    return list(dict.fromkeys(edges.tolist()))


def _bucket_labels(edges: list[float]) -> list[str]:
    """Label the buckets between edges with pandas' interval text, as pd.qcut does.

    The edges are rounded (see _label_precision and _round_edge), then the
    first is lowered by one unit in its last digit, so that the smallest
    value is inside the first bucket: edges 2, 7.3333, 18 give
    '(1.999, 7.333]' and '(7.333, 18.0]'. (pandas' _format_labels)
    """
    precision = _label_precision(edges)
    rounded = [_round_edge(edge, precision) for edge in edges]
    rounded[0] = rounded[0] - 10 ** (-precision)
    return [f"({left}, {right}]" for left, right in zip(rounded[:-1], rounded[1:])]


def _label_precision(edges: list[float]) -> int:
    """The fewest digits, from 3 to 19, that keep the rounded edges apart; 3 if none does.

    (pandas' _infer_precision)
    """
    for precision in range(3, 20):
        if len({_round_edge(edge, precision) for edge in edges}) == len(edges):
            return precision
    return 3


def _round_edge(edge: float, precision: int) -> float:
    """Round a bucket edge for its label, with numpy's rounding. (pandas' _round_frac)

    An edge of 1 or more in size keeps precision decimals; a smaller one
    keeps precision significant digits. 0, inf and NaN are left as they are.
    """
    if edge == 0 or not np.isfinite(edge):
        return edge
    if abs(edge) >= 1:
        return np.around(edge, precision)
    # The decimals that keep precision significant digits: 0.0123 with precision 3 keeps 4.
    digits = -int(np.floor(np.log10(abs(edge)))) - 1 + precision
    return np.around(edge, digits)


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
