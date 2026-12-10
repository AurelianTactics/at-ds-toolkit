"""Categorical and numeric summaries, and level counts, of a pandas DataFrame."""

import itertools

import pandas as pd

from ._helpers import (
    MISSING,
    OTHER,
    ROWS,
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _check_no_reserved_labels,
    _column_levels,
    _display_form,
    _numeric_columns,
    _pair_counts,
    _show_whole,
    _similar_levels_of_column,
    _top_counts,
    _zero_without_sign,
)


def categorical_summary(df: pd.DataFrame, rare_pct: float = 1) -> pd.DataFrame:
    """Display and return the categorical summary: one row per categorical column.

    Categorical columns are string, category and boolean columns. The table
    is indexed by column name, with:

    - ``n_unique``: the number of distinct non-missing values
    - ``top``: the most frequent non-missing value; on a tie, the value that
      sorts first as text, whatever the declared order of the categories
    - ``top_pct``: the percent of all rows (0 to 100) holding ``top``
    - ``n_rare``: the number of rare levels, the distinct non-missing
      values each held by less than ``rare_pct`` percent (0 to 100) of all
      rows

    For an all-missing column, ``n_unique`` and ``n_rare`` are 0 and ``top``
    and ``top_pct`` are missing. With no categorical columns, or no rows,
    the table is empty.

    Displays the table whole, with its index as columns (a ``column`` column),
    rounded to 3 decimals; returns it indexed, at full precision.
    """
    columns = _categorical_columns(df) if len(df) > 0 else []
    names, n_unique, top, top_pct, n_rare = [], [], [], [], []
    for name in columns:
        counts = _top_counts(df[name], 1)
        names.append(name)
        n_unique.append(df[name].nunique())
        n_rare.append(_count_rare_levels(df[name], rare_pct))
        if len(counts) == 0:
            top.append(None)
            top_pct.append(float("nan"))
        else:
            top.append(counts.index[0])
            top_pct.append(counts.iloc[0] / len(df) * 100)

    summary = pd.DataFrame(
        {"n_unique": n_unique, "top": top, "top_pct": top_pct, "n_rare": n_rare}, index=names
    ).astype({"n_unique": "int64", "top": "object", "top_pct": "float64", "n_rare": "int64"})
    _show_whole(_display_form(summary))
    return summary


def _count_rare_levels(column: pd.Series, rare_pct: float) -> int:
    """Count the distinct non-missing values of column each held by less than rare_pct percent of all its rows."""
    counts = _top_counts(column, len(column))
    return int((counts / len(column) * 100 < rare_pct).sum())


def numeric_summary(df: pd.DataFrame, percentiles: list[float] | None = None) -> pd.DataFrame:
    """Display and return the numeric summary of a dataset.

    One row per numeric column (integer or float; booleans are not numeric),
    indexed by column name. The columns are pandas ``describe`` statistics,
    count of non-missing values, mean, std, min, the percentiles and max,
    then ``n_zeros`` (values equal to zero) and ``n_unique`` (distinct
    non-missing values), then:

    - ``skew``: the sample skewness, as pandas ``skew`` gives it. Above 0,
      the column has a long tail of large values; below 0, of small ones.
      0 for a column with a single distinct value, missing with fewer than
      three values.
    - ``n_outliers``: the outliers, values more than 1.5 times the
      interquartile range (75% less 25%) below the first quartile or above
      the third, with quartiles by linear interpolation, whatever the
      requested percentiles. The values a box plot marks.

    ``percentiles`` are fractions between 0 and 1, as in ``describe``,
    e.g. ``[0.01, 0.99]``. The default is ``[0.25, 0.5, 0.75]``. Only the
    requested percentiles appear, labelled as ``describe`` labels them ('1%').

    With no numeric columns, or no rows, the table is empty but has the
    usual columns.

    Displays the table whole, with its index as columns (a ``column`` column),
    rounded to 3 decimals and with ``count`` as a whole number; returns it
    indexed, at full precision.
    """
    if percentiles is None:
        percentiles = [0.25, 0.5, 0.75]
    numeric = df[_numeric_columns(df)]
    if numeric.empty:
        summary = pd.DataFrame(columns=_numeric_summary_columns(percentiles))
    else:
        summary = _describe(numeric, percentiles).T
        summary["n_zeros"] = (numeric == 0).sum()
        summary["n_unique"] = numeric.nunique()
        summary["skew"] = numeric.skew()
        summary["n_outliers"] = _count_outliers(numeric)
    _show_whole(_display_form(summary).astype({"count": "int64"}))
    return summary


def _count_outliers(numeric: pd.DataFrame) -> pd.Series:
    """Count each column's values more than 1.5 interquartile ranges below the first quartile or above the third."""
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    spread = q3 - q1
    # Missing values compare as False, so they are never outliers.
    return ((numeric < q1 - 1.5 * spread) | (numeric > q3 + 1.5 * spread)).sum()


def _describe(numeric: pd.DataFrame, percentiles: list[float]) -> pd.DataFrame:
    """pandas ``describe`` of numeric, one row per statistic, with only the requested percentiles."""
    described = numeric.describe(percentiles=percentiles)
    if 0.5 not in percentiles:
        # pandas 2 describe always adds the median; show only the requested percentiles.
        described = described.drop(index="50%")
    return described


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as ``describe`` does."""
    describe_names = _describe(pd.DataFrame({"x": [0.0]}), percentiles).index
    return list(describe_names) + ["n_zeros", "n_unique", "skew", "n_outliers"]


def level_counts(df: pd.DataFrame, columns: list[str] | None = None, top_n: int = 10) -> pd.DataFrame:
    """Display and return the counts and percents of each column's levels.

    Every column of every dtype (categorical, numeric, datetime), in column
    order, or only the named ``columns``, in the order given. A column that
    is not in df raises a ValueError naming it.

    A column's levels, in the order shown:

    - its ``top_n`` most frequent non-missing values, most frequent first;
      ties go to the value that sorts first as text, as in the other
      summaries;
    - then ``(other)``, all its other values together, if there are any;
    - then ``(missing)``, if it has missing values, even when there are
      fewer of them than of the top values.

    Levels are text (``"3"``, ``"True"``, ``"2024-01-01 00:00:00"``), so the
    values of different columns can share one ``level`` column; -0.0 is
    shown as 0.0, one level with it.

    A categorical value whose text is a reserved label, ``(all)``,
    ``(all rows)``, ``(other)``, ``(missing)`` or ``(rows)``, would merge
    with the level or column of that name, so it raises a ValueError
    naming the column and the value.

    The table is long, one row per column and level, with a plain 0..n
    index: ``column``, ``level``, ``n`` (the rows at the level) and ``pct``
    (``n`` as a percent, 0 to 100, of all rows), so each column's ``pct``
    adds up to 100. An all-missing column has one level, ``(missing)``.
    With no rows, or no columns, the table is empty but has those columns.

    Displays the table whole, rounded to 3 decimals (no index column is added);
    returns it at full precision.
    """
    if columns is None:
        columns = list(df.columns)
    _check_columns_exist(df, columns)
    rows = []
    for name in columns:
        rows += _levels_of_column(df[name], top_n, len(df))
    table = pd.DataFrame(rows, columns=["column", "level", "n", "pct"])
    table = table.astype({"column": "object", "level": "object", "n": "int64", "pct": "float64"})
    _show_whole(_display_form(table))
    return table


def _levels_of_column(column: pd.Series, top_n: int, n_rows: int) -> list[tuple]:
    """One column's (column, level, n, pct) rows of the level_counts table, in level order.

    The rows are named by column.name. n_rows is the number of rows of the
    whole table, which pct is a percent of. See level_counts for the levels.
    """
    name = column.name
    _check_no_reserved_labels(column)
    column = _zero_without_sign(column)
    top = _top_counts(column, top_n)
    levels = [(str(value), count) for value, count in top.items()]
    n_other = column.notna().sum() - top.sum()
    if n_other > 0:
        levels.append((OTHER, n_other))
    n_missing = column.isna().sum()
    if n_missing > 0:
        levels.append((MISSING, n_missing))
    return [(name, level, n, n / n_rows * 100) for level, n in levels]


def cross_table(
    df: pd.DataFrame,
    row: str,
    column: str,
    percent: str | None = "row",
    top_n: int = 10,
    n_buckets: int = 10,
) -> pd.DataFrame:
    """Display and return the cross table of two columns: one cell per pair of their levels.

    ``row`` and ``column`` name two different categorical (string,
    category, boolean) or numeric (integer, float) columns. Their levels
    follow the rules of target_rate_table, shown as text: a categorical
    column's ``top_n`` most frequent values (ties go to the value that
    sorts first as text), then ``(other)``; a numeric column's values in
    value order, or, with more than ``n_buckets`` distinct values, its
    equal-frequency buckets (``pd.qcut``), such as ``(22.0, 28.0]``; then
    ``(missing)``. An unknown column, a date column, the same column given
    twice or an unknown ``percent`` raises a ValueError.

    The table is indexed by the row levels, the index named after ``row``.
    Its first column, ``(rows)``, counts the rows at each row level; then
    comes one column per level of ``column``, in level order, so a level
    named ``n`` or ``y`` gets its own column. Each cell is, by
    ``percent``:

    - ``"row"`` (the default): the percent (0 to 100) of its row's rows,
      so each row adds up to 100;
    - ``"column"``: the percent of its column level's rows, so each
      column adds up to 100;
    - ``"all"``: the percent of all rows, so the whole table adds up to 100;
    - ``None``: the count of rows.

    A pair of levels with no rows is 0, even in a row or column with no
    rows at all (an empty bucket). With no rows the table is empty, with
    only ``(rows)``.

    Displays the table whole, with the row levels as a plain column (named after
    ``row``), rounded to 3 decimals; returns it indexed, at full precision.
    """
    crossable = _categorical_columns(df) + _numeric_columns(df)
    _check_columns(df, [row, column], crossable, "categorical or numeric")
    if row == column:
        raise ValueError(f"Column {row!r} cannot be crossed with itself.")
    if percent not in ("row", "column", "all", None):
        raise ValueError(f"percent must be 'row', 'column', 'all' or None, not {percent!r}.")
    row_levels, row_order = _column_levels(df, row, top_n, n_buckets)
    column_levels, column_order = _column_levels(df, column, top_n, n_buckets)
    counts = _pair_counts(row_levels, column_levels, row_order, column_order)
    counts.index.name = row
    # Summed as int64, so that the row count stays a count when there are no column levels.
    n = counts.sum(axis=1).astype("int64").rename(ROWS)
    if percent == "row":
        cells = counts.div(n, axis=0) * 100
    elif percent == "column":
        cells = counts / counts.sum(axis=0) * 100
    elif percent == "all":
        cells = counts / n.sum() * 100
    else:
        cells = counts
    # A row or column level with no rows gives 0 / 0; its pairs have no rows, so 0.
    table = pd.concat([n.to_frame(), cells.fillna(0)], axis=1)
    _show_whole(_display_form(table))
    return table


def similar_levels(df: pd.DataFrame, columns: list[str] | None = None, n: int = 100) -> pd.DataFrame:
    """Display and return the largest groups of levels of categorical columns that are the same thing written differently.

    Every categorical column (string, category, boolean), in column order,
    or only the named ``columns``, in the order given. A named column that
    is not in df, or is not categorical, raises a ValueError naming it.

    A level's shared form is its text lowercased, with every run of
    characters that are not letters or digits made one space, and spaces at
    the ends removed: "Web Search", "web-search" and "WEB_SEARCH " all have
    the shared form "web search", but "E-mail" ("e mail") and "email" do
    not. A group is the levels of one column that share a form; only
    groups of two or more levels are listed. Missing values are not a level
    here.

    The table is long, one row per level, with a plain 0..n index:
    ``column``, ``shared_form``, ``level`` (the value as text) and ``n``
    (the rows at the level). The groups come by their total rows, most
    first, across all columns; ties go to the earlier column, then to the
    shared form that sorts first as text. Within a group the levels come by
    ``n``, most first (ties go to the level that sorts first as text).

    Whole groups are kept, in that order, while the table has at most ``n``
    rows; the largest group is always kept, even when it alone has more.
    When groups are left out, prints one line first, such as ``5 of 40
    groups of similar levels are shown, the largest first.``

    Displays the table whole, or prints ``No column has similar levels.`` when it
    is empty; returns it either way. df itself is not changed.
    """
    categorical = _categorical_columns(df)
    if columns is None:
        columns = categorical
    _check_columns(df, columns, categorical, "categorical")
    groups = []
    for name in columns:
        groups += _groups_of_rows(_similar_levels_of_column(df[name]))
    # Largest first. The sort is stable, so a tie keeps the order above: the earlier column, then the form.
    groups.sort(key=lambda group: sum(row["n"] for row in group), reverse=True)
    shown = _first_groups_up_to(groups, n)
    rows = [row for group in shown for row in group]
    table = pd.DataFrame(rows, columns=["column", "shared_form", "level", "n"])
    table = table.astype({"column": "object", "shared_form": "object", "level": "object", "n": "int64"})
    if table.empty:
        print("No column has similar levels.")
    else:
        if len(shown) < len(groups):
            print(f"{len(shown):,} of {len(groups):,} groups of similar levels are shown, the largest first.")
        _show_whole(table)
    return table


def _groups_of_rows(rows: list[dict]) -> list[list[dict]]:
    """Split one column's rows of the similar_levels table into its groups, one list per shared form, in order.

    The rows of a group are next to each other, as _similar_levels_of_column gives them.
    """
    return [list(group) for _, group in itertools.groupby(rows, key=lambda row: row["shared_form"])]


def _first_groups_up_to(groups: list[list[dict]], n: int) -> list[list[dict]]:
    """The first groups, kept whole, while their rows number at most n; the first group is always kept."""
    kept = groups[:1]
    n_rows = sum(len(group) for group in kept)
    for group in groups[1:]:
        n_rows += len(group)
        if n_rows > n:
            break
        kept.append(group)
    return kept
