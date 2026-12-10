"""Helpers shared by several polars_eda topic modules."""

import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
from IPython.display import display
from sklearn.metrics import roc_auc_score

# Names of the levels that are not one of a column's own values.
OTHER = "(other)"
MISSING = "(missing)"
# Names of the target tables' baseline row and their column group over all segments.
ALL_ROWS = "(all rows)"
ALL_SEGMENTS = "(all)"
# The cross table's row-count column, named like the other labels so that a level named "n" cannot share its name.
ROWS = "(rows)"
# The labels above, which a column's own values may not have as their text.
RESERVED_LABELS = [ALL_SEGMENTS, ALL_ROWS, OTHER, MISSING, ROWS]
# The sentinels the possible sentinel data check looks for when the caller
# names none. Masking a PII column keeps the text ones as they are.
DEFAULT_SENTINELS = [-999, 9999, "", "NA", "null", "none", "?", "unknown"]


def _is_text_sentinel(column: pl.Series, sentinels: list) -> pl.Series:
    """Whether each value of column is one of the text sentinels in sentinels: a True or False per row.

    Only a String, Categorical or Enum column can hold one; any other
    column gives False on every row. Both sides are matched with spaces at
    the ends stripped, and lowercased, so " NA " matches "NA" and a value
    of only spaces matches "". A missing value never matches.
    """
    if column.dtype not in (pl.String, pl.Categorical, pl.Enum):
        return pl.Series([False] * column.len(), dtype=pl.Boolean)
    texts = [value.strip().lower() for value in sentinels if isinstance(value, str)]
    return column.cast(pl.String).str.strip_chars().str.to_lowercase().is_in(texts).fill_null(False)


def _n_missing(column: pl.Series) -> int:
    """Count the missing values in a column: nulls, plus NaNs in float columns."""
    n_missing = column.null_count()
    if column.dtype.is_float():
        n_missing += column.is_nan().sum()
    return n_missing


def _categorical_columns(df: pl.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    Polars' category dtypes are Categorical and Enum. An all-missing column
    of no particular type (polars ``Null``) counts as categorical too, as it
    does in pandas.
    """
    kinds = cs.string() | cs.categorical() | cs.enum() | cs.boolean() | cs.by_dtype(pl.Null)
    return df.select(kinds).columns


def _numeric_columns(df: pl.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean or decimal."""
    return [name for name, dtype in df.schema.items() if dtype.is_integer() or dtype.is_float()]


def _sample_rows(df: pl.DataFrame, max_rows: int) -> pl.DataFrame:
    """Return df when it has max_rows rows or fewer, else a random sample of max_rows rows.

    The sample is seeded, so the same df and max_rows give the same sample
    on every run.
    """
    if df.height <= max_rows:
        return df
    return df.sample(n=max_rows, seed=0)


def _sample_and_print_note(df: pl.DataFrame, columns: list[str], max_rows: int) -> pl.DataFrame:
    """Return df's columns, cut to a seeded random sample of max_rows rows when df has more.

    When a sample is taken, prints "(sample of N of M rows)", so the owner
    knows the result is not from all rows.
    """
    sample = _sample_rows(df.select(columns), max_rows)
    if sample.height < df.height:
        print(f"(sample of {sample.height:,} of {df.height:,} rows)")
    return sample


def _with_sample_note(title: str, n_sampled: int, n_rows: int) -> str:
    """Return a figure's title, with a note in brackets at the end when the plot was drawn from a sample.

    For example 'income (sample of 100 of 1,000 rows)'. When all n_rows
    were plotted (n_sampled equals n_rows), the title is returned as it is.
    """
    if n_sampled < n_rows:
        return f"{title} (sample of {n_sampled:,} of {n_rows:,} rows)"
    return title


def _cut_label(label: str) -> str:
    """Cut a plot label longer than 30 characters to its first 29 characters plus '…'."""
    if len(label) > 30:
        return label[:29] + "…"
    return label


def _show_and_close(fig) -> None:
    """Fit a figure's panels to it, show it, then close it, so the next figure starts afresh."""
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def _check_columns_exist(df: pl.DataFrame, columns: list[str]) -> None:
    """Raise a ValueError naming the first of columns that is not in df."""
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")


def _check_columns(df: pl.DataFrame, columns: list[str], allowed: list[str], kind: str) -> None:
    """Raise a ValueError naming the first of columns that is not in df or not in allowed.

    ``allowed`` lists the columns of the right kind for the caller, and
    ``kind`` names that kind in the message (e.g. "numeric").
    """
    for name in columns:
        _check_columns_exist(df, [name])
        if name not in allowed:
            raise ValueError(f"Column {name!r} is not a {kind} column.")


def _check_no_reserved_labels(column: pl.Series) -> None:
    """Raise a ValueError when a value of column, written as text, is one of RESERVED_LABELS.

    Such a value would merge with the level of the same name that the code
    makes, so the error names the column and the value (the first one, in
    the order of RESERVED_LABELS), as in the pandas module.
    """
    held = _reserved_label_rows(column)
    if held:
        label = next(iter(held))
        raise ValueError(
            f"Column {column.name!r} holds the value {label!r}, which the toolkit keeps for labels of its own "
            f"({', '.join(RESERVED_LABELS)}). Rename the value first."
        )


def _reserved_label_rows(column: pl.Series) -> dict[str, int]:
    """Count the rows of column whose value, written as text, is each of RESERVED_LABELS.

    Returns {label: rows} for the labels the column holds, in the order of
    RESERVED_LABELS, or {} when it holds none. Only String, Categorical and
    Enum columns are looked at: the text of a number, boolean or datetime
    is never a reserved label.
    """
    if not isinstance(column.dtype, (pl.String, pl.Categorical, pl.Enum)):
        return {}
    as_text = column.cast(pl.String)
    rows = {label: int((as_text == label).sum()) for label in RESERVED_LABELS}
    return {label: n for label, n in rows.items() if n > 0}


def _top_counts(column: pl.Series, top_n: int) -> pl.DataFrame:
    """Count the top_n most frequent non-missing values of a column.

    Returns a polars DataFrame with the column's values (``value``) and
    their ``count``, most frequent first. Equal counts go to the value whose
    text sorts first, whatever the declared order of an Enum column's
    categories (as in the pandas module).
    """
    counts = column.drop_nulls().rename("value").value_counts()
    # Sort by count, most first; among equal counts, by the value written as text.
    counts = counts.sort([pl.col("count"), pl.col("value").cast(pl.String)], descending=[True, False])
    return counts.head(top_n)


def _similar_levels_of_column(column: pl.Series) -> list[dict]:
    """One column's rows of the similar_levels table, in order, each keyed by column, shared_form, level and n.

    The rows are named by column.name. See similar_levels for the shared
    form, which levels are kept and their order.
    """
    counts = column.drop_nulls().rename("value").value_counts()
    levels = pl.DataFrame(
        {
            # Python's str writes each value as pandas does (True, not polars' "true").
            "level": [str(value) for value in counts["value"].to_list()],
            "n": counts["count"].to_list(),
        },
        schema={"level": pl.String, "n": pl.Int64},
    )
    # Lowercase, make each run of non-letters and non-digits ([\W_]) one space, strip the ends.
    shared_form = pl.col("level").str.to_lowercase().str.replace_all(r"[\W_]+", " ").str.strip_chars(" ")
    levels = (
        levels.with_columns(shared_form=shared_form)
        .with_columns(
            n_levels=pl.len().over("shared_form"),
            group_n=pl.col("n").sum().over("shared_form"),
        )
        .filter(pl.col("n_levels") > 1)
        .sort(["group_n", "shared_form", "n", "level"], descending=[True, False, True, False])
    )
    return [
        {"column": column.name, "shared_form": form, "level": level, "n": n}
        for form, level, n in levels.select("shared_form", "level", "n").iter_rows()
    ]


def _missing_pairs(df: pl.DataFrame) -> pd.DataFrame:
    """The correlation of the missing rows of each pair of columns, in dataset order.

    One row per pair (``column_a`` before ``column_b`` in ``df``):
    ``correlation``, the Pearson correlation of the two columns'
    missing-or-not values over all rows, and ``n_both_missing``. Missing
    means null or NaN (both are counted, as in pandas). Columns with no
    missing values, or with every value missing, are left out. Returned as
    a pandas DataFrame.
    """
    n_rows = df.height
    is_missing = {name: _is_missing(df[name]) for name in df.columns}
    n_missing = {name: int(is_missing[name].sum()) for name in df.columns}
    names = [name for name in df.columns if 0 < n_missing[name] < n_rows]
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            n_both = int((is_missing[column_a] & is_missing[column_b]).sum())
            correlation = _missing_correlation(n_rows, n_missing[column_a], n_missing[column_b], n_both)
            rows.append((column_a, column_b, correlation, n_both))
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation", "n_both_missing"])
    return pairs.astype({"correlation": "float64", "n_both_missing": "int64"})


def _is_missing(column: pl.Series) -> pl.Series:
    """True where a value is missing: null, or NaN in a float column (as in pandas)."""
    if column.dtype.is_float():
        return column.is_null() | column.is_nan()
    return column.is_null()


def _missing_correlation(n_rows: int, n_a: int, n_b: int, n_both: int) -> float:
    """The Pearson correlation of two missing-or-not columns, from their counts.

    For two columns of 0s and 1s, Pearson's formula comes down to
    (n_rows * n_both - n_a * n_b) / sqrt(n_a * (n_rows - n_a) * n_b * (n_rows - n_b)),
    where n_a and n_b count each column's missing values and n_both the
    rows where both are missing. Working from whole-number counts gives the
    same value in both packages, so pairs that tie stay tied, and two
    columns missing in exactly the same rows give exactly 1.
    """
    spread = math.sqrt(n_a * (n_rows - n_a) * n_b * (n_rows - n_b))
    return (n_rows * n_both - n_a * n_b) / spread


def _column_levels(df: pl.DataFrame, name: str, top_n: int, n_buckets: int) -> tuple[pl.Series, list[str]]:
    """Each row's level of column name, and the column's levels in the order to show them.

    These are the level rules that every table of levels follows (such as
    target_rate_table). A numeric column's levels come from
    _numeric_levels, with at most n_buckets buckets; any other column's from
    _categorical_levels, with its top_n most frequent values. Every level
    is text. df must have been through _missing_values_as_in_pandas (NaN
    already null, integers with nulls already floats), so the levels match
    pandas. Returns a String Series with one level per row of df, and the
    list of levels.
    """
    if name in _numeric_columns(df):
        return _numeric_levels(df[name], n_buckets)
    return _categorical_levels(df[name], top_n)


def _categorical_levels(column: pl.Series, top_n: int) -> tuple[pl.Series, list[str]]:
    """Each row's level of a categorical column, and its levels in order.

    The levels are the top_n most frequent values, most frequent first
    (ties go to the value that sorts first as text), then (other) for all
    the other values and (missing), each only if any rows have it. Every
    level is the value written as text. A value whose text is one of
    RESERVED_LABELS raises a ValueError naming the column and the value.
    """
    _check_no_reserved_labels(column)
    top = _top_counts(column, top_n)["value"].to_list()
    labels = [str(value) for value in top]
    row_levels = (
        column.to_frame("value")
        .select(
            pl.when(pl.col("value").is_null())
            .then(pl.lit(MISSING))
            .otherwise(pl.col("value").replace_strict(top, labels, default=OTHER, return_dtype=pl.String))
        )
        .to_series()
    )
    order = labels + [level for level in [OTHER, MISSING] if (row_levels == level).any()]
    return row_levels, order


def _numeric_levels(column: pl.Series, n_buckets: int) -> tuple[pl.Series, list[str]]:
    """Each row's level of a numeric column, and its levels in order.

    With n_buckets or fewer distinct values, each value is a level;
    otherwise the levels are pd.qcut's equal-frequency buckets
    (``duplicates="drop"``), labelled with their interval text, such as
    ``(22.0, 28.0]``. A bucket may hold no rows when many values tie, and
    buckets with the same label (edges near the largest float, whose
    labels overflow to inf) make one level. Both in value order, then
    (missing) if any rows have it. -0.0 is shown as 0.0, so the two zeros
    make one level. NaN must already be null.
    """
    column = _zero_without_sign(column)
    values = column.drop_nulls()
    if values.n_unique() <= n_buckets:
        distinct = values.unique().sort().to_list()
        order = [str(value) for value in distinct]
        row_levels = column.replace_strict(distinct, order, default=None, return_dtype=pl.String)
    else:
        edges = _bucket_edges(values, n_buckets)
        labels = _bucket_labels(edges)
        # As in pd.qcut, a value goes in the first bucket whose upper edge is
        # at or above it; the inner edges are enough, since every value lies
        # between the first edge and the last.
        inner_edges = pl.Series(edges[1:-1], dtype=pl.Float64)
        bucket = inner_edges.search_sorted(column.cast(pl.Float64), side="left")
        row_levels = pl.Series(labels, dtype=pl.String).gather(bucket)
        # As in pd.qcut, buckets whose labels are the same make one level.
        order = list(dict.fromkeys(labels))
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
    return [f"({left}, {right}]" for left, right in itertools.pairwise(rounded)]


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


def _missing_values_as_in_pandas(df: pl.DataFrame) -> pl.DataFrame:
    """Store df's missing values as pandas would, so both packages show the same levels.

    NaN becomes null, so that it counts as missing. An integer column with
    missing values anywhere (for the target module, even only in rows whose
    target is missing) becomes floats, as pandas stores it, so that its
    levels read "1.0" in both packages.
    """
    df = df.with_columns(cs.float().fill_nan(None))
    with_missing = [name for name, dtype in df.schema.items() if dtype.is_integer() and df[name].null_count() > 0]
    return df.with_columns(pl.col(with_missing).cast(pl.Float64))


def _zero_without_sign(column: pl.Series) -> pl.Series:
    """Return column with -0.0 turned into 0.0, so that every zero shows as "0.0".

    -0.0 equals 0.0 but prints as "-0.0", which would split the zeros'
    rows when values are shown as text. Columns that are not floats are
    returned as they are.
    """
    if column.dtype.is_float():
        return column.replace(-0.0, 0.0)
    return column


def _pair_counts(
    row_levels: pl.Series, column_levels: pl.Series, row_order: list[str], column_order: list[str]
) -> pd.DataFrame:
    """Count the rows at each pair of levels: one row per level of row_order, one column per level of column_order.

    row_levels and column_levels hold each row's level of the two columns,
    in the same row order. Counted in polars; returned as a pandas
    DataFrame. A pair of levels with no rows gets 0.
    """
    pairs = pl.DataFrame({"row": row_levels, "column": column_levels})
    counted = pairs.group_by("row", "column").len()
    pair_index = pd.MultiIndex.from_arrays([counted["row"].to_list(), counted["column"].to_list()])
    counts = pd.Series(counted["len"].to_numpy(), index=pair_index).unstack(fill_value=0)
    counts = counts.reindex(index=row_order, columns=column_order, fill_value=0)
    counts.columns.name = None
    return counts.astype("int64")


def _display_form(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a pandas table shaped to display where the index is hidden (as in Snowflake).

    The polars summaries are pandas tables, so this is the pandas module's
    helper, unchanged:

    - Two-level column headers become one, written ``segment | statistic``
      (for example ``female | n``).
    - The index becomes plain columns, first: an unnamed index becomes a
      ``column`` column, a named one keeps its names (such as ``feature`` and
      ``level``). A plain 0..n index is left as it is.
    - Floats are rounded to 3 decimals.

    table itself is not changed.
    """
    shown = table.copy()
    if shown.columns.nlevels == 2:
        shown.columns = [f"{segment} | {statistic}" for segment, statistic in shown.columns]
    if not _is_plain_index(shown.index):
        if shown.index.nlevels == 1 and shown.index.name is None:
            shown = shown.rename_axis("column")
        shown = shown.reset_index()
    return shown.round(3)


def _show_whole(table: pd.DataFrame) -> None:
    """Display a pandas table whole: every row and every column, whatever pandas' display limits.

    The polars summaries are pandas tables, so this is the pandas module's
    helper, unchanged. Every function that displays a table displays it
    through this helper, most often in display form
    (``_show_whole(_display_form(table))``). pandas' limits on rows and
    columns are lifted for this one table only, and are as they were
    afterwards. Returns nothing.
    """
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        display(table)


def _is_plain_index(index: pd.Index) -> bool:
    """True when index is an unnamed range that numbers the rows 0, 1, 2, ... in order.

    An empty index of column names is not plain, so an empty summary still
    displays its ``column`` column.
    """
    return isinstance(index, pd.RangeIndex) and index.name is None and index.equals(pd.RangeIndex(len(index)))


def _cramers_v(counts) -> float:
    """Cramér's V of a table of counts, the levels of one column against the levels of another.

    counts holds the rows at each pair of levels: one row per level of the
    first column, one column per level of the second (a pandas DataFrame or
    a 2-D numpy array, as in the pandas module). Levels with no rows are
    left out first. Chi-square is the sum of (observed - expected)^2 /
    expected, where expected is the row's total times the column's total
    over all rows. V = sqrt(chi-square / (rows * (k - 1))), where k is the
    smaller of the numbers of levels on the two sides, with no bias
    correction. Returns a float from 0 to 1; fewer than two levels left on
    either side scores 0.
    """
    observed = np.asarray(counts)
    observed = observed[observed.sum(axis=1) > 0][:, observed.sum(axis=0) > 0]
    if min(observed.shape) < 2:
        return 0.0
    row_totals = observed.sum(axis=1)
    column_totals = observed.sum(axis=0)
    n_rows = observed.sum()
    expected = np.outer(row_totals, column_totals) / n_rows
    chi_square = ((observed - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi_square / (n_rows * (min(observed.shape) - 1))))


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

    These are the categorical and numeric columns; date columns are left out.
    """
    usable = _categorical_columns(df) + _numeric_columns(df)
    return [name for name in df.columns if name in usable]


def _target_features(df: pl.DataFrame, target: str, columns: list[str] | None) -> list[str]:
    """Name the features to show against target.

    By default, every categorical and numeric column other than target, in
    column order; date columns are never features. With ``columns``,
    those features, after checking each is one of them.
    """
    features = [name for name in _categorical_and_numeric_columns(df) if name != target]
    if columns is None:
        return features
    _check_columns(df, columns, features, "categorical or numeric feature")
    return list(columns)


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


def _score_feature(known: pl.DataFrame, target: str, name: str, top_n: int, n_buckets: int):
    """Score one feature against the target, as rank_features does; return (counts, cramers_v, auc).

    known holds the rows with a known target, as 0/1 integers. The feature
    is turned into levels as _column_levels does, with top_n and n_buckets.
    counts is _level_counts' table of n and n_positive at each level;
    cramers_v is the Cramér's V of the levels against the two classes; auc
    is _auc of the feature's values, or missing for a feature that is not
    numeric.
    """
    row_levels, order = _column_levels(known, name, top_n, n_buckets)
    counts = _level_counts(known[target], row_levels, order)
    # The levels against the two classes: positive rows, then other-class rows.
    by_class = np.column_stack([counts["n_positive"], counts["n"] - counts["n_positive"]])
    auc = _auc(known[target], known[name]) if name in _numeric_columns(known) else float("nan")
    return counts, _cramers_v(by_class), auc


def _correlation_pairs(df: pl.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """The correlation of each pair of numeric columns, in dataset order.

    ``method`` is "pearson" or "spearman"; any other raises a ValueError.
    Computed in polars on all rows. One row per pair (``column_a`` before
    ``column_b`` in ``df``), from the rows where both values are present:
    ``pl.corr`` skips rows with a null, so NaN is turned into null first.
    For Spearman, the pair's rows with a null are dropped and each column is
    ranked within the rest, ties sharing their average rank, as pandas does.
    Pairs whose correlation is undefined (NaN, or None when no rows
    overlap), including every pair with a constant column, are left out.
    Returned as a pandas DataFrame.
    """
    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', not {method!r}.")
    names = _numeric_columns(df)
    # Turn NaN into missing (null) so polars matches pandas.
    numeric = df.select(names).with_columns(cs.float().fill_nan(None))
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            pair = numeric.select(column_a, column_b)
            if method == "spearman":
                pair = pair.drop_nulls().with_columns(pl.all().rank("average"))
            correlation = pair.select(pl.corr(column_a, column_b)).item()
            if not pd.isna(correlation):
                rows.append((column_a, column_b, correlation))
    table = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    return table.astype({"correlation": "float64"})
