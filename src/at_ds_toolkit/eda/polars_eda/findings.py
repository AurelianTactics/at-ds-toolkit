"""Findings of a polars DataFrame: what deserves attention first."""

from datetime import datetime, time

import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
from IPython.display import display

from ._helpers import (
    _categorical_columns,
    _check_target,
    _column_levels,
    _correlation_pairs,
    _level_counts,
    _missing_pairs,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _reserved_label_rows,
    _rows_with_known_target,
    _score_feature,
    _similar_levels_of_column,
    _target_features,
    _top_counts,
)

# The sentinels looked for when the caller names none.
DEFAULT_SENTINELS = [-999, 9999, "", "NA", "null", "none", "?", "unknown"]


def findings(
    df: pl.DataFrame,
    target: str | None = None,
    leakage_auc: float = 0.95,
    leakage_cramers_v: float = 0.9,
    min_level_rows: int = 100,
    level_ratio: float = 2,
    top_n: int = 10,
    n_buckets: int = 10,
    near_constant_pct: float = 99,
    mostly_missing_pct: float = 50,
    sentinels: list | None = None,
    max_distinct: int = 10,
    min_correlation: float = 0.9,
    min_missing_together: float = 0.9,
) -> pd.DataFrame:
    """Display and return the findings of a dataset: one row per finding, for the owner to look at first.

    Each data check is a fixed rule. Its rows come in the order of the data
    checks below, then in column order:

    - ``possible leakage`` (with a target only): a feature's ``auc`` is
      ``leakage_auc`` or more, or 1 - ``leakage_auc`` or less, or its
      ``cramers_v`` is ``leakage_cramers_v`` or more, each as rank_features
      computes it. The detail gives each score that set it off.
    - ``level far from baseline`` (with a target only): a feature has a
      level of target_rate_table, formed with ``top_n`` and ``n_buckets``
      (``(other)`` and ``(missing)`` included), of ``min_level_rows`` rows
      or more whose target rate is ``level_ratio`` times the baseline or
      more, or the baseline divided by ``level_ratio`` or less. One finding
      per feature: the detail names the level farthest from the baseline,
      with its target rate, the baseline and its rows, and says how many
      more levels qualify.
    - ``reserved label``: the column holds a value whose text is one of the
      toolkit's own labels, ``(all)``, ``(all rows)``, ``(other)``,
      ``(missing)`` or ``(rows)``, one finding per label held, in that
      order. Every function that forms levels of the column raises a
      ValueError, so with a target the column is left out of the two data
      checks on the target.
    - ``constant``: the column has a single distinct non-missing value.
    - ``near constant``: the column's most frequent value fills
      ``near_constant_pct`` percent of all rows or more. A constant column is
      not reported here as well.
    - ``mostly missing``: ``mostly_missing_pct`` percent of the column's
      rows or more are missing (null or NaN, as in pandas).
    - ``possible sentinel``: the column holds a value from ``sentinels``
      (None for the default: -999, 9999, "", "NA", "null", "none", "?" and
      "unknown"), one finding per value as written. A number sentinel
      counts only in a numeric column, and only when it is the column's
      smallest or largest value. A text sentinel counts in a string or
      category column, compared with spaces at the ends removed and in
      lower case.
    - ``few distinct values``: a numeric column has 3 to ``max_distinct``
      distinct values. The detail gives the polars line that would treat it
      as a categorical column, the one part of the table written
      differently from the pandas module's.
    - ``similar levels``: a categorical column has at least one group of
      similar levels, as ``similar_levels`` finds them. The detail gives the
      number of groups.
    - ``duplicate column``: the column holds the same values, and is
      missing in the same rows, as an earlier column of the same kind
      (numeric, categorical or date). The detail names the first such
      earlier column. A column with every value missing is left out.
    - ``strong correlation``: a pair of numeric columns has a Pearson
      correlation of ``min_correlation`` or more, either sign, as
      ``top_correlations`` computes it. The row names the first column of
      the pair; the detail names the second and gives the correlation.
    - ``missing together``: a pair of columns whose missing rows have a
      correlation of ``min_missing_together`` or more (positive only), as
      ``top_missing_together`` computes it. The row names the first column
      of the pair; the detail names the second and gives the correlation
      and the rows where both are missing.

    The table is long, with a plain 0..n index: ``column``, ``check`` (the
    data check that found it) and ``detail``, the numbers behind the finding
    (the value, its rows, its percent of all rows), with numbers rounded to
    3 decimals and percents to 1. An integer column with missing values is
    read as floats, as pandas stores it, so that the text is the same as
    the pandas module's.

    ``target`` follows the rules of target_rate_table: a binary 0/1 or
    True/False column (anything else raises its ValueError), rows with a
    missing target left out of the two data checks on the target, and the
    target never reported as a feature. With no target, those two data
    checks are skipped and one printed line says so.

    Displays the table whole, every detail uncut, or prints ``No findings.``
    when it is empty; returns it either way, as a pandas DataFrame. df
    itself is not changed.
    """
    if sentinels is None:
        sentinels = DEFAULT_SENTINELS
    df = _missing_values_as_in_pandas(df)
    rows = []
    if target is None:
        print("No target given, so the possible leakage and level far from baseline data checks were skipped.")
    else:
        _check_target(df, target)
        known = _rows_with_known_target(df, target)
        # A feature holding a reserved label cannot be formed into levels: it is a reserved label finding instead.
        features = [name for name in _target_features(df, target, None) if not _reserved_label_rows(df[name])]
        rows += _possible_leakage(known, target, features, leakage_auc, leakage_cramers_v, top_n, n_buckets)
        rows += _levels_far_from_baseline(known, target, features, min_level_rows, level_ratio, top_n, n_buckets)
    rows += _reserved_labels(df)
    rows += _constant(df)
    rows += _near_constant(df, near_constant_pct)
    rows += _mostly_missing(df, mostly_missing_pct)
    rows += _possible_sentinels(df, sentinels)
    rows += _few_distinct_values(df, max_distinct)
    rows += _similar_levels(df)
    rows += _duplicate_columns(df)
    rows += _strong_correlations(df, min_correlation)
    rows += _missing_together(df, min_missing_together)
    table = pd.DataFrame(rows, columns=["column", "check", "detail"], dtype="object")
    if table.empty:
        print("No findings.")
    else:
        # Show each detail whole: pandas would cut text longer than 50 characters.
        with pd.option_context("display.max_colwidth", None):
            display(table)
    return table


def _possible_leakage(
    known: pl.DataFrame,
    target: str,
    features: list[str],
    leakage_auc: float,
    leakage_cramers_v: float,
    top_n: int,
    n_buckets: int,
) -> list[tuple]:
    """The possible leakage findings: features whose rank_features scores are too good, in column order.

    known holds the rows with a known target, as 0/1 integers, with NaN
    already null. A feature is found when its auc is leakage_auc or more, or
    1 - leakage_auc or less, or its cramers_v is leakage_cramers_v or more,
    each score computed as rank_features computes it, on the levels formed
    with top_n and n_buckets. The detail gives each score that set it off
    and its threshold.
    """
    rows = []
    for name in features:
        _, cramers_v, auc = _score_feature(known, target, name, top_n, n_buckets)
        scores = []
        if auc >= leakage_auc:
            scores.append(f"auc {_value_text(auc)} ({_value_text(leakage_auc)} or more)")
        if auc <= 1 - leakage_auc:
            scores.append(f"auc {_value_text(auc)} ({_value_text(1 - leakage_auc)} or less)")
        if cramers_v >= leakage_cramers_v:
            scores.append(f"cramers_v {_value_text(cramers_v)} ({_value_text(leakage_cramers_v)} or more)")
        if scores:
            rows.append((name, "possible leakage", "; ".join(scores)))
    return rows


def _levels_far_from_baseline(
    known: pl.DataFrame,
    target: str,
    features: list[str],
    min_level_rows: int,
    level_ratio: float,
    top_n: int,
    n_buckets: int,
) -> list[tuple]:
    """The level far from baseline findings: one per feature with a far level, in column order.

    known holds the rows with a known target, as 0/1 integers, with NaN
    already null. A level of target_rate_table (formed with top_n and
    n_buckets, (other) and (missing) included) is far when it has
    min_level_rows rows or more and its target rate is level_ratio times
    the baseline or more, or the baseline divided by level_ratio or less.
    The detail names the far level farthest from the baseline, as a ratio
    in the same terms as the data check (its rate over the baseline, or
    the baseline over its rate, whichever is larger, so a rate of 0 is the
    farthest of all; the first in level order on a tie), and says how many
    more levels are far. A target with a single class, or no rows, has no
    far level: every rate is the baseline.
    """
    n_positive = int(known[target].sum())
    if n_positive == 0 or n_positive == known.height:
        return []
    baseline = n_positive / known.height
    rows = []
    for name in features:
        row_levels, order = _column_levels(known, name, top_n, n_buckets)
        # A pandas table of n and n_positive at each level, in level order.
        counts = _level_counts(known[target], row_levels, order)
        rates = counts["n_positive"] / counts["n"]
        is_far = (counts["n"] >= min_level_rows) & (
            (rates >= level_ratio * baseline) | (rates <= baseline / level_ratio)
        )
        if not is_far.any():
            continue
        # A rate of 0 makes baseline / rate infinite: the farthest a level can be.
        how_far = np.maximum(rates[is_far] / baseline, baseline / rates[is_far])
        level = how_far.idxmax()
        detail = (
            f"level {_value_text(level)} has a target rate of {_value_text(rates[level])} "
            f"against a baseline of {_value_text(baseline)}, {_rows_text(counts.loc[level, 'n'], known.height)}; "
            f"{_more_levels_text(int(is_far.sum()) - 1)}"
        )
        rows.append((name, "level far from baseline", detail))
    return rows


def _more_levels_text(n_more: int) -> str:
    """Say how many more levels are far, such as '1 more level qualifies'."""
    if n_more == 0:
        return "no other level qualifies"
    if n_more == 1:
        return "1 more level qualifies"
    return f"{n_more} more levels qualify"


def _reserved_labels(df: pl.DataFrame) -> list[tuple]:
    """The reserved label findings: one per value of a column that is one of the toolkit's own labels.

    A value whose text is one of RESERVED_LABELS, such as (other) or
    (missing), would merge with the level the toolkit makes of that name,
    so every function that forms levels of the column raises a ValueError.
    Each label held comes in the order of RESERVED_LABELS, in column order.
    """
    rows = []
    for name in df.columns:
        for label, n in _reserved_label_rows(df[name]).items():
            detail = (
                f"value {_value_text(label)} {_rows_text(n, df.height)} is one of the toolkit's own labels: "
                "rename it, or every function that forms levels of this column raises a ValueError"
            )
            rows.append((name, "reserved label", detail))
    return rows


def _constant(df: pl.DataFrame) -> list[tuple]:
    """The constant findings: columns with a single distinct non-missing value, in column order."""
    rows = []
    for name in df.columns:
        values = df[name].drop_nulls()
        if values.n_unique() == 1:
            detail = f"only value {_value_text(values[0])}, {_rows_text(len(values), df.height)}"
            rows.append((name, "constant", detail))
    return rows


def _near_constant(df: pl.DataFrame, near_constant_pct: float) -> list[tuple]:
    """The near constant findings, in column order.

    A column is near constant when its most frequent value fills
    near_constant_pct percent of all rows or more. A constant column is left
    out: it is a constant finding. On a tie, the most frequent value is the
    one that sorts first as text.
    """
    rows = []
    for name in df.columns:
        top = _top_counts(df[name], 1)
        if df[name].drop_nulls().n_unique() < 2 or 100 * top["count"][0] / df.height < near_constant_pct:
            continue
        detail = f"most frequent value {_value_text(top['value'][0])}, {_rows_text(top['count'][0], df.height)}"
        rows.append((name, "near constant", detail))
    return rows


def _mostly_missing(df: pl.DataFrame, mostly_missing_pct: float) -> list[tuple]:
    """The mostly missing findings: columns missing in mostly_missing_pct percent of rows or more.

    df's NaNs must already be null.
    """
    rows = []
    for name in df.columns:
        n_missing = df[name].null_count()
        if df.height > 0 and 100 * n_missing / df.height >= mostly_missing_pct:
            rows.append((name, "mostly missing", f"missing {_rows_text(n_missing, df.height)}"))
    return rows


def _possible_sentinels(df: pl.DataFrame, sentinels: list) -> list[tuple]:
    """The possible sentinel findings: one per value of a column that matches a sentinel.

    A number sentinel is looked for in numeric columns, and counts only when
    it is the column's smallest or largest value. A text sentinel is looked
    for in string and category columns, with both sides stripped of spaces
    at the ends and lowercased. Each matching value is shown as written,
    most rows first (ties go to the value that sorts first as text), in
    column order. df's NaNs must already be null.
    """
    numbers = [value for value in sentinels if isinstance(value, (int, float)) and not isinstance(value, bool)]
    texts = [value.strip().lower() for value in sentinels if isinstance(value, str)]
    rows = []
    for name, dtype in df.schema.items():
        values = df[name].drop_nulls()
        if dtype.is_integer() or dtype.is_float():
            ends = [end for end in [values.min(), values.max()] if end is not None and end in numbers]
            found = values.filter(values.is_in(ends))
        elif dtype == pl.String or dtype == pl.Categorical or dtype == pl.Enum:
            found = values.filter(values.cast(pl.String).str.strip_chars().str.to_lowercase().is_in(texts))
        else:
            continue
        for value, n in _top_counts(found, found.len()).iter_rows():
            rows.append((name, "possible sentinel", f"value {_value_text(value)} {_rows_text(n, df.height)}"))
    return rows


def _few_distinct_values(df: pl.DataFrame, max_distinct: int) -> list[tuple]:
    """The few distinct values findings: numeric columns with 3 to max_distinct distinct values.

    The detail gives the polars line that would make the column a string
    column, which every other function treats as categorical. df's NaNs
    must already be null.
    """
    rows = []
    for name in _numeric_columns(df):
        n_distinct = df[name].drop_nulls().n_unique()
        if 3 <= n_distinct <= max_distinct:
            line = f'df = df.with_columns(pl.col("{name}").cast(pl.String))'
            detail = f"{n_distinct} distinct values; to treat it as a categorical column: {line}"
            rows.append((name, "few distinct values", detail))
    return rows


def _similar_levels(df: pl.DataFrame) -> list[tuple]:
    """The similar levels findings: categorical columns with a group of similar levels, in column order.

    The groups are those of similar_levels: levels that share a form once
    lowercased and with their runs of other characters made one space.
    """
    rows = []
    for name in _categorical_columns(df):
        n_groups = len({form for _, form, _, _ in _similar_levels_of_column(df[name])})
        if n_groups > 0:
            groups = "group" if n_groups == 1 else "groups"
            rows.append((name, "similar levels", f"{n_groups} {groups} of similar levels; see similar_levels"))
    return rows


def _duplicate_columns(df: pl.DataFrame) -> list[tuple]:
    """The duplicate column findings, in column order.

    A column is a duplicate when an earlier column of the same kind
    (numeric, categorical or date) is missing in the same rows and holds
    the same values in the others; the first such column is named. Values
    are compared as Python compares them, so an integer 1 matches a float
    1.0. A Date column is compared as a Datetime at midnight, as pandas
    stores it, so it matches a column of dtype ``pl.Datetime`` of the same days. A column
    with every value missing is left out. df's NaNs must already be null.
    """
    kinds = {name: "numeric" for name in _numeric_columns(df)}
    kinds |= {name: "categorical" for name in _categorical_columns(df)}
    kinds |= {name: "date" for name, dtype in df.schema.items() if dtype == pl.Date or dtype == pl.Datetime}
    # Python takes date(2024, 1, 1) and datetime(2024, 1, 1) as unequal; pandas has both as datetimes.
    df = df.with_columns(cs.date().cast(pl.Datetime))
    rows = []
    for i, name in enumerate(df.columns):
        if name not in kinds or df[name].null_count() == df.height:
            continue
        for earlier in df.columns[:i]:
            # Missing values are None in both lists, so the lists match only when they are missing in the same rows.
            if kinds.get(earlier) == kinds[name] and df[earlier].to_list() == df[name].to_list():
                rows.append((name, "duplicate column", f"same values and missing rows as {earlier!r}"))
                break
    return rows


def _strong_correlations(df: pl.DataFrame, min_correlation: float) -> list[tuple]:
    """The strong correlation findings: pairs of numeric columns correlated at min_correlation or more, either sign.

    Pearson, from the rows where both values are present, as
    top_correlations computes it. Pairs come in dataset order, by their
    first column, then their second.
    """
    rows = []
    for column_a, column_b, correlation in _correlation_pairs(df).itertuples(index=False):
        if abs(correlation) >= min_correlation:
            detail = f"correlation {_value_text(correlation)} with {column_b!r}"
            rows.append((column_a, "strong correlation", detail))
    return rows


def _missing_together(df: pl.DataFrame, min_missing_together: float) -> list[tuple]:
    """The missing together findings: pairs of columns whose missing rows correlate at min_missing_together or more.

    Positive only: a pair where one column is filled when the other is not
    is left out. The correlation is that of top_missing_together, over all
    rows. Pairs come in dataset order, by their first column, then their
    second.
    """
    rows = []
    for column_a, column_b, correlation, n_both in _missing_pairs(df).itertuples(index=False):
        if correlation >= min_missing_together:
            detail = (
                f"correlation {_value_text(correlation)} with {column_b!r}, both missing {_rows_text(n_both, len(df))}"
            )
            rows.append((column_a, "missing together", detail))
    return rows


def _value_text(value) -> str:
    """Write a value for a detail: text in quotes, a float rounded to 3 decimals, anything else as str.

    The quotes show a sentinel such as "" or " none". A date at midnight is
    written as its day, such as 2024-01-01, since pandas holds a date as a
    datetime at midnight and polars as a date. The text is the same in both
    packages.
    """
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, float):
        return str(round(float(value), 3))
    if isinstance(value, datetime) and value.time() == time(0):
        return str(value.date())
    return str(value)


def _rows_text(n: int, n_rows: int) -> str:
    """Write n rows out of n_rows for a detail, such as 'in 8 of 10 rows (80.0%)'."""
    return f"in {n:,} of {n_rows:,} rows ({100 * n / n_rows:.1f}%)"
