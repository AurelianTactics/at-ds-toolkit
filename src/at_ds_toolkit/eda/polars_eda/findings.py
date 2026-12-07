"""Findings of a polars DataFrame: what deserves attention first."""

import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display

from ._helpers import (
    _auc,
    _check_target,
    _column_levels,
    _cramers_v,
    _level_counts,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _rows_with_known_target,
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
) -> pd.DataFrame:
    """Display and return the findings of a dataset: one row per finding, for the owner to look at first.

    Each check is a fixed rule. Its rows come in the order of the checks
    below, then in column order:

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

    The table is long, with a plain 0..n index: ``column``, ``check`` and
    ``detail``, the numbers behind the finding (the value, its rows, its
    percent of all rows), with numbers rounded to 3 decimals and percents to
    1. An integer column with missing values is read as floats, as pandas
    stores it, so that the text is the same as the pandas module's.

    ``target`` follows the rules of target_rate_table: a binary 0/1 or
    True/False column (anything else raises its ValueError), rows with a
    missing target left out of the target checks, and the target never
    reported as a feature. With no target, the two target checks are
    skipped and one printed line says so.

    Displays the table whole, every detail uncut, or prints ``No findings.``
    when it is empty; returns it either way, as a pandas DataFrame. df
    itself is not changed.
    """
    if sentinels is None:
        sentinels = DEFAULT_SENTINELS
    df = _missing_values_as_in_pandas(df)
    rows = []
    if target is None:
        print("No target given, so the possible leakage and level far from baseline checks were skipped.")
    else:
        _check_target(df, target)
        known = _rows_with_known_target(df, target)
        features = _target_features(df, target, None)
        rows += _possible_leakage(known, target, features, leakage_auc, leakage_cramers_v, top_n, n_buckets)
        rows += _levels_far_from_baseline(known, target, features, min_level_rows, level_ratio, top_n, n_buckets)
    rows += _constant(df)
    rows += _near_constant(df, near_constant_pct)
    rows += _mostly_missing(df, mostly_missing_pct)
    rows += _possible_sentinels(df, sentinels)
    rows += _few_distinct_values(df, max_distinct)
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
    numeric = _numeric_columns(known)
    rows = []
    for name in features:
        row_levels, order = _column_levels(known, name, top_n, n_buckets)
        counts = _level_counts(known[target], row_levels, order)
        # The levels against the two classes: positive rows, then other-class rows.
        by_class = np.column_stack([counts["n_positive"], counts["n"] - counts["n_positive"]])
        cramers_v = _cramers_v(by_class)
        auc = _auc(known[target], known[name]) if name in numeric else float("nan")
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
    in the same terms as the rule (its rate over the baseline, or the
    baseline over its rate, whichever is larger, so a rate of 0 is the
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


def _value_text(value) -> str:
    """Write a value for a detail: text in quotes, a float rounded to 3 decimals, anything else as str.

    The quotes show a sentinel such as "" or " none". The text is the same
    in both packages.
    """
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, float):
        return str(round(float(value), 3))
    return str(value)


def _rows_text(n: int, n_rows: int) -> str:
    """Write n rows out of n_rows for a detail, such as 'in 8 of 10 rows (80.0%)'."""
    return f"in {n:,} of {n_rows:,} rows ({100 * n / n_rows:.1f}%)"
