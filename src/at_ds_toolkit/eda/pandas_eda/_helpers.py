"""Helpers shared by several pandas_eda topic modules."""

import math
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def _is_text_sentinel(column: pd.Series, sentinels: list) -> pd.Series:
    """Whether each value of column is one of the text sentinels in sentinels: a True or False per row.

    Both sides are matched as text with spaces at the ends stripped, and
    lowercased, so " NA " matches "NA" and a value of only spaces matches
    "". A missing value never matches.
    """
    texts = [value.strip().lower() for value in sentinels if isinstance(value, str)]
    return column.notna() & column.astype(str).str.strip().str.lower().isin(texts)


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    An all-missing column of no particular type (pandas ``object``) counts
    as categorical too.
    """
    kinds = ["object", "string", "category", "bool", "boolean"]
    return list(df.select_dtypes(include=kinds).columns)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean."""
    return [
        name for name in df.columns if pd.api.types.is_integer_dtype(df[name]) or pd.api.types.is_float_dtype(df[name])
    ]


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


def _check_columns_exist(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise a ValueError naming the first of columns that is not in df."""
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")


def _check_columns(df: pd.DataFrame, columns: list[str], allowed: list[str], kind: str) -> None:
    """Raise a ValueError naming the first of columns that is not in df or not in allowed.

    ``allowed`` lists the columns of the right kind for the caller, and
    ``kind`` names that kind in the message (e.g. "numeric").
    """
    for name in columns:
        _check_columns_exist(df, [name])
        if name not in allowed:
            raise ValueError(f"Column {name!r} is not a {kind} column.")


def _check_no_reserved_labels(column: pd.Series) -> None:
    """Raise a ValueError when a value of column, written as text, is one of RESERVED_LABELS.

    Such a value would merge with the level of the same name that the code
    makes, so the error names the column and the value (the first one, in
    the order of RESERVED_LABELS), in the same words as the polars module.
    """
    held = _reserved_label_rows(column)
    if held:
        label = next(iter(held))
        raise ValueError(
            f"Column {column.name!r} holds the value {label!r}, which the toolkit keeps for labels of its own "
            f"({', '.join(RESERVED_LABELS)}). Rename the value first."
        )


def _reserved_label_rows(column: pd.Series) -> dict[str, int]:
    """Count the rows of column whose value, written as text, is each of RESERVED_LABELS.

    Returns {label: rows} for the labels the column holds, in the order of
    RESERVED_LABELS, or {} when it holds none. Only string, object and
    category columns are looked at: the text of a number, boolean or
    datetime is never a reserved label.
    """
    is_text = pd.api.types.is_object_dtype(column) or pd.api.types.is_string_dtype(column)
    if not (is_text or isinstance(column.dtype, pd.CategoricalDtype)):
        return {}
    as_text = column.dropna().astype(object).map(str)
    rows = {label: int((as_text == label).sum()) for label in RESERVED_LABELS}
    return {label: n for label, n in rows.items() if n > 0}


def _top_counts(column: pd.Series, top_n: int) -> pd.Series:
    """Count the top_n most frequent non-missing values of a column.

    Returns the counts indexed by the values, most frequent first. Equal
    counts go to the value whose text sorts first, whatever the declared
    order of a category column's categories. Categories that never occur
    are left out. In an object column, a value of one type is counted apart
    from an equal value of another, so 1, True and 1.0 are three values.
    """
    values = column.dropna()
    if values.dtype == object:
        # Python takes 1, True and 1.0 as equal, so value_counts would count
        # them as one value: count each value together with its type instead.
        typed = Counter((type(value), value) for value in values)
        index = pd.Index([value for _, value in typed], dtype=object)
        counts = pd.Series(list(typed.values()), index=index, dtype="int64")
    else:
        counts = values.value_counts()
    counts = counts[counts > 0]
    # Sort by the values written as text, then (stable) by count, most first.
    counts = counts.sort_index(key=lambda values: values.astype(str))
    counts = counts.sort_values(ascending=False, kind="stable")
    return counts.head(top_n)


def _similar_levels_of_column(column: pd.Series) -> list[dict]:
    """One column's rows of the similar_levels table, in order, each keyed by column, shared_form, level and n.

    The rows are named by column.name. See similar_levels for the shared
    form, which levels are kept and their order.
    """
    counts = column.dropna().astype(object).map(str).value_counts()
    levels = pd.DataFrame({"level": counts.index, "n": counts.to_numpy()})
    # Lowercase, make each run of non-letters and non-digits ([\W_]) one space, strip the ends.
    levels["shared_form"] = levels["level"].str.lower().str.replace(r"[\W_]+", " ", regex=True).str.strip(" ")
    by_form = levels.groupby("shared_form")
    levels["n_levels"] = by_form["level"].transform("size")
    levels["group_n"] = by_form["n"].transform("sum")
    levels = levels[levels["n_levels"] > 1].sort_values(
        ["group_n", "shared_form", "n", "level"], ascending=[False, True, False, True]
    )
    return [
        {"column": column.name, "shared_form": form, "level": level, "n": n}
        for form, level, n in zip(levels["shared_form"], levels["level"], levels["n"])
    ]


def _missing_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """The correlation of the missing rows of each pair of columns, in dataset order.

    One row per pair (``column_a`` before ``column_b`` in ``df``):
    ``correlation``, the Pearson correlation of the two columns'
    missing-or-not values over all rows, and ``n_both_missing``. Missing
    means null, NaN or NaT. Columns with no missing values, or with every
    value missing, are left out.
    """
    is_missing = df.isna()
    n_rows = len(df)
    n_missing = is_missing.sum()
    names = [name for name in df.columns if 0 < n_missing[name] < n_rows]
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            n_both = int((is_missing[column_a] & is_missing[column_b]).sum())
            correlation = _missing_correlation(n_rows, int(n_missing[column_a]), int(n_missing[column_b]), n_both)
            rows.append((column_a, column_b, correlation, n_both))
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation", "n_both_missing"])
    return pairs.astype({"correlation": "float64", "n_both_missing": "int64"})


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


def _column_levels(df: pd.DataFrame, name: str, top_n: int, n_buckets: int) -> tuple[pd.Series, list]:
    """Each row's level of column name, and the column's levels in the order to show them.

    These are the level rules that every table of levels follows (such as
    target_rate_table). A numeric column's levels follow the rules of
    _numeric_levels, with at most n_buckets buckets; any other column's the
    rules of _categorical_levels, with its top_n most frequent values. A
    numeric level is text; a categorical top level is the value itself,
    which the tables write as text. Returns a Series with df's index that
    holds each row's level as its place in the list of levels (0 for the
    first), and the list of levels. Places, not the levels themselves, tell
    the rows apart, since two levels can be equal in Python (1 and True) or
    share their text (1 and "1").

    The levels are learned from df's rows by _learn_levels, and each row is
    given its level by _assign_levels. To learn the levels from some rows
    and give other rows their level, call the two apart.
    """
    return _assign_levels(df[name], _learn_levels(df, name, top_n, n_buckets))


def _categorical_levels(column: pd.Series, top_n: int) -> tuple[pd.Series, list]:
    """Each row's level of a categorical column, as its place in the levels, and its levels in order.

    The levels are the top_n most frequent values, most frequent first
    (ties go to the value that sorts first as text), then (other) for all
    the other values and (missing), each only if any rows have it. A top
    level is the value itself, not its text, so in an object column the
    number 1 and the text "1" are two levels, though both print as 1. A
    row matches a top level of the same type only, so 1, True and 1.0 are
    three levels too, though Python takes them as equal. A value whose text
    is one of RESERVED_LABELS raises a ValueError naming the column and the
    value.
    """
    return _assign_categorical_levels(column, _learn_categorical_levels(column, top_n))


def _learn_levels(df: pd.DataFrame, name: str, top_n: int, n_buckets: int) -> dict:
    """Learn column name's levels from df's rows, by the level rules, and return them as a plain dict.

    The dict is made of plain Python values only, so it can be written as
    JSON, and _assign_levels gives any rows their level from it. A numeric
    column's are its distinct values, when it has n_buckets or fewer, or
    the edges of at most n_buckets buckets, as _learn_numeric_levels learns
    them; any other column's are its top_n most frequent values, as
    _learn_categorical_levels learns them.
    """
    if name in _numeric_columns(df):
        return _learn_numeric_levels(df[name], n_buckets)
    return _learn_categorical_levels(df[name], top_n)


def _assign_levels(column: pd.Series, levels: dict) -> tuple[pd.Series, list]:
    """Each row's level of column, from levels learned by _learn_levels, as its place in the levels, and the levels.

    The rows may be the ones the levels were learned from or any others.
    Returns a Series with column's index that holds each row's level as its
    place in the list of levels (0 for the first), and that list, as
    _column_levels returns them.
    """
    if levels["kind"] == "categorical":
        return _assign_categorical_levels(column, levels)
    return _assign_numeric_levels(column, levels)


def _learn_categorical_levels(column: pd.Series, top_n: int) -> dict:
    """Learn a categorical column's top levels: ``{"kind": "categorical", "top": [...]}``.

    ``top`` lists the top_n most frequent values, most frequent first (ties
    go to the value that sorts first as text), each the value itself, not
    its text. A value whose text is one of RESERVED_LABELS raises a
    ValueError naming the column and the value.
    """
    _check_no_reserved_labels(column)
    return {"kind": "categorical", "top": list(_top_counts(column, top_n).index)}


def _assign_categorical_levels(column: pd.Series, levels: dict) -> tuple[pd.Series, list]:
    """Each row's level of a categorical column, from its learned top levels, as its place, and the levels in order.

    The levels are the learned top levels, then (other) for every other
    value and (missing), each only if any of these rows have it, so a value
    the top levels were not learned from is (other). A row matches a top
    level of the same type only, as _categorical_levels says. A value whose
    text is one of RESERVED_LABELS is not checked here, since no top level
    can be one: it is (other).
    """
    top = levels["top"]
    place_of = {(type(value), value): place for place, value in enumerate(top)}
    # A value that is not a top value gets the place after the top values, (other)'s.
    places = column.astype(object).map(lambda value: place_of.get((type(value), value), len(top)))
    is_present = column.notna()
    order = top + ([OTHER] if (places[is_present] == len(top)).any() else [])
    if not is_present.all():
        places = places.where(is_present, len(order))
        order.append(MISSING)
    return places.astype("int64"), order


def _numeric_levels(column: pd.Series, n_buckets: int) -> tuple[pd.Series, list[str]]:
    """Each row's level of a numeric column, as its place in the levels, and its levels in order.

    With n_buckets or fewer distinct values, each value is a level;
    otherwise the levels are pd.qcut's equal-frequency buckets
    (``duplicates="drop"``), labelled with their interval text, such as
    ``(22.0, 28.0]``. A bucket may hold no rows when many values tie, and
    buckets with the same label (edges near the largest float, whose
    labels overflow to inf) make one level. Both in value order, then
    (missing) if any rows have it. -0.0 is shown as 0.0, so the two zeros
    make one level.
    """
    return _assign_numeric_levels(column, _learn_numeric_levels(column, n_buckets))


def _learn_numeric_levels(column: pd.Series, n_buckets: int) -> dict:
    """Learn a numeric column's levels: its distinct values, or the edges of its buckets.

    With n_buckets or fewer distinct values, returns ``{"kind": "values",
    "values": [...], "labels": [...]}``: the distinct values in value order,
    as plain Python numbers, and each one's text as the column's dtype
    writes it. Otherwise returns ``{"kind": "buckets", "edges": [...]}``:
    the edges of pd.qcut's equal-frequency buckets (``duplicates="drop"``),
    lowest first, as plain Python floats. -0.0 is taken as 0.0.
    """
    values = _zero_without_sign(column).dropna()
    if values.nunique() <= n_buckets:
        # numpy numbers: a float32's text (0.3) differs from its Python float's (0.30000001192092896).
        distinct = sorted(values.unique())
        return {
            "kind": "values",
            "values": [value.item() for value in distinct],
            "labels": [str(value) for value in distinct],
        }
    _, edges = pd.qcut(values, q=n_buckets, duplicates="drop", retbins=True)
    return {"kind": "buckets", "edges": edges.tolist()}


def _assign_numeric_levels(column: pd.Series, levels: dict) -> tuple[pd.Series, list[str]]:
    """Each row's level of a numeric column, from its learned levels, as its place, and the levels in order.

    With learned values, each value is a level, labelled with its learned
    text, then (other) for a value that is not one of them, if any of these
    rows have one. With learned bucket edges, the levels are the buckets
    that pd.cut makes from those edges, as pd.qcut makes them from the rows
    the edges were learned from, labelled with their interval text, such as
    ``(22.0, 28.0]``; a number below the first edge gets the first bucket,
    and one above the last edge the last bucket. Both in value order, then
    (missing) if any of these rows have it.
    """
    column = _zero_without_sign(column)
    if levels["kind"] == "values":
        order = list(levels["labels"])
        places = column.map({value: place for place, value in enumerate(levels["values"])})
        # A value that is not a learned value gets the place after the values, (other)'s.
        is_other = column.notna() & places.isna()
        if is_other.any():
            places = places.where(~is_other, len(order))
            order.append(OTHER)
    else:
        edges = levels["edges"]
        # Taking a number outside the edges as the nearest edge puts it in the end bucket on that side.
        within = column.astype("float64").clip(edges[0], edges[-1])
        buckets = pd.cut(within, bins=edges, include_lowest=True)
        order = [str(bucket) for bucket in buckets.cat.categories]
        places = pd.Series(buckets.cat.codes, index=column.index)
    if column.isna().any():
        places = places.where(column.notna(), len(order))
        order.append(MISSING)
    return places.astype("int64"), order


def _zero_without_sign(column: pd.Series) -> pd.Series:
    """Return column with -0.0 turned into 0.0, so that every zero shows as "0.0".

    -0.0 equals 0.0 but prints as "-0.0", which would split the zeros'
    rows when values are shown as text. Columns that are not floats are
    returned as they are.
    """
    if pd.api.types.is_float_dtype(column):
        return column.replace(-0.0, 0.0)
    return column


def _pair_counts(row_levels: pd.Series, column_levels: pd.Series, row_order: list, column_order: list) -> pd.DataFrame:
    """Count the rows at each pair of levels: one row per level of row_order, one column per level of column_order.

    row_levels and column_levels hold each row's level of the two columns,
    as its place in row_order and column_order (as _column_levels makes
    them), with the same index. The rows and columns are labelled with the
    levels written as text. A pair of levels with no rows gets 0.
    """
    counts = row_levels.groupby([row_levels, column_levels], sort=False).size().unstack(fill_value=0)
    counts = counts.reindex(index=range(len(row_order)), columns=range(len(column_order)), fill_value=0)
    counts.index = pd.Index([str(level) for level in row_order], name=counts.index.name)
    counts.columns = pd.Index([str(level) for level in column_order])
    return counts.astype("int64")


def _display_form(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of table shaped to display where the index is hidden (as in Snowflake).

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
    """Display table whole: every row and every column, whatever pandas' display limits.

    Every function that displays a table displays it through this helper,
    most often in display form (``_show_whole(_display_form(table))``).
    pandas' limits on rows and columns are lifted for this one table only,
    and are as they were afterwards. Returns nothing.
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
    a 2-D numpy array). Levels with no rows are left out first. Chi-square
    is the sum of (observed - expected)^2 / expected, where expected is the
    row's total times the column's total over all rows. V = sqrt(chi-square
    / (rows * (k - 1))), where k is the smaller of the numbers of levels on
    the two sides, with no bias correction. Returns a float from 0 to 1;
    fewer than two levels left on either side scores 0.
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


def _auc(target: pd.Series, feature: pd.Series) -> float:
    """The chance that a positive-class row has a higher feature value than an other-class row.

    Ties count half (scikit-learn's ROC AUC). target holds 0/1 integers;
    rows where the feature is missing are left out. Missing (NaN) when
    either class has no rows with a value.
    """
    present = feature.notna()
    if target[present].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(target[present], feature[present]))


def _check_target(df: pd.DataFrame, target: str) -> None:
    """Raise a ValueError unless target is a column of df that holds only 0/1 or True/False.

    Missing values aside. 0.0/1.0 floats, which pandas makes of 0/1
    integers with missing values, count too. The error names the target.
    """
    _check_columns_exist(df, [target])
    if not df[target].dropna().isin([0, 1]).all():
        raise ValueError(f"Target {target!r} must hold only 0/1 integers or True/False.")


def _rows_with_known_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Return the rows of df where target is known, with target as 0/1 integers.

    So the target's sum counts the positive class. Check the target with
    _check_target first.
    """
    known = df[df[target].notna()].copy()
    known[target] = known[target].astype("int64")
    return known


def _categorical_and_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Name the columns that can be features or a segment, in column order.

    These are the categorical and numeric columns; date columns are left out.
    """
    usable = _categorical_columns(df) + _numeric_columns(df)
    return [name for name in df.columns if name in usable]


def _target_features(df: pd.DataFrame, target: str, columns: list[str] | None) -> list[str]:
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


def _numeric_features(df: pd.DataFrame, target: str, columns: list[str] | None) -> list[str]:
    """Name the numeric features to show against target.

    By default, every numeric column other than target, in column order.
    With ``columns``, those columns, in the order given, after checking
    each is a numeric feature.
    """
    features = [name for name in _numeric_columns(df) if name != target]
    if columns is None:
        return features
    _check_columns(df, columns, features, "numeric feature")
    return list(columns)


def _level_counts(target: pd.Series, row_levels: pd.Series, order: list) -> pd.DataFrame:
    """Count the rows (n) and positive-class rows (n_positive) at each level.

    target holds 0/1 integers and row_levels each row's level, as its place
    in order (as _column_levels makes them), with the same index. Returns
    one row per level of order, in that order, indexed by the level written
    as text; a level with no rows gets 0.
    """
    counts = target.groupby(row_levels, sort=False).agg(["size", "sum"])
    counts = counts.reindex(range(len(order)), fill_value=0).astype("int64")
    counts.columns = ["n", "n_positive"]
    counts.index = pd.Index([str(level) for level in order], name=counts.index.name)
    return counts


def _score_feature(known: pd.DataFrame, target: str, name: str, top_n: int, n_buckets: int):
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


def _correlation_pairs(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """The correlation of each pair of numeric columns, in dataset order.

    ``method`` is "pearson" or "spearman"; any other raises a ValueError.
    One row per pair (``column_a`` before ``column_b`` in ``df``), from the
    rows where both values are present (pandas ranks within them for
    Spearman). Pairs whose correlation is undefined (NaN), including every
    pair with a constant column, are left out.
    """
    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', not {method!r}.")
    matrix = df[_numeric_columns(df)].corr(method=method)
    names = list(matrix.columns)
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            correlation = matrix.loc[column_a, column_b]
            if not pd.isna(correlation):
                rows.append((column_a, column_b, correlation))
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    return pairs.astype({"correlation": "float64"})
