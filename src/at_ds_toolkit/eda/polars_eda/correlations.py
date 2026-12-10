"""Correlations between the numeric columns, and associations between all columns, of a polars DataFrame."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from ._helpers import (
    _categorical_and_numeric_columns,
    _column_levels,
    _correlation_pairs,
    _cramers_v,
    _display_form,
    _missing_values_as_in_pandas,
    _pair_counts,
    _show_and_close,
    _show_whole,
)

# The columns of top_associations, and their dtypes, so an empty table has them too.
ASSOCIATION_COLUMNS = [
    "column_a",
    "column_b",
    "cramers_v",
    "n_levels_a",
    "n_levels_b",
    "level_a",
    "level_b",
    "pct_b_in_a",
    "pct_b_all",
]
ASSOCIATION_DTYPES = {
    "cramers_v": "float64",
    "n_levels_a": "int64",
    "n_levels_b": "int64",
    "level_a": "object",
    "level_b": "object",
    "pct_b_in_a": "float64",
    "pct_b_all": "float64",
}

# The strongest pair of levels of a pair that has none (see _strongest_levels): all four missing.
NO_STRONGEST_LEVELS = {"level_a": None, "level_b": None, "pct_b_in_a": float("nan"), "pct_b_all": float("nan")}


def top_correlations(df: pl.DataFrame, n: int = 10, method: str = "pearson") -> pd.DataFrame:
    """Display and return the most strongly correlated pairs of numeric columns.

    Up to ``n`` rows with ``column_a``, ``column_b`` and ``correlation``,
    ordered by absolute correlation, strongest first, so a strong negative
    correlation outranks a weaker positive one (ties keep dataset order).
    Each pair appears once, with ``column_a`` the column that comes first
    in ``df``.

    ``method`` is ``"pearson"`` (how close the pair is to a straight line)
    or ``"spearman"`` (the Pearson correlation of the ranks, ties sharing
    their average rank, so a pair that rises steadily but not in a straight
    line scores 1). Any other method raises a ValueError. Either is computed
    in polars on all rows, for each pair from the rows where both values are
    present (null and NaN both count as missing, as in pandas); Spearman
    ranks within those rows, as pandas does. Numeric columns are integer or
    float columns (booleans are not numeric). Constant columns, and pairs
    whose correlation is undefined, are left out. With fewer than two usable
    numeric columns the table is empty but has the usual columns.

    Displays the table whole, rounded to 3 decimals; returns it at full precision,
    as a pandas DataFrame. Its index is a plain 0..n, so no index column is
    added.
    """
    pairs = _correlation_pairs(df, method)
    ranked = pairs.sort_values("correlation", key=abs, ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    _show_whole(_display_form(ranked))
    return ranked


def plot_correlation_heatmap(df: pl.DataFrame, method: str = "pearson", cluster: bool = True) -> None:
    """Draw a heatmap of the correlations between numeric columns, each pair once.

    Shows the lower triangle only, annotated, on a fixed colour scale from
    -1 to 1, titled with the method ("Pearson correlation" or "Spearman
    correlation"). The values are the ones ``top_correlations`` ranks with
    the same ``method``, computed in polars on all rows; any other method
    raises a ValueError. Constant columns are left out; a pair whose
    correlation is undefined is a blank cell. With nothing to plot, prints a
    one-line message and draws nothing.

    With ``cluster=True`` the columns are ordered so that columns that go
    together sit side by side, and a group of columns that measure one
    thing shows as a block: scipy's hierarchical clustering with average
    linkage, on 1 minus the absolute correlation (an undefined pair counts
    as no correlation). With ``cluster=False`` they are in dataset order.
    The values drawn are the same either way.

    Shows the figure, then closes it. Returns nothing.
    """
    pairs = _correlation_pairs(df, method)
    if pairs.empty:
        print("No pair of numeric columns has a correlation to plot.")
        return
    used = set(pairs["column_a"]) | set(pairs["column_b"])
    names = [name for name in df.columns if name in used]
    if cluster:
        names = _clustered_order(pairs, names)
    matrix = _lower_triangle(pairs, names)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f", ax=ax)
    ax.set_title(f"{method.capitalize()} correlation")
    _show_and_close(fig)


def _clustered_order(pairs: pd.DataFrame, names: list[str]) -> list[str]:
    """``names`` reordered so that columns that go together sit side by side.

    The order of the leaves of scipy's hierarchical clustering with average
    linkage, where the distance between two columns is 1 minus the absolute
    value of their correlation in ``pairs``. A pair missing from ``pairs``
    (undefined) is at distance 1, as if not correlated at all.
    """
    distance = pd.DataFrame(1.0, index=names, columns=names)
    for column_a, column_b, correlation in pairs.itertuples(index=False):
        distance.loc[column_a, column_b] = 1 - abs(correlation)
        distance.loc[column_b, column_a] = 1 - abs(correlation)
    for name in names:
        distance.loc[name, name] = 0.0
    tree = linkage(squareform(distance.to_numpy()), method="average")
    return [names[i] for i in leaves_list(tree)]


def _lower_triangle(pairs: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """The matrix a lower-triangle heatmap draws: each pair's value once, in the order of names.

    pairs holds one row per pair: its two columns, then its value. The rows
    are names from the second on, the columns names up to the second to
    last, so each pair's cell sits below the diagonal, in the row of
    whichever of its two columns comes later in names. A cell with no pair
    is missing, drawn blank.
    """
    position = {name: i for i, name in enumerate(names)}
    matrix = pd.DataFrame(float("nan"), index=names[1:], columns=names[:-1])
    for column_a, column_b, value in pairs.itertuples(index=False):
        first, last = sorted([column_a, column_b], key=position.get)
        matrix.loc[last, first] = value
    return matrix


def top_associations(df: pl.DataFrame, n: int = 10, top_n: int = 10, n_buckets: int = 10) -> pd.DataFrame:
    """Display and return the most strongly associated pairs of categorical and numeric columns, and what is behind each.

    Up to ``n`` rows, strongest first (ties keep dataset order). Each pair
    appears once, with ``column_a`` the column that comes first in ``df``.
    The columns:

    - ``column_a``, ``column_b`` and ``cramers_v``, the pair's association;
    - ``n_levels_a`` and ``n_levels_b``: the number of levels of each
      column, as the pair's cross table forms them;
    - ``level_a`` and ``level_b``: the pair's strongest pair of levels, as
      text;
    - ``pct_b_in_a``: the percent (0 to 100) of the rows at ``level_a``
      that are at ``level_b``;
    - ``pct_b_all``: the percent of all rows at ``level_b``.

    So a row reads: when ``plan`` is ``premium``, 92% of rows have
    ``support`` = ``priority``, against 20% of all rows.

    The association of a pair is the plain Cramér's V (no bias correction,
    as in ``rank_features``) of the cross table of the two columns' levels,
    from 0 (no association) to 1, counted in polars on all rows. The levels
    follow the rules of ``cross_table`` with the same ``top_n`` and
    ``n_buckets``: a categorical column's ``top_n`` most frequent values,
    then ``(other)``; a numeric column's values, or its ``n_buckets``
    equal-frequency buckets; then ``(missing)`` (null and NaN both count as
    missing, as in pandas). So ``cross_table(df, column_a, column_b,
    percent=None)`` shows the counts behind each value, and
    ``percent="row"`` shows ``pct_b_in_a`` in its cell. Every categorical
    and numeric column takes part; date columns are left out. A column with
    a single level scores 0 with every other column. With fewer than two
    such columns the table is empty but has the usual columns.

    The strongest pair of levels is the cell of the cross table that adds
    most to the chi-square, (observed - expected)^2 / expected, among the
    cells with more rows than expected; ties go to the first cell in level
    order (``column_a``'s levels first, then ``column_b``'s). A ``(missing)``
    or ``(other)`` level can be one of them. A pair that scores 0, for want
    of two levels with rows on each side, has ``level_a``, ``level_b`` and
    the two percents missing.

    Displays the table whole, rounded to 3 decimals; returns it at full precision,
    as a pandas DataFrame. Its index is a plain 0..n, so no index column is
    added.
    """
    pairs = _association_pairs(df, top_n, n_buckets)
    ranked = pairs.sort_values("cramers_v", ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    _show_whole(_display_form(ranked))
    return ranked


def plot_association_heatmap(df: pl.DataFrame, top_n: int = 10, n_buckets: int = 10, cluster: bool = True) -> None:
    """Draw a heatmap of the associations between categorical and numeric columns, each pair once.

    Shows the lower triangle only, annotated, on a fixed colour scale from 0
    to 1, titled "Association (Cramér's V)". The values are the ones
    ``top_associations`` ranks with the same ``top_n`` and ``n_buckets``,
    counted in polars on all rows: every categorical and numeric column
    takes part, date columns are left out. With fewer than two such
    columns, prints a one-line message and draws nothing.

    With ``cluster=True`` the columns are ordered as in
    ``plot_correlation_heatmap``, so that columns that go together sit side
    by side: scipy's hierarchical clustering with average linkage, on 1
    minus the association. With ``cluster=False`` they are in dataset order.
    The values drawn are the same either way.

    Shows the figure, then closes it. Returns nothing.
    """
    pairs = _association_pairs(df, top_n, n_buckets)[["column_a", "column_b", "cramers_v"]]
    if pairs.empty:
        print("Fewer than two categorical or numeric columns: no association to plot.")
        return
    names = _categorical_and_numeric_columns(df)
    if cluster:
        names = _clustered_order(pairs, names)
    matrix = _lower_triangle(pairs, names)

    # Grows with the number of columns, so the annotations stay readable.
    side = max(6, 0.5 * len(names))
    fig, ax = plt.subplots(figsize=(side + 2, side))
    sns.heatmap(matrix, vmin=0, vmax=1, cmap="Blues", annot=True, fmt=".2f", ax=ax)
    ax.set_title("Association (Cramér's V)")
    _show_and_close(fig)


def _association_pairs(df: pl.DataFrame, top_n: int, n_buckets: int) -> pd.DataFrame:
    """The Cramér's V of each pair of categorical and numeric columns, and what is behind it, in dataset order.

    One row per pair (``column_a`` before ``column_b`` in ``df``), from the
    counts of the pair's levels as ``cross_table`` makes them: the columns
    of ``top_associations``. Returned as a pandas DataFrame.
    """
    # Store missing values as pandas would, so both packages form the same levels.
    df = _missing_values_as_in_pandas(df)
    names = _categorical_and_numeric_columns(df)
    levels = {name: _column_levels(df, name, top_n, n_buckets) for name in names}
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            a_levels, a_order = levels[column_a]
            b_levels, b_order = levels[column_b]
            counts = _pair_counts(a_levels, b_levels, a_order, b_order)
            n_levels_a, n_levels_b = counts.shape
            rows.append(
                {
                    "column_a": column_a,
                    "column_b": column_b,
                    "cramers_v": _cramers_v(counts),
                    "n_levels_a": n_levels_a,
                    "n_levels_b": n_levels_b,
                    **_strongest_levels(counts),
                }
            )
    pairs = pd.DataFrame(rows, columns=ASSOCIATION_COLUMNS)
    return pairs.astype(ASSOCIATION_DTYPES)


def _strongest_levels(counts: pd.DataFrame) -> dict:
    """The strongest pair of levels of a pair's cross table, and the two percents that describe it.

    counts holds the rows at each pair of levels, as ``_pair_counts`` makes
    them: one row per level of the first column, one column per level of
    the second, labelled with the levels as text. The strongest pair of
    levels is the cell that adds most to the chi-square, (observed -
    expected)^2 / expected, among the cells with more rows than expected;
    ties go to the first cell in level order (the first column's levels
    first, then the second's). Returns four columns of top_associations,
    keyed by name: ``level_a`` and ``level_b``, the two levels as text;
    ``pct_b_in_a``, the percent (0 to 100) of the rows at ``level_a`` that
    are at ``level_b``; and ``pct_b_all``, the percent of all rows at
    ``level_b``. With fewer than two levels with rows on either side (a
    pair that scores 0), or no cell above expected, the four are missing.
    The pandas module's helper, unchanged.
    """
    observed = counts.to_numpy(dtype="float64")
    row_totals = observed.sum(axis=1)
    column_totals = observed.sum(axis=0)
    if (row_totals > 0).sum() < 2 or (column_totals > 0).sum() < 2:
        return NO_STRONGEST_LEVELS
    n_rows = observed.sum()
    expected = np.outer(row_totals, column_totals) / n_rows
    above = observed > expected
    if not above.any():
        return NO_STRONGEST_LEVELS
    # A cell above expected has an expected count above 0, and adds more than 0.
    adds = np.zeros_like(observed)
    adds[above] = (observed[above] - expected[above]) ** 2 / expected[above]
    # argmax takes the first of tied cells, reading the rows (the first column's levels) first.
    i, j = np.unravel_index(adds.argmax(), adds.shape)
    # Worked out as cross_table works out its percents, so the two agree.
    pct_b_in_a = observed[i, j] / row_totals[i] * 100
    pct_b_all = column_totals[j] / n_rows * 100
    return {
        "level_a": str(counts.index[i]),
        "level_b": str(counts.columns[j]),
        "pct_b_in_a": float(pct_b_in_a),
        "pct_b_all": float(pct_b_all),
    }
