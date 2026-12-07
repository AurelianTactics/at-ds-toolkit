"""Correlations between the numeric columns of a polars DataFrame: a table and a heatmap."""

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import polars.selectors as cs
import seaborn as sns
from IPython.display import display
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from ._helpers import _display_form, _numeric_columns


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

    Displays the table rounded to 3 decimals; returns it at full precision,
    as a pandas DataFrame. Its index is a plain 0..n, so no index column is
    added.
    """
    pairs = _correlation_pairs(df, method)
    ranked = pairs.sort_values("correlation", key=abs, ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    display(_display_form(ranked))
    return ranked


def plot_correlation_heatmap(
    df: pl.DataFrame, method: str = "pearson", cluster: bool = True
) -> None:
    """Draw a heatmap of the correlations between numeric columns, each pair once.

    Shows the lower triangle only, annotated, on a fixed colour scale from
    -1 to 1, titled with the method ("Pearson correlation" or "Spearman
    correlation"). The values are the ones ``top_correlations`` ranks with
    the same ``method``, computed in polars on all rows; any other method
    raises a ValueError. Constant columns are left out; a pair whose
    correlation is undefined is a blank cell. With nothing to plot, prints a
    one-line message and draws nothing.

    With ``cluster=True`` the columns are ordered so that columns that go
    together sit side by side, and a group of redundant columns shows as a
    block: scipy's hierarchical clustering with average linkage, on 1 minus
    the absolute correlation (an undefined pair counts as no correlation).
    With ``cluster=False`` they are in dataset order. The values drawn are
    the same either way.

    Returns nothing.
    """
    pairs = _correlation_pairs(df, method)
    if pairs.empty:
        print("No pair of numeric columns has a correlation to plot.")
        return
    used = set(pairs["column_a"]) | set(pairs["column_b"])
    names = [name for name in df.columns if name in used]
    if cluster:
        names = _clustered_order(pairs, names)
    position = {name: i for i, name in enumerate(names)}
    # Rows from the second column on, columns up to the second to last:
    # each pair's cell sits below the diagonal, in the row of whichever of
    # its two columns comes later.
    matrix = pd.DataFrame(float("nan"), index=names[1:], columns=names[:-1])
    for column_a, column_b, correlation in pairs.itertuples(index=False):
        first, last = sorted([column_a, column_b], key=position.get)
        matrix.loc[last, first] = correlation

    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f")
    plt.title(f"{method.capitalize()} correlation")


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


def _correlation_pairs(df: pl.DataFrame, method: str) -> pd.DataFrame:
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
