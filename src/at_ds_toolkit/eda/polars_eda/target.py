"""Features of a polars DataFrame against a target."""

import pandas as pd
import polars as pl
import polars.selectors as cs
import seaborn as sns
from IPython.display import display

from ._helpers import _check_columns, _numeric_columns, _plot_grid, _sample_note, _sample_rows


def plot_numeric_by_target(
    df: pl.DataFrame, target: str, columns: list[str] | None = None, max_rows: int = 100_000
) -> pd.DataFrame:
    """Draw one violin plot per numeric feature, split by the classes of target.

    Shows which features separate the classes. Each panel is titled with
    the feature's name and has one violin per class. The target's distinct
    values are the classes whatever its dtype, so a 0/1 integer target works
    as it is. The target is never plotted as a feature. ``columns``
    restricts the plot to those numeric features; by default every numeric
    column other than the target is plotted.

    Displays and returns a pandas table with one row per feature and class,
    in feature order then sorted class order: ``feature``, ``class``, and
    the ``mean`` and ``median`` of the feature's non-missing values in that
    class. The table is computed in polars on all rows, never on a sample.

    Rows where the target is missing are left out of the plot and the table.
    As in pandas, null and NaN both count as missing.

    When more than ``max_rows`` rows have a target, the violins are drawn
    from a seeded random sample of ``max_rows`` of them (the same sample on
    every run) and the figure title says "sample of N of M rows".

    With no numeric features or no rows, prints a one-line message, draws
    nothing, and displays and returns the empty table.
    """
    if target not in df.columns:
        raise ValueError(f"Column {target!r} is not in the DataFrame.")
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
        display(table)
        return table
    if with_target.height == 0:
        print("No rows to plot.")
        display(table)
        return table

    sample = _sample_rows(with_target, max_rows)
    # Classes become text so seaborn treats them as categories, in sorted order.
    class_names = [str(value) for value in sample[target]]
    classes = [str(value) for value in table["class"].unique()]
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        if sample[name].null_count() < sample.height:
            sns.violinplot(x=class_names, y=sample[name].to_numpy(), order=classes, ax=ax)
            ax.set_title(name)
        else:
            ax.set_title(f"{name} (all missing)")
        ax.set_xlabel(target)
    if sample.height < with_target.height:
        fig.suptitle(_sample_note(sample.height, with_target.height))
    fig.tight_layout()
    display(table)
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
