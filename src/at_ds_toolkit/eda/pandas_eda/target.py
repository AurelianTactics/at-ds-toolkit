"""Features of a pandas DataFrame against a target."""

import pandas as pd
import seaborn as sns
from IPython.display import display

from ._helpers import _check_columns, _numeric_columns, _plot_grid


def plot_numeric_by_target(
    df: pd.DataFrame, target: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """Draw one violin plot per numeric feature, split by the classes of target.

    Shows which features separate the classes. Each panel is titled with
    the feature's name and has one violin per class. The target's distinct
    values are the classes whatever its dtype, so a 0/1 integer target works
    as it is. The target is never plotted as a feature. ``columns``
    restricts the plot to those numeric features; by default every numeric
    column other than the target is plotted.

    Displays and returns a table with one row per feature and class, in
    feature order then sorted class order: ``feature``, ``class``, and the
    ``mean`` and ``median`` of the feature's non-missing values in that class.

    Rows where the target is missing are left out of the plot and the table.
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
    with_target = df[df[target].notna()]
    table = _means_and_medians_by_class(with_target, target, columns)
    if not columns:
        print("No numeric features to plot.")
        display(table)
        return table
    if len(with_target) == 0:
        print("No rows to plot.")
        display(table)
        return table

    # Classes become text so seaborn treats them as categories, in sorted order.
    class_names = with_target[target].astype(str)
    classes = [str(value) for value in table["class"].unique()]
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        if with_target[name].notna().any():
            sns.violinplot(x=class_names, y=with_target[name], order=classes, ax=ax)
            ax.set_title(name)
        else:
            ax.set_title(f"{name} (all missing)")
        ax.set_xlabel(target)
        ax.set_ylabel("")
    fig.tight_layout()
    display(table)
    return table


def _means_and_medians_by_class(df: pd.DataFrame, target: str, columns: list[str]) -> pd.DataFrame:
    """The mean and median of each feature in columns for each class of target.

    One row per feature and class, in the order of columns, then classes in
    sorted order, with ``feature``, ``class``, ``mean`` and ``median``.
    Missing feature values are ignored; a class with no values of a feature
    gets NaN. Rows whose target is missing must already be left out. With
    no columns or no rows the table is empty but has the same columns.
    """
    if not columns or len(df) == 0:
        empty = pd.DataFrame(columns=["feature", "class", "mean", "median"])
        return empty.astype({"mean": "float64", "median": "float64"})
    parts = []
    for name in columns:
        stats = df.groupby(target, observed=True)[name].agg(["mean", "median"])
        stats = stats.reset_index(names="class")
        stats.insert(0, "feature", name)
        parts.append(stats)
    return pd.concat(parts, ignore_index=True)
