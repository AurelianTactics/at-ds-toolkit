"""The comparison table: every run of a project's Snowflake experiment in one table, to compare dozens of experiments.

The Snowflake module reads the runs, their settings and their metrics; the
plain function here builds the table from them, so it runs and is tested
with no connection.
"""

import pandas as pd

from .evaluation import metric_direction, top_share_metric_name
from .record import logged_metric_name

# The settings of a run the comparison table shows, beside its name and status.
SHOWN_SETTINGS = ["hypothesis", "algorithm"]

# The top share the comparison table shows first: the comparison table's own choice, not tied to the default top
# shares. A run whose top shares leave it out has these columns missing.
FRONT_TOP_SHARE = 0.1
# The metrics the comparison table shows first after the main metric: the lift and the capture rate at the top 10%.
FRONT_METRICS = [top_share_metric_name(metric, FRONT_TOP_SHARE) for metric in ["lift", "capture_rate"]]

# The row sets each metric shown first is given for, in their order: the test rows judge a model, and the validation
# rows beside them show overfitting.
FRONT_ROW_SETS = ["test", "validation"]


def comparison_table(
    runs: pd.DataFrame, settings: pd.DataFrame, metrics: pd.DataFrame, main_metric: str | None = None
) -> pd.DataFrame:
    """Return the comparison table: one row per run of a Snowflake experiment, with its settings shown and metrics.

    ``runs`` has a row per run, its ``run_name`` and its ``status`` as
    Snowflake writes it, such as ``FINISHED``. ``settings`` has a row per run,
    its ``run_name`` and one column per logged setting, by its dotted name.
    ``metrics`` has a row per run, its ``run_name`` and one column per logged
    metric, named by metric and row set as the record's
    ``logged_metric_name`` names it, such as ``auc_validation``.

    The table's columns are ``run_name``, ``hypothesis``, ``algorithm``,
    ``status``, lower-cased, as in ``finished`` or ``failed``, then the
    metrics: first the main metric, the lift at the top 10% and the capture
    rate at the top 10%, each on the test rows and then on the validation
    rows, as in ``auc_test``, ``auc_validation``, ``lift_top_0.1_test``,
    ``lift_top_0.1_validation``, ``capture_rate_top_0.1_test`` and
    ``capture_rate_top_0.1_validation``, then every other metric in name
    order. A column that no run logged is left out, and a main metric that
    is one of the two at the top 10% is shown once. A setting or a metric a
    run did not log, as a failed run logs no metric, a run logged before a
    metric was added lacks it and a run whose top shares leave out 10% lacks
    the two at the top 10%, is missing.

    The rows are ordered by the main metric on all the test rows, before
    any calibration, as in ``auc_test``, best first, by the metric's
    direction (``metric_direction``): highest first for a metric where
    higher is better, lowest first for one where lower is better, such as
    log loss or the ECE. Runs with the metric missing come last. The main
    metric is the runs' ``main_metric`` setting, unless ``main_metric``
    gives another; runs that name more than one, with none given, raise a
    ValueError. When no run logged the main metric on the test rows, or the
    main metric has no direction, such as the baseline, the rows keep the
    order of ``runs``.
    """
    main_metric = main_metric or _runs_main_metric(settings)
    shown = settings.reindex(columns=["run_name", *SHOWN_SETTINGS])
    table = runs[["run_name"]].merge(shown, on="run_name", how="left")
    table["status"] = runs["status"].str.lower().to_numpy()
    table = table.merge(metrics[["run_name", *_metric_columns(metrics, main_metric)]], on="run_name", how="left")
    if not main_metric:
        return table
    column = logged_metric_name(main_metric, "test")
    direction = metric_direction(main_metric)
    if column not in table or direction is None:
        return table
    ascending = direction == "lower"
    return table.sort_values(column, ascending=ascending, na_position="last", kind="stable").reset_index(drop=True)


def _metric_columns(metrics: pd.DataFrame, main_metric: str | None) -> list[str]:
    """The metric columns of ``metrics`` in the comparison table's order: the main metric, the lift and the capture
    rate at the top 10%, each on the test and then the validation rows, then the others in name order.

    A column ``metrics`` does not have is left out, and none is given twice.
    """
    logged = [column for column in metrics.columns if column != "run_name"]
    first_metrics = [main_metric, *FRONT_METRICS] if main_metric else FRONT_METRICS
    first = []
    for metric in first_metrics:
        for row_set in FRONT_ROW_SETS:
            column = logged_metric_name(metric, row_set)
            if column in logged and column not in first:
                first.append(column)
    return first + sorted(column for column in logged if column not in first)


def _runs_main_metric(settings: pd.DataFrame) -> str | None:
    """The one ``main_metric`` setting the runs name, or None when no run logged one.

    Runs that name more than one raise a ValueError naming them.
    """
    named = sorted(settings.reindex(columns=["main_metric"])["main_metric"].dropna().unique())
    if len(named) > 1:
        raise ValueError(
            f"The runs name more than one main_metric: {', '.join(named)}. Give one to order the table by."
        )
    return named[0] if named else None
