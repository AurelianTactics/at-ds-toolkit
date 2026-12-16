"""The plots of an experiment's evaluation, each drawn on its own matplotlib Figure for the record.

Every plot is a ``matplotlib.figure.Figure`` made directly, never through
pyplot, so no figure is opened or displayed: a notebook, a test and a job
with no screen all draw and write it the same way.
"""

import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from .evaluation import AFTER_CALIBRATION, BEFORE_CALIBRATION
from .row_sets import ROW_SETS

# The size of each plot, in inches, and the dots per inch it is written at.
PLOT_SIZE = (6.4, 4.8)
PLOT_DPI = 100


def roc_plot(row_sets: pd.Series, target: pd.Series, predictions: pd.Series) -> Figure:
    """Return the ROC plot: a curve per row set of the true positive rate against the false positive rate.

    ``row_sets``, ``target`` (0/1 integers) and ``predictions`` are matched
    by their index. The legend gives each row set's AUC, and a dashed line
    shows a model no better than chance. A row set that does not hold both
    classes has no curve.
    """
    figure = Figure(figsize=PLOT_SIZE)
    ax = figure.subplots()
    for row_set, target_in_set, predictions_in_set in _row_set_rows(row_sets, target, predictions):
        false_positive_rate, true_positive_rate, _ = roc_curve(target_in_set, predictions_in_set)
        auc = roc_auc_score(target_in_set, predictions_in_set)
        ax.plot(false_positive_rate, true_positive_rate, label=f"{row_set} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    return figure


def precision_recall_plot(row_sets: pd.Series, target: pd.Series, predictions: pd.Series) -> Figure:
    """Return the precision-recall plot: a curve per row set of the precision against the recall.

    The rows are matched as in ``roc_plot``. The legend gives each row set's
    baseline, the precision of a model no better than chance, and a dotted
    line of the curve's colour marks it. A row set that does not hold both
    classes has no curve.
    """
    figure = Figure(figsize=PLOT_SIZE)
    ax = figure.subplots()
    for row_set, target_in_set, predictions_in_set in _row_set_rows(row_sets, target, predictions):
        precision, recall, _ = precision_recall_curve(target_in_set, predictions_in_set)
        baseline = target_in_set.mean()
        (curve,) = ax.plot(recall, precision, label=f"{row_set} (baseline {baseline:.3f})")
        ax.axhline(baseline, linestyle=":", color=curve.get_color())
    ax.set(title="Precision and recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
    ax.legend()
    return figure


def calibration_plot(calibration: pd.DataFrame) -> Figure:
    """Return the calibration plot: each row set's deciles, the target rate against the mean prediction.

    ``calibration`` is the calibration table (``calibration_table``). A
    dashed line marks perfect calibration, where each decile's target rate
    equals its mean prediction; a point above it is a decile whose chances
    are too low. When the table holds the predictions after calibration
    too, each row set has a solid line before calibration and a dotted line
    of the same colour after it, labelled so.
    """
    figure = Figure(figsize=PLOT_SIZE)
    ax = figure.subplots()
    calibrated = (calibration["calibration"] == AFTER_CALIBRATION).any()
    for row_set in ROW_SETS:
        in_set = calibration[(calibration["row_set"] == row_set) & (calibration["calibration"] == BEFORE_CALIBRATION)]
        label = f"{row_set}, before calibration" if calibrated else row_set
        (line,) = ax.plot(in_set["mean_prediction"], in_set["target_rate"], marker="o", label=label)
        if calibrated:
            after = calibration[(calibration["row_set"] == row_set) & (calibration["calibration"] == AFTER_CALIBRATION)]
            ax.plot(
                after["mean_prediction"],
                after["target_rate"],
                marker="s",
                linestyle=":",
                color=line.get_color(),
                label=f"{row_set}, after calibration",
            )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    ax.set(title="Calibration by decile", xlabel="Mean prediction", ylabel="Target rate")
    ax.legend()
    return figure


def class_predictions_plot(row_sets: pd.Series, target: pd.Series, predictions: pd.Series) -> Figure:
    """Return the plot of the predictions of each class: a panel per row set, a histogram per class.

    The rows are matched as in ``roc_plot``. Each histogram shows the share
    of its class's rows in each of 20 equal ranges of the prediction from 0
    to 1, so the two classes can be compared whatever their row counts; the
    less they overlap, the better the model separates them. A class with no
    rows in a row set has no histogram there.
    """
    figure = Figure(figsize=(3 * PLOT_SIZE[0] * 0.6, PLOT_SIZE[1]), layout="constrained")
    panels = figure.subplots(1, len(ROW_SETS), sharey=True)
    target, predictions = target.loc[row_sets.index], predictions.loc[row_sets.index]
    for ax, row_set in zip(panels, ROW_SETS):
        in_set = row_sets == row_set
        for target_class in [0, 1]:
            in_class = predictions[in_set & (target == target_class)]
            if in_class.empty:
                continue
            weights = [1 / len(in_class)] * len(in_class)
            ax.hist(in_class, bins=20, range=(0, 1), weights=weights, alpha=0.5, label=f"target {target_class}")
        ax.set(title=row_set, xlabel="Prediction")
        ax.legend()
    panels[0].set_ylabel("Share of the class's rows")
    return figure


def lift_plot(lift: pd.DataFrame) -> Figure:
    """Return the lift plot: each row set's lift by decile, decile 1 the highest predictions.

    ``lift`` is the lift table (``lift_table``). A dashed line marks a lift
    of 1, a decile with the row set's baseline.
    """
    figure = Figure(figsize=PLOT_SIZE)
    ax = figure.subplots()
    for row_set in ROW_SETS:
        in_set = lift[lift["row_set"] == row_set]
        ax.plot(in_set["decile"], in_set["lift"], marker="o", label=row_set)
    ax.axhline(1, linestyle="--", color="grey", label="no lift")
    ax.set(title="Lift by decile", xlabel="Decile (1 = highest predictions)", ylabel="Lift", xticks=range(1, 11))
    ax.legend()
    return figure


def cumulative_gains_plot(lift: pd.DataFrame) -> Figure:
    """Return the cumulative gains plot: each row set's capture rate against the cumulative share of its rows.

    ``lift`` is the lift table (``lift_table``). Each curve starts at 0
    and 0 and has a point at the end of each decile that has rows, at the
    actual cumulative share of the rows, so it stays right when ties make
    the deciles uneven. A dashed line marks a model no better than chance,
    which reaches 10% of the positive class in 10% of the rows. A row set
    with no positive rows has no capture rate, and no curve.
    """
    figure = Figure(figsize=PLOT_SIZE)
    ax = figure.subplots()
    for row_set in ROW_SETS:
        in_set = lift[lift["row_set"] == row_set]
        if in_set.empty or in_set["capture_rate"].isna().any():
            continue
        ax.plot([0, *in_set["cumulative_share"]], [0, *in_set["capture_rate"]], marker="o", label=row_set)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="no better than chance")
    ax.set(
        title="Cumulative gains",
        xlabel="Share of the rows, highest predictions first",
        ylabel="Capture rate: share of the positive class reached",
    )
    ax.legend()
    return figure


def importance_plot(importance: pd.DataFrame) -> Figure:
    """Return the importance plot: a bar per feature of its mean fall in AUC on the test rows, with its spread.

    ``importance`` is the importance table (``importance_table``), the
    largest fall first, drawn at the top. Each bar's line spans one standard
    deviation of the falls either side of the mean.
    """
    figure = Figure(figsize=(PLOT_SIZE[0], max(PLOT_SIZE[1], 0.3 * len(importance))), layout="constrained")
    ax = figure.subplots()
    ax.barh(importance["feature"][::-1], importance["auc_drop"][::-1], xerr=importance["auc_drop_std"][::-1])
    ax.axvline(0, color="grey")
    ax.set(title="Importance on the test rows", xlabel="Fall in AUC when the feature is shuffled")
    return figure


def lightgbm_importance_plot(importance: pd.DataFrame) -> Figure:
    """Return the plot of LightGBM's built-in importance: a panel of each feature's gain, and one of its SHAP value.

    ``importance`` is LightGBM's built-in importance table
    (``lightgbm_importance_table``), the largest gain first. Both panels
    keep its order, the largest gain at the top, so a feature is on the same
    line in each: the left panel is its gain on the training rows, the right
    its mean absolute SHAP value on the test rows.
    """
    figure = Figure(figsize=(1.6 * PLOT_SIZE[0], max(PLOT_SIZE[1], 0.3 * len(importance))), layout="constrained")
    gain, shap = figure.subplots(1, 2)
    features = importance["feature"][::-1]
    gain.barh(features, importance["gain"][::-1])
    gain.set(title="Gain, on the training rows", xlabel="Total gain of the feature's splits")
    shap.barh(features, importance["mean_abs_shap"][::-1])
    shap.set(title="Mean absolute SHAP value, on the test rows", xlabel="Mean absolute SHAP value (log odds)")
    return figure


def _row_set_rows(row_sets: pd.Series, target: pd.Series, predictions: pd.Series) -> list[tuple]:
    """Each row set, in order, with its rows' target and predictions; row sets that do not hold both classes left out."""
    rows = []
    for row_set in ROW_SETS:
        in_set = row_sets.index[row_sets == row_set]
        if target.loc[in_set].nunique() == 2:
            rows.append((row_set, target.loc[in_set], predictions.loc[in_set]))
    return rows
