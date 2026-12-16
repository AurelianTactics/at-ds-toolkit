"""The plots of an experiment are drawn with no display, each showing the row sets where that applies."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import plots

from data.pipeline_evaluation_tables import SCORED_DECILES, importance_rows, score_by_signal

ROW_SETS = ["training", "validation", "test"]


def scored() -> pd.DataFrame:
    """The scored rows of SCORED_DECILES."""
    return pd.DataFrame(SCORED_DECILES)


def legend_texts(figure: Figure) -> list[str]:
    """The legend texts of every panel of the figure, in order."""
    return [text.get_text() for ax in figure.axes if ax.get_legend() for text in ax.get_legend().get_texts()]


def test_the_roc_plot_draws_a_curve_for_each_row_set_with_its_auc():
    rows = scored()

    figure = plots.roc_plot(rows["row_set"], rows["target"], rows["prediction"])

    assert legend_texts(figure) == [
        # Training: the positive rows at places 5, 8 and 12 have 1, 3 and 6 other rows above them, so 10 of the
        # 6 * 14 (positive, other) pairs are the wrong way round: 74 / 84.
        "training (AUC 0.881)",
        # Validation: the positive rows 0.9 and 0.5 are above 3 and 2 of the 3 other rows: 5 / 6.
        "validation (AUC 0.833)",
        # Test: every prediction is the same, so every pair is a tie, counting half.
        "test (AUC 0.500)",
    ]


def test_the_precision_recall_plot_draws_a_curve_for_each_row_set_with_its_baseline():
    rows = scored()

    figure = plots.precision_recall_plot(rows["row_set"], rows["target"], rows["prediction"])

    assert legend_texts(figure) == [
        "training (baseline 0.300)",
        "validation (baseline 0.400)",
        "test (baseline 0.200)",
    ]


def test_the_calibration_plot_draws_each_row_sets_deciles_against_the_line_of_perfect_calibration():
    rows = scored()
    calibration = pipeline.calibration_table(rows["row_set"], rows["target"], rows["prediction"])

    figure = plots.calibration_plot(calibration)

    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert list(lines) == [*ROW_SETS, "perfect calibration"]
    assert list(lines["validation"].get_xdata()) == [0.9, 0.7, 0.5, 0.3, 0.1]
    assert list(lines["validation"].get_ydata()) == [1.0, 0.0, 1.0, 0.0, 0.0]


def test_the_calibration_plot_draws_each_row_set_before_and_after_calibration_when_it_was_calibrated():
    rows = scored()
    calibrated = pd.Series(0.5, index=rows.index)
    calibration = pipeline.calibration_table(rows["row_set"], rows["target"], rows["prediction"], calibrated)

    figure = plots.calibration_plot(calibration)

    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    labels = [f"{row_set}, {which} calibration" for row_set in ROW_SETS for which in ["before", "after"]]
    assert list(lines) == [*labels, "perfect calibration"]
    assert list(lines["validation, before calibration"].get_xdata()) == [0.9, 0.7, 0.5, 0.3, 0.1]
    assert list(lines["validation, after calibration"].get_xdata()) == [0.5] * 5
    assert list(lines["validation, after calibration"].get_ydata()) == [1.0, 0.0, 1.0, 0.0, 0.0]
    assert lines["test, after calibration"].get_color() == lines["test, before calibration"].get_color()


def test_the_class_predictions_plot_draws_a_panel_for_each_row_set_with_both_classes():
    rows = scored()

    figure = plots.class_predictions_plot(rows["row_set"], rows["target"], rows["prediction"])

    assert [ax.get_title() for ax in figure.axes] == ROW_SETS
    assert legend_texts(figure) == ["target 0", "target 1"] * 3


def test_the_curves_and_histograms_leave_out_a_row_set_or_class_with_no_rows():
    rows = scored()
    rows.loc[rows["row_set"] == "test", "target"] = 0

    roc = plots.roc_plot(rows["row_set"], rows["target"], rows["prediction"])
    class_predictions = plots.class_predictions_plot(rows["row_set"], rows["target"], rows["prediction"])

    assert [text.split(" ")[0] for text in legend_texts(roc)] == ["training", "validation"]
    assert legend_texts(class_predictions) == ["target 0", "target 1"] * 2 + ["target 0"]


def test_the_lift_plot_draws_each_row_sets_lift_by_decile():
    rows = scored()
    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    figure = plots.lift_plot(lift)

    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert list(lines) == [*ROW_SETS, "no lift"]
    assert list(lines["validation"].get_xdata()) == [1, 3, 5, 7, 9]
    assert list(lines["validation"].get_ydata()) == pytest.approx([2.5, 0, 2.5, 0, 0])


def test_the_cumulative_gains_plot_draws_each_row_sets_capture_rate_against_its_cumulative_share_from_0():
    rows = scored()
    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    figure = plots.cumulative_gains_plot(lift)

    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert list(lines) == [*ROW_SETS, "no better than chance"]
    # Validation: one row in each of 5 deciles, with the 2 positive rows in the first and the third.
    assert list(lines["validation"].get_xdata()) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert list(lines["validation"].get_ydata()) == pytest.approx([0, 0.5, 0.5, 1, 1, 1])
    # Test: all 10 rows are tied, so in one decile, which reaches every row and every positive row at once.
    assert list(lines["test"].get_xdata()) == pytest.approx([0, 1])
    assert list(lines["test"].get_ydata()) == pytest.approx([0, 1])
    chance = lines["no better than chance"]
    assert (list(chance.get_xdata()), list(chance.get_ydata()), chance.get_linestyle()) == ([0, 1], [0, 1], "--")


def test_the_cumulative_gains_plot_leaves_out_a_row_set_with_no_positive_rows():
    rows = scored()
    rows.loc[rows["row_set"] == "test", "target"] = 0
    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    figure = plots.cumulative_gains_plot(lift)

    assert legend_texts(figure) == ["training", "validation", "no better than chance"]


def test_the_importance_plot_draws_a_bar_for_each_feature_the_largest_at_the_top():
    rows = importance_rows()
    features = ["ignored", "signal", "constant"]
    importance = pipeline.importance_table(score_by_signal, rows[features], rows["churned"], seed=0)

    figure = plots.importance_plot(importance)

    ax = figure.axes[0]
    labels_top_to_bottom = [label.get_text() for label in ax.get_yticklabels()][::-1]
    assert labels_top_to_bottom == ["signal", "ignored", "constant"]


def test_the_lightgbm_importance_plot_has_a_panel_for_gain_and_one_for_shap_the_largest_gain_at_the_top():
    importance = pd.DataFrame(
        {
            "feature": ["tenure", "contract", "region"],
            "gain": [30.0, 20.0, 10.0],
            "splits": [12, 8, 3],
            "mean_abs_shap": [0.1, 0.5, 0.2],
        }
    )

    figure = plots.lightgbm_importance_plot(importance)

    gain, shap = figure.axes
    assert gain.get_title() == "Gain, on the training rows"
    assert shap.get_title() == "Mean absolute SHAP value, on the test rows"
    for ax, widths in [(gain, [30.0, 20.0, 10.0]), (shap, [0.1, 0.5, 0.2])]:
        labels_top_to_bottom = [label.get_text() for label in ax.get_yticklabels()][::-1]
        assert labels_top_to_bottom == ["tenure", "contract", "region"]
        assert [bar.get_width() for bar in ax.patches][::-1] == pytest.approx(widths)


def test_the_plots_open_no_pyplot_figure_so_nothing_is_displayed(shown_figures):
    rows = scored()
    calibration = pipeline.calibration_table(rows["row_set"], rows["target"], rows["prediction"])
    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    plots.roc_plot(rows["row_set"], rows["target"], rows["prediction"])
    plots.calibration_plot(calibration)
    plots.cumulative_gains_plot(lift)
    plt.show()

    assert plt.get_fignums() == []
    assert shown_figures == []
