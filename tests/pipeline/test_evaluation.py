"""The long metrics table has a row per row set, segment and metric, with the row count and the count of the positive class."""

import pandas as pd

from at_ds_toolkit import pipeline

from data.pipeline_evaluation import SCORED, expected_metrics


def test_metrics_table_gives_each_metric_of_each_row_set_worked_out_by_hand():
    scored = pd.DataFrame(SCORED)

    metrics = pipeline.metrics_table(scored["row_set"], scored["target"], scored["prediction"])

    pd.testing.assert_frame_equal(metrics, expected_metrics())


def test_metrics_table_reads_the_rows_by_their_index_not_their_place():
    scored = pd.DataFrame(SCORED, index=range(100, 109))
    prediction = scored["prediction"].iloc[::-1]

    metrics = pipeline.metrics_table(scored["row_set"], scored["target"], prediction)

    pd.testing.assert_frame_equal(metrics, expected_metrics())
