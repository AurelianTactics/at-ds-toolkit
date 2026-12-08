"""Parity tests for top_correlations and top_associations.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.overview import PEOPLE, empty
from data.summaries import NUMBERS, passengers

FRAMES = [
    "ranked",
    "gaps",
    "curved",
    "ties",
    "rank_gaps",
    "churn",
]


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("frame", FRAMES)
def test_top_correlations_parity(frame, method, request):
    expected = pandas_eda.top_correlations(request.getfixturevalue(f"{frame}_pd"), method=method)

    summary = polars_eda.top_correlations(request.getfixturevalue(f"{frame}_pl"), method=method)

    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("data", [pytest.param(PEOPLE, id="people"), pytest.param(empty, id="empty")])
def test_top_correlations_parity_on_people_and_on_no_rows(data, method):
    expected = pandas_eda.top_correlations(frame(data, "pandas"), method=method)

    summary = polars_eda.top_correlations(frame(data, "polars"), method=method)

    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("data", [pytest.param(NUMBERS, id="numbers"), pytest.param(passengers, id="passengers")])
def test_top_correlations_parity_on_numbers_and_on_passengers(data, method):
    expected = pandas_eda.top_correlations(frame(data, "pandas"), method=method)

    summary = polars_eda.top_correlations(frame(data, "polars"), method=method)

    pd.testing.assert_frame_equal(summary, expected)


ASSOCIATION_FRAMES = [
    "associated",
    "bucketed",
    "apart",
    "gaps",
    "churn",
]


@pytest.mark.parametrize("top_n, n_buckets", [(10, 10), (1, 2)])
@pytest.mark.parametrize("frame", ASSOCIATION_FRAMES)
def test_top_associations_parity(frame, top_n, n_buckets, request):
    expected = pandas_eda.top_associations(
        request.getfixturevalue(f"{frame}_pd"), n=1000, top_n=top_n, n_buckets=n_buckets
    )

    summary = polars_eda.top_associations(
        request.getfixturevalue(f"{frame}_pl"), n=1000, top_n=top_n, n_buckets=n_buckets
    )

    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("top_n, n_buckets", [(10, 10), (1, 2)])
@pytest.mark.parametrize("data", [pytest.param(PEOPLE, id="people"), pytest.param(empty, id="empty")])
def test_top_associations_parity_on_people_and_on_no_rows(data, top_n, n_buckets):
    expected = pandas_eda.top_associations(frame(data, "pandas"), n=1000, top_n=top_n, n_buckets=n_buckets)

    summary = polars_eda.top_associations(frame(data, "polars"), n=1000, top_n=top_n, n_buckets=n_buckets)

    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("top_n, n_buckets", [(10, 10), (1, 2)])
@pytest.mark.parametrize("data", [pytest.param(NUMBERS, id="numbers"), pytest.param(passengers, id="passengers")])
def test_top_associations_parity_on_numbers_and_on_passengers(data, top_n, n_buckets):
    expected = pandas_eda.top_associations(frame(data, "pandas"), n=1000, top_n=top_n, n_buckets=n_buckets)

    summary = polars_eda.top_associations(frame(data, "polars"), n=1000, top_n=top_n, n_buckets=n_buckets)

    pd.testing.assert_frame_equal(summary, expected)
