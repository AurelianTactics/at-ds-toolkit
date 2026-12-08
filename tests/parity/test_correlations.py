"""Parity tests for top_correlations and top_associations.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.correlations import APART, ASSOCIATED, BUCKETED, CURVED, GAPS, RANK_GAPS, RANKED, TIES
from data.overview import PEOPLE, empty
from data.summaries import NUMBERS, passengers


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize(
    "data",
    [
        pytest.param(RANKED, id="ranked"),
        pytest.param(GAPS, id="gaps"),
        pytest.param(CURVED, id="curved"),
        pytest.param(TIES, id="ties"),
        pytest.param(RANK_GAPS, id="rank_gaps"),
    ],
)
def test_top_correlations_parity(data, method):
    expected = pandas_eda.top_correlations(frame(data, "pandas"), method=method)

    summary = polars_eda.top_correlations(frame(data, "polars"), method=method)

    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_top_correlations_parity_on_the_demo_data(method, churn_pd, churn_pl):
    expected = pandas_eda.top_correlations(churn_pd, method=method)

    summary = polars_eda.top_correlations(churn_pl, method=method)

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


@pytest.mark.parametrize("top_n, n_buckets", [(10, 10), (1, 2)])
@pytest.mark.parametrize(
    "data",
    [
        pytest.param(ASSOCIATED, id="associated"),
        pytest.param(BUCKETED, id="bucketed"),
        pytest.param(APART, id="apart"),
        pytest.param(GAPS, id="gaps"),
    ],
)
def test_top_associations_parity(data, top_n, n_buckets):
    expected = pandas_eda.top_associations(frame(data, "pandas"), n=1000, top_n=top_n, n_buckets=n_buckets)

    summary = polars_eda.top_associations(frame(data, "polars"), n=1000, top_n=top_n, n_buckets=n_buckets)

    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("top_n, n_buckets", [(10, 10), (1, 2)])
def test_top_associations_parity_on_the_demo_data(top_n, n_buckets, churn_pd, churn_pl):
    expected = pandas_eda.top_associations(churn_pd, n=1000, top_n=top_n, n_buckets=n_buckets)

    summary = polars_eda.top_associations(churn_pl, n=1000, top_n=top_n, n_buckets=n_buckets)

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
