"""Parity tests for top_correlations and plot_correlation_heatmap.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


FRAMES = [
    "ranked",
    "gaps",
    "curved",
    "ties",
    "rank_gaps",
    "people",
    "numbers",
    "passengers",
    "empty",
    "churn",
]


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("frame", FRAMES)
def test_top_correlations_parity(frame, method, request):
    expected = pandas_eda.top_correlations(request.getfixturevalue(f"{frame}_pd"), method=method)

    summary = polars_eda.top_correlations(request.getfixturevalue(f"{frame}_pl"), method=method)

    pd.testing.assert_frame_equal(summary, expected)
