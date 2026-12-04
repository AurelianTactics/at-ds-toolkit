"""Parity tests for top_correlations and plot_correlation_heatmap.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


@pytest.mark.parametrize("frame", ["ranked", "gaps", "people", "numbers", "passengers", "empty"])
def test_top_correlations_parity(frame, request):
    expected = pandas_eda.top_correlations(request.getfixturevalue(f"{frame}_pd"))

    summary = polars_eda.top_correlations(request.getfixturevalue(f"{frame}_pl"))

    pd.testing.assert_frame_equal(summary, expected)
