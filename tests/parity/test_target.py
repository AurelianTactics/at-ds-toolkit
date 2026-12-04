"""Parity tests for plot_numeric_by_target.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


@pytest.mark.parametrize(
    "frame, target",
    [
        ("by_target", "survived"),  # integer 0/1 target
        ("by_target", "klass"),  # string target with missing values
        ("people", "survived"),  # boolean target, features with null and NaN
        ("empty", "survived"),  # no rows
    ],
)
def test_plot_numeric_by_target_parity(frame, target, request):
    expected = pandas_eda.plot_numeric_by_target(request.getfixturevalue(f"{frame}_pd"), target)

    table = polars_eda.plot_numeric_by_target(request.getfixturevalue(f"{frame}_pl"), target)

    pd.testing.assert_frame_equal(table, expected)
