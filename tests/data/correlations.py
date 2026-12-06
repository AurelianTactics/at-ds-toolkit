"""Hand-built data for the correlation tests."""

import pandas as pd

NAN = float("nan")

# Five rows whose Pearson correlations come out as round numbers.
# The column names sort in the reverse of dataset order, so a column_a
# chosen alphabetically would show up as wrong.
# "x" deviates from its mean (3) by -2 -1 0 1 2, "pos" by 0 -2 -1 2 1 and
# "neg" by 2 1 0 -2 -1; each column's squared deviations sum to 10, so
# each correlation is (sum of products of deviations) / 10:
# - x, pos:   0 + 2 + 0 + 2 + 2 =  6, so  0.6
# - x, neg:  -4 - 1 + 0 - 2 - 2 = -9, so -0.9
# - pos, neg: 0 - 2 + 0 - 4 - 1 = -7, so -0.7
# Ranked by strength: (x, neg) -0.9, (pos, neg) -0.7, (x, pos) 0.6.
RANKED = {
    "x": [1, 2, 3, 4, 5],
    "pos": [3, 1, 2, 5, 4],
    "neg": [5, 4, 3, 1, 2],
}

# Six rows with missing values in different rows of different columns.
# Each pair uses only the rows where both of its values are present:
# - x, y uses rows 0-3: x 1 2 3 4 and y 2 1 4 3. Both deviate from 2.5 with
#   squares summing to 5, products sum to 3, so 3 / 5 = 0.6.
# - x, z uses rows 1-4: x 2 3 4 5 and z 5 4 3 2, so -1.
# - y, z uses rows 1, 2, 3 and 5: y 1 4 3 6 (mean 3.5, squares sum 13) and
#   z 5 4 3 1 (mean 3.25, squares sum 8.75), products sum to -9.5,
#   so -9.5 / sqrt(13 * 8.75), about -0.89.
# Dropping every row with any missing value would leave only rows 1-3 and
# give different numbers. In polars, x holds a NaN while y and z hold nulls.
GAPS = {
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, NAN],
    "y": [2, 1, 4, 3, None, 6],
    "z": [None, 5, 4, 3, 2, 1],
}


def gaps_display():
    """The top correlations of GAPS as displayed: correlations rounded to 3 decimals.

    The table keeps its plain 0..n index, so no column is added.
    -9.5 / sqrt(13 * 8.75) = -0.89073... shows as -0.891.
    """
    return pd.DataFrame(
        {
            "column_a": ["x", "y", "x"],
            "column_b": ["z", "z", "y"],
            "correlation": [-1.0, -0.891, 0.6],
        }
    )
