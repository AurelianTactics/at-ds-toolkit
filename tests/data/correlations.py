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


# --- Spearman ----------------------------------------------------------------
# Spearman is the Pearson correlation of the ranks, ties sharing their
# average rank, ranked within the rows where both values are present.

# "cube" is x cubed: it rises at every step, but not in a straight line.
# Its ranks are x's ranks, so Spearman is 1.
# Pearson is not 1: x deviates from 3 by -2 -1 0 1 2 (squares sum to 10),
# cube from 45 by -44 -37 -18 19 80 (squares sum to 10390); the products
# sum to 88 + 37 + 0 + 19 + 160 = 304, so 304 / sqrt(10 * 10390), about 0.943.
CURVED = {
    "x": [1, 2, 3, 4, 5],
    "cube": [1, 8, 27, 64, 125],
}

# "tied" has two pairs of ties, which share their average rank:
# 1 1 2 3 3 ranks as 1.5 1.5 3 4.5 4.5, deviating from 3 by
# -1.5 -1.5 0 1.5 1.5 (squares sum to 9). x's ranks deviate by -2 -1 0 1 2
# (squares sum to 10). The products sum to 3 + 1.5 + 0 + 1.5 + 3 = 9,
# so 9 / sqrt(9 * 10) = 3 / sqrt(10), about 0.949.
TIES = {
    "x": [1, 2, 3, 4, 5],
    "tied": [1, 1, 2, 3, 3],
}

# "a" is missing in row 5 (a NaN in polars too) and "b" in row 2 (a null
# in polars). The pair uses rows 0, 1, 3 and 4: there a is 1 2 4 5 and b is
# 10 20 30 50, both ranking as 1 2 3 4, so Spearman is 1.
# Ranking each column on all of its own values first would give a the
# ranks 1 2 4 5 and b the ranks 1 2 3 4 in those rows, and not 1.
RANK_GAPS = {
    "a": [1.0, 2.0, 3.0, 4.0, 5.0, NAN],
    "b": [10, 20, None, 30, 50, 60],
}


# --- heatmap order -------------------------------------------------------------

# "a" and "c" go together, with "zigzag" between them in dataset order.
# a deviates from 3.5 by -2.5 -1.5 -0.5 0.5 1.5 2.5 (squares sum to 17.5)
# and c by -2.5 -1.5 -0.5 0.5 2.5 1.5 (the same, last two swapped). The
# products sum to 6.25 + 2.25 + 0.25 + 0.25 + 3.75 + 3.75 = 16.5, so a, c
# is 16.5 / 17.5, about 0.943. zigzag deviates from 1.5 by
# 0.5 -0.5 0.5 -0.5 0.5 -0.5 (squares sum to 1.5): with a the products sum
# to -1.5, so -1.5 / sqrt(17.5 * 1.5), about -0.293; with c they sum to
# -0.5, so about -0.098. Ordered by 1 minus the absolute correlation, a and
# c are closest and sit side by side; zigzag goes at one end.
SIDE_BY_SIDE = {
    "a": [1, 2, 3, 4, 5, 6],
    "zigzag": [2, 1, 2, 1, 2, 1],
    "c": [1, 2, 3, 4, 6, 5],
}
