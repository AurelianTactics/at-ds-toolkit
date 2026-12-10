"""Hand-built data for the correlation and association tests."""

from datetime import datetime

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


def shown_heatmap(figure):
    """Read the column order and the annotated values of a shown lower-triangle heatmap.

    Takes one figure recorded by ``shown_figures``. The heatmap's columns
    are the order without its last column, and its rows the order without
    its first. Returns (order, sorted annotated values).
    """
    ax = figure["panels"][0]
    columns = [label.get_text() for label in ax.get_xticklabels()]
    rows = [label.get_text() for label in ax.get_yticklabels()]
    assert rows[:-1] == columns[1:]
    return columns + rows[-1:], sorted(text.get_text() for text in ax.texts)


# --- associations ----------------------------------------------------------------
# The association of a pair is the plain Cramér's V of the cross table of
# the two columns' levels: chi-square is the sum over the cells of
# (observed - expected)^2 / expected, with expected = row total * column
# total / rows, and V = sqrt(chi-square / (rows * (k - 1))), k the smaller
# number of levels.

# Four rows. "copy" is a copy of "a", so a, copy is 1: each of the 4 cells
# is 2 or 0 against an expected 1, so chi-square is 4 and
# V = sqrt(4 / (4 * 1)) = 1.
# "num" (numeric, 2 distinct values, so each value is a level) against a:
#   x: 1 -> 1, 2 -> 1;  y: 1 -> 2, 2 -> 0.
#   Row totals 2 and 2, column totals 3 and 1, so expected is 1.5 and 0.5
#   in each row. chi-square = 2 * (0.5^2 / 1.5 + 0.5^2 / 0.5) = 4 / 3, and
#   V = sqrt((4 / 3) / 4) = sqrt(1 / 3), about 0.577. copy, num is the same.
# "constant" has a single level, so it scores 0 with every column.
# "signed_up" is a date column, so it is left out.
# Ranked: (a, copy) 1; then (a, num) and (copy, num), tied, in dataset
# order; then the three pairs with constant, 0, in dataset order.
ASSOCIATED = {
    "a": ["x", "x", "y", "y"],
    "copy": ["x", "x", "y", "y"],
    "signed_up": [datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 3, 1), datetime(2024, 4, 1)],
    "num": [1, 2, 1, 1],
    "constant": ["k", "k", "k", "k"],
}

# Six rows, checked against cross_table(df, "city", "age", percent=None,
# top_n=1, n_buckets=2). city's one top level is Oslo; Rome and Lima are
# (other); the last row is (missing). age has 6 distinct values, more than
# 2, so it is cut into 2 equal-frequency buckets at its median, 35:
# 10, 20, 30 in the low bucket and 40, 50, 60 in the high one.
#              low  high  total
#   Oslo         2     1      3     (10, 20 | 40)
#   (other)      1     1      2     (Rome 30 | Lima 50)
#   (missing)    0     1      1     (60)
#   total        3     3      6
# Expected: Oslo 1.5 and 1.5, (other) 1 and 1, (missing) 0.5 and 0.5.
# chi-square = 2 * 0.5^2 / 1.5 + 0 + 2 * 0.5^2 / 0.5 = 1/3 + 1 = 4/3,
# k = 2, so V = sqrt((4/3) / 6) = sqrt(2) / 3, about 0.471.
BUCKETED = {
    "city": ["Oslo", "Oslo", "Oslo", "Rome", "Lima", None],
    "age": [10, 20, 40, 30, 50, 60],
}
BUCKETED_COUNTS = [[2, 1], [1, 1], [0, 1]]

# "a" and "c" go together (c is a copy of a, so 1), with "unrelated"
# between them in dataset order. unrelated against a (or c): each level of
# a has one p and one q, so every cell is 1 against an expected 1, and V is
# 0. Clustered, a and c sit side by side.
APART = {
    "a": ["x", "x", "y", "y"],
    "unrelated": ["p", "q", "p", "q"],
    "c": ["x", "x", "y", "y"],
}


# --- the strongest pair of levels of an association ---------------------------
# The strongest pair of levels is the cell of the pair's cross table that
# adds most to the chi-square, (observed - expected)^2 / expected, among the
# cells with more rows than expected. pct_b_in_a is the percent of the rows
# at level_a that are at level_b; pct_b_all the percent of all rows at level_b.

# Ten rows. support's levels by frequency: standard (7), then priority (3).
#              standard  priority  total
#   basic             6         0      6
#   premium           1         3      4
#   total             7         3     10
# Expected: basic 4.2 and 1.8, premium 2.8 and 1.2. Two cells are above
# expected: basic, standard adds 1.8^2 / 4.2, about 0.771; premium,
# priority adds 1.8^2 / 1.2 = 2.7, the most. So the pair reads: when plan
# is premium, 3 of 4 rows (75%) have support priority, against 3 of 10 (30%).
STRONGEST = {
    "plan": ["basic"] * 6 + ["premium"] * 4,
    "support": ["standard"] * 6 + ["priority"] * 3 + ["standard"],
}

# Eight rows, every level of 4 rows, so each cell expects 2.
#        p  q
#   x    1  3
#   y    3  1
# x, q and y, p are both 3 against 2, and both add 1^2 / 2 = 0.5: a tie.
# The first cell in level order (a's levels first, then b's) is x, q; read
# by b's levels first it would be y, p. 3 of x's 4 rows (75%) are at q,
# against 4 of 8 (50%).
TIED = {
    "a": ["x", "x", "x", "x", "y", "y", "y", "y"],
    "b": ["p", "q", "q", "q", "p", "p", "p", "q"],
}

# Six rows, with top_n=1: Oslo is city's one top level, the rest (other);
# no is rain's, and yes is (other).
#            no  (other)  total
#   Oslo      3        0      3
#   (other)   1        2      3
#   total     4        2      6
# Expected: 2 and 1 in each row. Oslo, no adds 1^2 / 2 = 0.5; (other),
# (other) adds 1^2 / 1 = 1, the most. 2 of city's (other) 3 rows (66.7%)
# are at rain's (other), against 2 of 6 (33.3%). chi-square is
# 0.5 + 1 + 0.5 + 1 = 3, so V = sqrt(3 / 6).
OTHER_STRONGEST = {
    "city": ["Oslo", "Oslo", "Oslo", "Rome", "Lima", "Kyiv"],
    "rain": ["no", "no", "no", "yes", "yes", "no"],
}

# BUCKETED (above) with top_n=1 and n_buckets=2: the expected counts are
# Oslo 1.5 and 1.5, (other) 1 and 1, (missing) 0.5 and 0.5. Oslo, low adds
# 0.5^2 / 1.5, about 0.167; (missing), high adds 0.5^2 / 0.5 = 0.5, the
# most. The one (missing) row (100%) is in the high bucket, against 3 of 6
# rows (50%). The buckets are labelled with pd.qcut's interval text.
BUCKETED_LOW = "(9.999, 35.0]"
BUCKETED_HIGH = "(35.0, 60.0]"
