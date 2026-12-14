"""Hand-built rows for the training pipeline's treatment steps, with the learned values worked out by hand."""

# Training rows: two categorical features, a boolean one (categorical too) and a numeric one.
TRAINING = {
    # monthly 3 rows, yearly 2, two_year 1, and one missing value, which is not a level.
    "contract_type": ["monthly", "yearly", "monthly", "two_year", "yearly", "monthly", None],
    # c 3 rows, then a and b 2 rows each: equal counts go to the level whose text sorts first.
    "plan": ["b", "a", "b", "a", "c", "c", "c"],
    # True 5 rows, False 2.
    "autopay": [True, False, True, True, False, True, True],
    "tenure_months": [1, 2, 3, 4, 5, 6, 7],
}

# The categories step's learned values: each categorical feature's levels, most frequent first.
CATEGORIES = {
    "contract_type": ["monthly", "yearly", "two_year"],
    "plan": ["c", "a", "b"],
    "autopay": [True, False],
}

# Other rows: weekly and d are levels the training rows never had.
OTHER_ROWS = {
    "contract_type": ["yearly", "weekly", None],
    "plan": ["d", "a", "c"],
    "autopay": [False, True, True],
    "tenure_months": [9, 10, 11],
}
