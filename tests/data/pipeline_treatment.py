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

# Training rows for the impute and scale steps: two numeric features, and a text and a boolean one they leave alone.
NUMERIC_TRAINING = {
    # Known values 2, 4, 4, 4, 5, 5, 7, 9 and two missing ones.
    "income": [2.0, None, 4.0, 4.0, None, 4.0, 5.0, 5.0, 7.0, 9.0],
    # Five 1s and five 3s.
    "tenure_months": [1, 3, 1, 3, 1, 3, 1, 3, 1, 3],
    "plan": ["a", "b", "a", "b", "a", "b", "a", "b", "a", None],
    "autopay": [True, False, True, False, True, False, True, False, True, False],
}

# The impute step's learned values: each numeric feature's median in the training rows, missing values skipped.
# income: the middle two of the 8 known values, sorted, are 4 and 5, so (4 + 5) / 2 = 4.5.
# tenure_months: the middle two of the 10 values, sorted, are 1 and 3, so 2.
IMPUTE = {"income": 4.5, "tenure_months": 2.0}

# The scale step's learned values: each numeric feature's mean and standard deviation in the training rows.
# income: mean 40 / 8 = 5; squared distances from it 9, 1, 1, 1, 0, 0, 4, 16 sum to 32, and sqrt(32 / 8) = 2.
# tenure_months: mean 20 / 10 = 2; every value is 1 from it, so sqrt(10 / 10) = 1.
SCALE = {"income": {"mean": 5.0, "std": 2.0}, "tenure_months": {"mean": 2.0, "std": 1.0}}

# Other rows for the impute and scale steps, with values the training rows never had (income 1, tenure_months 5 and 0).
NUMERIC_OTHER_ROWS = {
    "income": [None, 9.0, 1.0],
    "tenure_months": [5, 2, 0],
    "plan": ["c", None, "a"],
    "autopay": [True, True, False],
}
# Imputed: the missing income becomes 4.5; tenure_months has no missing value.
IMPUTED_INCOME = [4.5, 9.0, 1.0]
# Scaled: (value - mean) / std. A missing value stays missing.
SCALED_INCOME = [None, (9.0 - 5.0) / 2.0, (1.0 - 5.0) / 2.0]
SCALED_TENURE_MONTHS = [(5 - 2.0) / 1.0, (2 - 2.0) / 1.0, (0 - 2.0) / 1.0]

# The one_hot step's learned values with top_n 2, from TRAINING: each categorical feature's top 2 levels, most frequent
# first, as the EDA level rules form them. contract_type: monthly 3 rows, yearly 2. plan: c 3 rows, then a and b 2
# each, and a's text sorts first. autopay: True 5 rows, False 2.
ONE_HOT_TOP_2 = {
    "contract_type": ["monthly", "yearly"],
    "plan": ["c", "a"],
    "autopay": [True, False],
}

# The 0/1 columns of OTHER_ROWS with ONE_HOT_TOP_2, in column order, each feature's in place of the feature itself:
# its top levels, then (other) and (missing). Weekly and d, which the training rows never had, count as (other).
ONE_HOT_OTHER_ROWS = {
    "contract_type=monthly": [0, 0, 0],
    "contract_type=yearly": [1, 0, 0],
    "contract_type=(other)": [0, 1, 0],
    "contract_type=(missing)": [0, 0, 1],
    "plan=c": [0, 0, 1],
    "plan=a": [0, 1, 0],
    "plan=(other)": [1, 0, 0],
    "plan=(missing)": [0, 0, 0],
    "autopay=True": [0, 1, 1],
    "autopay=False": [1, 0, 0],
    "autopay=(other)": [0, 0, 0],
    "autopay=(missing)": [0, 0, 0],
    "tenure_months": [9, 10, 11],
}
