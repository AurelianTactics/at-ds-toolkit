"""Hand-built data for the level rules tests: levels learned from some rows and applied to others."""

NAN = float("nan")

# --- a categorical column ----------------------------------------------------

# Four training rows of plan, with top_n=2: "basic" has 2 rows and "pro" 1
# row, and so does "team", which "pro" beats on its text. The learned top
# levels are ["basic", "pro"]. The training rows have no missing value.
PLAN_TRAINING = {"plan": ["basic", "pro", "basic", "team"]}

# Five other rows: "pro" is the second top level (place 1), "free" was never
# seen and "team" is not a top level, so both are (other) (place 2), "basic"
# is the first top level (place 0) and None is (missing) (place 3).
PLAN_OTHER = {"plan": ["pro", "free", None, "basic", "team"]}
PLAN_OTHER_PLACES = [1, 2, 3, 0, 2]
PLAN_OTHER_ORDER = ["basic", "pro", "(other)", "(missing)"]

# Three training rows with no other value and no missing value, top_n=2: the
# learned top levels are ["basic", "pro"]. Two other rows, an unseen "team"
# and a missing value, still get (other) and (missing).
TWO_PLANS_TRAINING = {"plan": ["basic", "pro", "basic"]}
TWO_PLANS_OTHER = {"plan": ["team", None]}
TWO_PLANS_OTHER_PLACES = [2, 3]
TWO_PLANS_OTHER_ORDER = ["basic", "pro", "(other)", "(missing)"]

# --- a numeric column cut into buckets ---------------------------------------

# Ten training rows of tenure, 1 to 10, with no missing value, and
# n_buckets=2: 10 distinct values are more than 2, so the levels are
# pd.qcut's 2 equal-frequency buckets. Their edges are the quantiles 0, 0.5
# and 1 of 1..10: 1.0, 5.5 and 10.0. The first bucket includes its lowest
# edge, so its label shows that edge less 0.001 (pandas' precision of 3).
TENURE_TRAINING = {"tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
TENURE_LEVELS = {"kind": "buckets", "edges": [1.0, 5.5, 10.0]}

# Five other rows: -3 is below the first edge, so it gets the first bucket
# (place 0); 5.5 is the first bucket's top edge (place 0); 6 is in the
# second bucket (place 1); 42 is above the last edge, so it gets the last
# bucket (place 1); NaN is (missing) (place 2), which the training rows did
# not have.
TENURE_OTHER = {"tenure": [-3.0, 5.5, 6.0, 42.0, NAN]}
TENURE_OTHER_PLACES = [0, 0, 1, 1, 2]
TENURE_OTHER_ORDER = ["(0.999, 5.5]", "(5.5, 10.0]", "(missing)"]

# --- a numeric column whose levels are its values ----------------------------

# Four training rows of seats, with n_buckets=10: 3 distinct values are no
# more than 10, so each value is a level, in value order: 0.0, 1.0, 2.0,
# labelled with their text.
SEATS_TRAINING = {"seats": [1.0, 0.0, 2.0, 1.0]}
SEATS_LEVELS = {"kind": "values", "values": [0.0, 1.0, 2.0], "labels": ["0.0", "1.0", "2.0"]}

# Five other rows: 2.0 is the third value (place 2), 5.0 and 1.5 were never
# seen, so both are (other) (place 3), NaN is (missing) (place 4) and 0.0
# is the first value (place 0).
SEATS_OTHER = {"seats": [2.0, 5.0, NAN, 0.0, 1.5]}
SEATS_OTHER_PLACES = [2, 3, 4, 0, 3]
SEATS_OTHER_ORDER = ["0.0", "1.0", "2.0", "(other)", "(missing)"]
