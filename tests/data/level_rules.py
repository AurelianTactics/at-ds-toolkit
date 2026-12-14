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
