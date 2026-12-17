"""Hand-built rows for the woe treatment step, the WoE model and the IV model, with their numbers worked out by hand.

Ten training rows, 4 of the positive class and 6 of the other, so the
baseline is 4 / 10 = 0.4 and its log odds ln(0.4 / 0.6) = ln(2/3) = -0.405465.
A level's WoE is ln(positive share / other share); a level where one class has
no rows gets half a row added to both its counts (the half-row rule).
"""

import math

# Learned with two top levels and two buckets, and no bucket edges given: the woe step's settings, as learn_woe takes them.
WOE_SETTINGS = {"top_n": 2, "n_buckets": 2, "edges": {}}
# The woe step's default settings, which the resolved settings fill in: ten top levels and ten buckets, no edges given.
WOE_DEFAULT_SETTINGS = {"top_n": 10, "n_buckets": 10, "edges": {}}

TRAINING = {
    "contract_type": [
        "monthly",
        "monthly",
        "monthly",
        "monthly",
        "yearly",
        "yearly",
        "yearly",
        "yearly",
        "two_year",
        "two_year",
    ],
    "tenure_months": [1, 2, 3, 8, 4, 6, 7, 9, 5, 10],
}
TARGET = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]

# contract_type, top 2 levels: monthly 4 rows (3 positive, 1 other), yearly 4 rows (1 positive, 3 other),
# and (other), the 2 two_year rows (0 positive, 2 other).
# - monthly:  shares 3/4 and 1/6, WoE ln(4.5) = 1.504077, IV part (0.75 - 0.166667) * 1.504077 = 0.877378
# - yearly:   shares 1/4 and 3/6, WoE ln(0.5) = -0.693147, IV part (0.25 - 0.5) * -0.693147 = 0.173287
# - (other):  half-row rule, shares 0.5/4 = 0.125 and 2.5/6 = 0.416667, WoE ln(0.3) = -1.203973,
#             IV part (0.125 - 0.416667) * -1.203973 = 0.351159
# IV = 0.877378 + 0.173287 + 0.351159 = 1.401824
CONTRACT_WOE = {"monthly": math.log(4.5), "yearly": math.log(0.5), "(other)": math.log(0.3)}
CONTRACT_IV = 1.401824

# tenure_months, 2 equal-frequency buckets with edges 1, 5.5 and 10: the first holds tenures 1-5
# (rows 0, 1, 2, 4, 8: 4 positive, 1 other), the second tenures 6-10 (0 positive, 5 other).
# - (0.999, 5.5]: shares 4/4 and 1/6, WoE ln(6) = 1.791759, IV part (1 - 0.166667) * 1.791759 = 1.493133
# - (5.5, 10.0]:  half-row rule, shares 0.5/4 = 0.125 and 5.5/6 = 0.916667, WoE ln(0.125 / 0.916667)
#                 = ln(3/22) = -1.992430, IV part (0.125 - 0.916667) * -1.992430 = 1.577341
# IV = 1.493133 + 1.577341 = 3.070474
TENURE_EDGES = [1.0, 5.5, 10.0]
TENURE_WOE = {"(0.999, 5.5]": math.log(6), "(5.5, 10.0]": math.log(3 / 22)}
TENURE_IV = 3.070474

# tenure_months with the owner's edges 0, 3 and 10: tenures 0-3 (rows 0, 1, 2: 3 positive, 0 other), and
# tenures above 3 (1 positive, 6 other).
# - (-0.001, 3.0]: half-row rule, shares 3.5/4 = 0.875 and 0.5/6 = 0.083333, WoE ln(10.5) = 2.351375
# - (3.0, 10.0]:   shares 1/4 and 6/6, WoE ln(0.25) = -1.386294
OWNER_EDGES = [0, 3, 10]
OWNER_EDGES_WOE = {"(-0.001, 3.0]": math.log(10.5), "(3.0, 10.0]": math.log(0.25)}

# Rows the training rows never saw: weekly is not a top level, so it is (other), and so is the missing
# contract_type, since the training rows had no (missing) level. A tenure below the first edge goes to the
# first bucket and one above the last edge to the last; a missing tenure is a level tenure_months never had,
# with no (other) to fall back on, so its WoE is 0.
OTHER_ROWS = {
    "contract_type": ["weekly", None, "monthly"],
    "tenure_months": [0, 50, None],
}
OTHER_ROWS_WOE = {
    "contract_type": [math.log(0.3), math.log(0.3), math.log(4.5)],
    "tenure_months": [math.log(6), math.log(3 / 22), 0.0],
}

# One row's score, the first training row: monthly, tenure 1.
# - WoE model: log odds ln(2/3) + ln(4.5) + ln(6) = ln(2/3 * 4.5 * 6) = ln(18), so the chance of the positive
#   class is 18 / (1 + 18) = 18/19 = 0.947368.
# - IV model: the total IV is 1.401824 + 3.070474 = 4.472298, so the weights are contract_type's share
#   1.401824 / 4.472298 = 0.313446 and tenure_months' share 3.070474 / 4.472298 = 0.686554. The score is
#   ln(2/3) + 0.313446 * 1.504077 + 0.686554 * 1.791759 = -0.405465 + 0.471447 + 1.230140 = 1.296122, and the
#   chance of the positive class is 1 / (1 + e^-1.296122) = 0.785182.
WOE_MODEL_SCORE = 18 / 19
IV_MODEL_SCORE = 0.785182
