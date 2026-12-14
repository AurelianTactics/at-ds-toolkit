"""Hand-built WoE tables and coefficients for the scorecard's points, with the points worked out by hand.

The points scale the log odds of the other class against the positive class:
a row's score is offset + factor * ln(odds), with factor = points to double
the odds / ln(2) and offset = base points - factor * ln(base odds). The log
odds of the other class are minus those of the positive class, -(intercept +
the sum of coefficient * WoE), so a level's points are the score's base,
offset - factor * intercept, shared evenly over the features, less factor *
coefficient * WoE.
"""

# 500 points at odds of 1 (one row of the other class for each of the positive class), 20 points to double the odds.
SCALING = {"base_points": 500, "base_odds": 1, "points_to_double_odds": 20}

# Two features' learned WoE, as the woe step learns them. tenure's middle bucket had no training rows, so it has no WoE,
# and tenure has no (other) level.
WOE_LEARNED = {
    "plan": {
        "levels": {"rule": "categorical", "top": ["a", "b"]},
        "woe": {"a": 0.5, "b": -0.5, "(other)": 0.2},
        "iv": 0.3,
    },
    "tenure": {
        "levels": {"rule": "buckets", "edges": [0.0, 12.0, 24.0, 72.0]},
        "woe": {"(-0.001, 12.0]": 1.0, "(12.0, 24.0]": None, "(24.0, 72.0]": -1.0},
        "iv": 0.9,
    },
}

# The coefficients table of a logistic regression fitted on those two WoE columns.
COEFFICIENTS = {"feature": ["(intercept)", "plan", "tenure"], "coefficient": [-0.4, 1.0, 0.5]}

# factor = 20 / ln(2) = 28.853901, offset = 500 - 28.853901 * ln(1) = 500.
# The score's base is 500 - 28.853901 * -0.4 = 511.541560, shared over 2 features: 255.770780 each.
# - plan a:        255.770780 - 28.853901 * 1.0 * 0.5  = 241.343830
# - plan b:        255.770780 - 28.853901 * 1.0 * -0.5 = 270.197731
# - plan (other):  255.770780 - 28.853901 * 1.0 * 0.2  = 250.000000
# - tenure (-0.001, 12.0]: 255.770780 - 28.853901 * 0.5 * 1.0  = 241.343830
# - tenure (12.0, 24.0]:  no WoE and no (other) to fall back on, so WoE 0, as the woe step gives it: 255.770780
# - tenure (24.0, 72.0]:  255.770780 - 28.853901 * 0.5 * -1.0 = 270.197731
# - tenure (other): a level the training rows never had gets WoE 0 too: 255.770780
# - plan (missing): the training rows had no missing plan, so a missing plan gets the WoE of (other), 0.2: 250.000000
# - tenure (missing): no missing tenure and no (other) either, so WoE 0: 255.770780
# A row of plan a and tenure (-0.001, 12.0] has log odds of the positive class -0.4 + 0.5 + 0.5 = 0.6, so its score is
# 500 + 28.853901 * -0.6 = 482.687660 = 241.343830 + 241.343830.
POINTS = {
    "feature": ["plan"] * 4 + ["tenure"] * 5,
    "level": [
        "a",
        "b",
        "(other)",
        "(missing)",
        "(-0.001, 12.0]",
        "(12.0, 24.0]",
        "(24.0, 72.0]",
        "(other)",
        "(missing)",
    ],
    "woe": [0.5, -0.5, 0.2, 0.2, 1.0, 0.0, -1.0, 0.0, 0.0],
    "points": [241.343830, 270.197731, 250.0, 250.0, 241.343830, 255.770780, 270.197731, 255.770780, 255.770780],
}

# The levels of the ten training rows of data.pipeline_woe, learned with two top levels and two buckets: contract_type
# monthly, yearly or (other) (two_year), and tenure_months up to 5.5 or above it.
TRAINING_LEVELS = {
    "contract_type": ["monthly"] * 4 + ["yearly"] * 4 + ["(other)"] * 2,
    "tenure_months": [
        "(0.999, 5.5]",
        "(0.999, 5.5]",
        "(0.999, 5.5]",
        "(5.5, 10.0]",
        "(0.999, 5.5]",
        "(5.5, 10.0]",
        "(5.5, 10.0]",
        "(5.5, 10.0]",
        "(0.999, 5.5]",
        "(5.5, 10.0]",
    ],
}
