"""Hand-built validation rows for calibration, with each method's fit worked out by hand."""

import math

# Sigmoid: 8 validation rows with two predictions. 4 rows are predicted 0.5 (log odds 0) and 1 of them is positive;
# 4 are predicted 0.8 (log odds ln 4) and 3 of them are positive. With two distinct predictions, the sigmoid on the
# log odds fits both target rates exactly:
# - at log odds 0, the calibrated chance 1 / 4: intercept = ln(1/4 / 3/4) = -ln 3;
# - at log odds ln 4, the calibrated chance 3 / 4: slope * ln 4 - ln 3 = ln 3, so slope = 2 ln 3 / ln 4 = ln 3 / ln 2.
SIGMOID_PREDICTIONS = [0.5, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8, 0.8]
SIGMOID_TARGET = [1, 0, 0, 0, 1, 1, 1, 0]
SIGMOID_SLOPE = math.log(3) / math.log(2)
SIGMOID_INTERCEPT = -math.log(3)
# A prediction of 0.2 has log odds -ln 4 = -2 ln 2: slope * -2 ln 2 - ln 3 = -3 ln 3, so the chance 1 / (1 + 27).
SIGMOID_NEW = {0.5: 1 / 4, 0.8: 3 / 4, 0.2: 1 / 28}

# Isotonic: 4 validation rows, predicted 0.1, 0.2, 0.3, 0.4, with targets 0, 1, 0, 1. The target rates must not fall
# as the prediction rises, so the 1 at 0.2 and the 0 at 0.3 are pooled into their mean, 0.5: the steps are 0, 0.5,
# 0.5, 1. A prediction between two steps is read off the straight line between them, and one beyond the first or the
# last step takes that step's value.
ISOTONIC_PREDICTIONS = [0.1, 0.2, 0.3, 0.4]
ISOTONIC_TARGET = [0, 1, 0, 1]
ISOTONIC_STEPS = {"predictions": [0.1, 0.2, 0.3, 0.4], "calibrated": [0.0, 0.5, 0.5, 1.0]}
# 0.25 lies between the steps 0.5 and 0.5; 0.35 halfway between 0.5 and 1; 0.05 below the first; 0.9 above the last.
ISOTONIC_NEW = {0.25: 0.5, 0.35: 0.75, 0.05: 0.0, 0.9: 1.0}
