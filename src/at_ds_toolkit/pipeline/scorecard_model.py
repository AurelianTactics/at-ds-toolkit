"""The scorecard: a logistic regression on WoE, written out as points for each level of each feature.

The model is scikit-learn's logistic regression, fitted on the features as
the woe step left them, so it is fitted and predicts as ``logistic_model``
does. The points table is the same model read as a table: the points of a
row's levels add up to its score, the logistic regression's log odds scaled
by three settings. The odds are those of the other class against the positive
class, so more points mean the positive class is less likely.
"""

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..eda.pandas_eda._helpers import MISSING, OTHER
from . import logistic_model
from .treatment import level_woe


def fit(x: pd.DataFrame, y: pd.Series, hyperparameters: dict, seed: int) -> LogisticRegression:
    """Fit and return the scorecard's logistic regression on the WoE features ``x`` and the 0/1 target ``y``.

    The ``hyperparameters`` settings are handed to ``LogisticRegression``
    unchanged, and the pipeline adds only ``random_state=seed``, as
    ``logistic_model.fit`` does.
    """
    return logistic_model.fit(x, y, hyperparameters, seed)


def predict(model: LogisticRegression, x: pd.DataFrame) -> np.ndarray:
    """The scorecard's predicted chance of the positive class for each row of the WoE features ``x``."""
    return logistic_model.predict(model, x)


def points(coefficients: pd.DataFrame, woe_learned: dict, scaling: dict) -> pd.DataFrame:
    """Return the points table: a row for each level of each feature, with its WoE and its points.

    ``coefficients`` is the logistic regression's coefficients table, as
    ``logistic_model.coefficients`` returns it, ``woe_learned`` the woe
    step's learned values and ``scaling`` the ``scorecard`` settings:
    ``base_points``, ``base_odds`` and ``points_to_double_odds``.

    A row's score is offset + factor * ln(odds), where the odds are those of
    the other class against the positive class, factor is the points to
    double the odds over ln(2) and offset is the base points less factor *
    ln(base odds). So a row at the base odds scores the base points, and
    doubling its odds adds the points to double the odds. The log odds of
    the other class are minus the logistic regression's, so a level's points
    are the score's base, offset - factor * intercept, shared evenly over the
    features, less factor * the feature's coefficient * the level's WoE. The
    points of a row's levels add up to its score; they are not rounded.

    The columns are ``feature``, ``level`` (as text) and ``woe``, the WoE the
    woe step gives the level's rows, and ``points``, in the features' order
    and each feature's levels in their learned order. Each level's WoE is
    the one the woe step gives its rows (``treatment.level_woe``), so a level
    with no WoE (an empty bucket) gets the WoE of ``(other)``, or 0 when the
    feature has no ``(other)``. A feature whose training rows had no
    ``(other)`` level, or no ``(missing)`` level, gets a row for it, last,
    with the WoE the woe step gives a level the training rows never had:
    every row's levels, a missing value among them, have their points.
    """
    by_feature = coefficients.set_index("feature")["coefficient"]
    intercept = by_feature.pop(logistic_model.INTERCEPT)
    factor = scaling["points_to_double_odds"] / math.log(2)
    offset = scaling["base_points"] - factor * math.log(scaling["base_odds"])
    share = (offset - factor * intercept) / len(by_feature)
    rows = []
    for name, coefficient in by_feature.items():
        woe = woe_learned[name]["woe"]
        levels = [*woe, *[label for label in [OTHER, MISSING] if label not in woe]]
        for level in levels:
            value = level_woe(woe, level)
            rows.append({"feature": name, "level": level, "woe": value, "points": share - factor * coefficient * value})
    return pd.DataFrame(rows, columns=["feature", "level", "woe", "points"])
