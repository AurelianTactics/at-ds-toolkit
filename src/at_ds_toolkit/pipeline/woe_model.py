"""The WoE model: a row's score is the log odds of the baseline plus the sum of its WoE over the features.

Nothing is fitted beyond the woe step's tables, so a score can be checked by
hand. The model treats the features as independent, so when features are
correlated their evidence is counted more than once and the chances are too
extreme.
"""

import math

import numpy as np
import pandas as pd


def fit(x: pd.DataFrame, y: pd.Series, woe_learned: dict) -> dict:
    """Return the WoE model of the training rows: the baseline and each feature's WoE table, with a weight of 1.

    ``x`` holds the training rows' features as the woe step left them, ``y``
    their 0/1 target and ``woe_learned`` the woe step's learned values.
    Returns a plain dict, written as the record's readable ``model.json``:
    ``{"baseline": ..., "log_odds": ..., "features": {feature: {"weight":
    1.0, "iv": ..., "woe": {level: WoE}}}}``. The baseline is the target rate
    of the training rows, and its log odds ln(baseline / (1 - baseline)).
    """
    return model_tables(y, woe_learned, {name: 1.0 for name in x.columns})


def predict(model: dict, x: pd.DataFrame) -> np.ndarray:
    """The model's chance of the positive class for each row of ``x``, whose features the woe step has treated.

    A row's score is the log odds of the baseline plus the sum, over the
    features, of the feature's weight times the row's WoE. WoE above 0
    leans towards the positive class, so the score is the log odds of the
    positive class, turned into a chance by 1 / (1 + e^-score).
    """
    score = pd.Series(model["log_odds"], index=x.index)
    for name, feature in model["features"].items():
        score = score + feature["weight"] * x[name]
    return (1 / (1 + np.exp(-score))).to_numpy()


def model_tables(y: pd.Series, woe_learned: dict, weights: dict) -> dict:
    """The WoE model's tables, as ``fit`` returns them, with each feature's WoE multiplied by its weight in ``weights``.

    The IV model is the WoE model with other weights, so it builds its tables here too.
    """
    baseline = float(y.mean())
    features = {
        name: {"weight": weight, "iv": woe_learned[name]["iv"], "woe": woe_learned[name]["woe"]}
        for name, weight in weights.items()
    }
    return {"baseline": baseline, "log_odds": math.log(baseline / (1 - baseline)), "features": features}
