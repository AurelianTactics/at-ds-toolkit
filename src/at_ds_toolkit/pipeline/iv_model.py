"""The IV model: the WoE model with each feature's WoE multiplied by that feature's share of the total IV.

Features that separate the classes better count for more. Like the WoE
model, it treats the features as independent, so when features are correlated
the chances are too extreme.
"""

import numpy as np
import pandas as pd

from . import woe_model


def fit(x: pd.DataFrame, y: pd.Series, woe_learned: dict) -> dict:
    """Return the IV model of the training rows: the baseline and each feature's WoE table, weighted by its IV share.

    The arguments and the dict returned are the WoE model's (see
    ``woe_model.fit``), but each feature's weight is its IV over the total
    IV of the features. When the total IV is 0, every WoE is 0 too, and
    every weight is 0.
    """
    total = sum(woe_learned[name]["iv"] for name in x.columns)
    weights = {name: (woe_learned[name]["iv"] / total if total > 0 else 0.0) for name in x.columns}
    return woe_model.model_tables(y, woe_learned, weights)


def predict(model: dict, x: pd.DataFrame) -> np.ndarray:
    """The model's chance of the positive class for each row of ``x``, as ``woe_model.predict`` works it out."""
    return woe_model.predict(model, x)
