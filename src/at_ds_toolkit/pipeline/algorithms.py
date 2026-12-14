"""Algorithms: fit and predict with the algorithm an experiment's settings name, picked by name.

Each algorithm is a small module of its own, with a ``fit`` and a
``predict`` function.
"""

import numpy as np
import pandas as pd

from . import lightgbm_model, logistic_model


def fit_model(algorithm: str, x: pd.DataFrame, y: pd.Series, hyperparameters: dict, seed: int):
    """Fit the algorithm named on the features ``x`` and the 0/1 target ``y``, and return the fitted model.

    An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.fit(x, y, hyperparameters, seed)
    if algorithm == "logistic":
        return logistic_model.fit(x, y, hyperparameters, seed)
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def predict(algorithm: str, model, x: pd.DataFrame) -> np.ndarray:
    """The fitted model's predicted chance of the positive class for each row of ``x``.

    An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.predict(model, x)
    if algorithm == "logistic":
        return logistic_model.predict(model, x)
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def check_features(algorithm: str, x: pd.DataFrame) -> None:
    """Raise a ValueError, in one line, when the algorithm named cannot use the treated features ``x`` of every row.

    Logistic regression needs every feature numeric and none missing
    (``logistic_model.check_features``); LightGBM takes any features.
    """
    if algorithm == "logistic":
        logistic_model.check_features(x)
