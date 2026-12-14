"""Algorithms: fit and predict with the algorithm an experiment's settings name, picked by name.

Each algorithm is a small module of its own, with a ``fit`` and a
``predict`` function.
"""

import numpy as np
import pandas as pd

from . import lightgbm_model


def fit_model(
    algorithm: str,
    x: pd.DataFrame,
    y: pd.Series,
    hyperparameters: dict,
    seed: int,
    monotonic: dict | None = None,
    early_stopping_rounds: int | None = None,
    x_validation: pd.DataFrame | None = None,
    y_validation: pd.Series | None = None,
):
    """Fit the algorithm named on the features ``x`` and the 0/1 target ``y``, and return the fitted model.

    Only ``lightgbm`` uses the monotonic directions, the early stopping
    rounds and the validation rows (``x_validation`` and ``y_validation``),
    which early stopping scores; every other algorithm leaves them unused.
    An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.fit(
            x, y, hyperparameters, seed, monotonic, early_stopping_rounds, x_validation, y_validation
        )
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def predict(algorithm: str, model, x: pd.DataFrame) -> np.ndarray:
    """The fitted model's predicted chance of the positive class for each row of ``x``.

    An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.predict(model, x)
    raise ValueError(f"Unknown algorithm {algorithm!r}.")
