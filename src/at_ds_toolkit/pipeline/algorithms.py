"""Algorithms: fit and predict with the algorithm an experiment's settings name, picked by name.

Each algorithm is a small module of its own, with a ``fit`` and a
``predict`` function.
"""

import numpy as np
import pandas as pd

from . import iv_model, lightgbm_model, woe_model


def fit_model(
    algorithm: str, x: pd.DataFrame, y: pd.Series, hyperparameters: dict, seed: int, learned_steps: list[dict]
):
    """Fit the algorithm named on the features ``x`` and the 0/1 target ``y``, and return the fitted model.

    ``learned_steps`` are the treatment steps' learned values, as
    ``learn_treatment`` returns them: the WoE model and the IV model are
    built from the woe step's. An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.fit(x, y, hyperparameters, seed)
    if algorithm == "woe":
        return woe_model.fit(x, y, _woe_learned(learned_steps))
    if algorithm == "iv":
        return iv_model.fit(x, y, _woe_learned(learned_steps))
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def predict(algorithm: str, model, x: pd.DataFrame) -> np.ndarray:
    """The fitted model's predicted chance of the positive class for each row of ``x``.

    An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.predict(model, x)
    if algorithm == "woe":
        return woe_model.predict(model, x)
    if algorithm == "iv":
        return iv_model.predict(model, x)
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def _woe_learned(learned_steps: list[dict]) -> dict:
    """The learned values of the woe step among the learned treatment steps; the settings check makes sure there is one."""
    return next(learned_step["learned"] for learned_step in learned_steps if learned_step["step"] == "woe")
