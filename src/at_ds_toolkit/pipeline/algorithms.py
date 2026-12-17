"""Algorithms: fit and predict with the algorithm an experiment's settings name, picked by name.

Each algorithm is a small module of its own, with a ``fit`` and a
``predict`` function.
"""

import numpy as np
import pandas as pd

from . import iv_model, lightgbm_model, logistic_model, scorecard_model, woe_model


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
    learned_steps: list[dict] | None = None,
):
    """Fit the algorithm named on the features ``x`` and the 0/1 target ``y``, and return the fitted model.

    Only ``lightgbm`` uses the monotonic directions, the early stopping
    rounds and the validation rows (``x_validation`` and ``y_validation``),
    which early stopping scores; every other algorithm leaves them unused.
    ``learned_steps`` are the treatment steps' learned values, as
    ``learn_treatment`` returns them: the WoE model and the IV model are
    built from the woe step's. An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.fit(
            x, y, hyperparameters, seed, monotonic, early_stopping_rounds, x_validation, y_validation
        )
    if algorithm == "logistic":
        return logistic_model.fit(x, y, hyperparameters, seed)
    if algorithm == "woe":
        return woe_model.fit(x, y, _woe_learned(learned_steps))
    if algorithm == "iv":
        return iv_model.fit(x, y, _woe_learned(learned_steps))
    if algorithm == "scorecard":
        return scorecard_model.fit(x, y, hyperparameters, seed)
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def predict(algorithm: str, model, x: pd.DataFrame) -> np.ndarray:
    """The model's predicted chance of the positive class for each row of ``x``.

    ``model`` is the fitted model, or with ``calibrate`` on (LightGBM and
    logistic regression) the calibrated model around it, whose chances are
    the calibrated ones. An unknown algorithm raises a ValueError.
    """
    if algorithm == "lightgbm":
        return lightgbm_model.predict(model, x)
    if algorithm == "logistic":
        return logistic_model.predict(model, x)
    if algorithm == "woe":
        return woe_model.predict(model, x)
    if algorithm == "iv":
        return iv_model.predict(model, x)
    if algorithm == "scorecard":
        return scorecard_model.predict(model, x)
    raise ValueError(f"Unknown algorithm {algorithm!r}.")


def check_features(algorithm: str, x: pd.DataFrame) -> None:
    """Raise a ValueError, in one line, when the algorithm named cannot use the treated features ``x`` of every row.

    Logistic regression needs every feature numeric and none missing
    (``logistic_model.check_features``); the other algorithms take any features.
    """
    if algorithm == "logistic":
        logistic_model.check_features(x)


def _woe_learned(learned_steps: list[dict]) -> dict:
    """The learned values of the woe step among the learned treatment steps; the settings check makes sure there is one."""
    return next(learned_step["learned"] for learned_step in learned_steps if learned_step["step"] == "woe")
