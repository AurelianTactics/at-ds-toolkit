"""The LightGBM algorithm: fit a LightGBM classifier on the training rows, and predict with it."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier


def fit(x: pd.DataFrame, y: pd.Series, hyperparameters: dict, seed: int) -> LGBMClassifier:
    """Fit and return a LightGBM classifier on the features ``x`` and the 0/1 target ``y``.

    The ``hyperparameters`` settings are handed to ``LGBMClassifier``
    unchanged, so they read against LightGBM's own documentation; the
    pipeline adds only ``random_state=seed``. LightGBM gives the same model
    for the same data and seed only with ``n_jobs: 1`` and
    ``deterministic: true`` among the hyperparameters.
    """
    model = LGBMClassifier(**hyperparameters, random_state=seed)
    model.fit(x, y)
    return model


def predict(model: LGBMClassifier, x: pd.DataFrame) -> np.ndarray:
    """The model's predicted chance of the positive class for each row of ``x``."""
    return model.predict_proba(x)[:, 1]
