"""The LightGBM algorithm: fit a LightGBM classifier on the training rows, and predict with it.

``boosting_type: gbdt`` among the hyperparameters, LightGBM's default, is
gradient boosting, and ``boosting_type: rf`` is random forest.
"""

import lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

# LightGBM's boosting type for gradient boosting, its default when the hyperparameters give no boosting_type.
GRADIENT_BOOSTING = "gbdt"


def fit(
    x: pd.DataFrame,
    y: pd.Series,
    hyperparameters: dict,
    seed: int,
    monotonic: dict | None = None,
    early_stopping_rounds: int | None = None,
    x_validation: pd.DataFrame | None = None,
    y_validation: pd.Series | None = None,
) -> LGBMClassifier:
    """Fit and return a LightGBM classifier on the features ``x`` and the 0/1 target ``y``.

    The ``hyperparameters`` settings are handed to ``LGBMClassifier``
    unchanged, so they read against LightGBM's own documentation; the
    pipeline adds only ``random_state=seed``, the monotonic directions and
    early stopping. LightGBM gives the same model for the same data and
    seed only with ``n_jobs: 1`` and ``deterministic: true`` among the
    hyperparameters.

    ``monotonic`` maps a feature to the direction, 1 or -1, its predictions
    must move in as it rises, other features held fixed; LightGBM enforces
    it as ``monotone_constraints``. A feature in it that is not a numeric
    column of ``x`` raises a ValueError, as LightGBM can hold only a number
    to a direction.

    With ``early_stopping_rounds`` and gradient boosting (see
    ``uses_early_stopping``), fitting stops once the score of the
    validation rows, ``x_validation`` and ``y_validation``, has not
    improved for that many trees, and the model keeps only the trees up to
    its best score. The score is LightGBM's metric: log loss, unless the
    hyperparameters name another ``metric``. A random forest is fitted with
    every tree.
    """
    monotonic = monotonic or {}
    _check_monotonic_features(x, monotonic)
    constraints = {"monotone_constraints": [monotonic.get(name, 0) for name in x.columns]} if monotonic else {}
    model = LGBMClassifier(**hyperparameters, random_state=seed, **constraints)
    if early_stopping_rounds is None or not uses_early_stopping(hyperparameters):
        model.fit(x, y)
    else:
        stop = lightgbm.early_stopping(early_stopping_rounds, verbose=False)
        model.fit(x, y, eval_X=x_validation, eval_y=y_validation, callbacks=[stop])
    return model


def predict(model: LGBMClassifier, x: pd.DataFrame) -> np.ndarray:
    """The model's predicted chance of the positive class for each row of ``x``."""
    return model.predict_proba(x)[:, 1]


def uses_early_stopping(hyperparameters: dict) -> bool:
    """Whether early stopping applies to the hyperparameters: only to gradient boosting, ``boosting_type`` gbdt.

    ``gbdt`` is LightGBM's default, so hyperparameters without a
    ``boosting_type`` are gradient boosting too. Early stopping does not
    apply to a random forest (``rf``), whose trees do not build on each
    other, nor to any other boosting type.
    """
    return _boosting_type(hyperparameters) == GRADIENT_BOOSTING


def fit_lines(
    model: LGBMClassifier, hyperparameters: dict, monotonic: dict | None, early_stopping_rounds: int | None
) -> list[str]:
    """The log lines on what a LightGBM fit used: the monotonic directions, and early stopping or why it was not used.

    ``monotonic`` and ``early_stopping_rounds`` are the settings as given,
    None when not. Early stopping is used only for gradient boosting (see
    ``uses_early_stopping``), so with another boosting type the line says
    every tree was fitted.
    """
    lines = []
    if monotonic is not None:
        directions = ", ".join(f"{name} {direction}" for name, direction in monotonic.items())
        lines.append(f"Monotonic directions enforced by LightGBM: {directions or 'none'}.")
    if early_stopping_rounds is not None:
        if uses_early_stopping(hyperparameters):
            lines.append(_early_stopping_line(model, early_stopping_rounds))
        else:
            lines.append(
                "The setting 'early_stopping_rounds' was not used: early stopping is for gradient boosting "
                f"(boosting_type gbdt), not boosting_type {_boosting_type(hyperparameters)!r}; every tree was fitted."
            )
    return lines


def _boosting_type(hyperparameters: dict) -> str:
    """The boosting type the hyperparameters give, LightGBM's default gradient boosting when they give none."""
    return hyperparameters.get("boosting_type", GRADIENT_BOOSTING)


def _early_stopping_line(model: LGBMClassifier, early_stopping_rounds: int) -> str:
    """The log line that gives the number of trees a model fitted with early stopping kept, and the score it stopped on."""
    metric = next(iter(model.best_score_["valid_0"]))
    return (
        f"Early stopping kept {model.booster_.num_trees():,} trees of at most {model.n_estimators:,}: the best "
        f"{metric} of the validation rows, with early_stopping_rounds {early_stopping_rounds}."
    )


def _check_monotonic_features(x: pd.DataFrame, monotonic: dict) -> None:
    """Raise a ValueError naming the first feature of monotonic that is not a numeric column of x."""
    for name in monotonic:
        if name not in x.columns or not pd.api.types.is_numeric_dtype(x[name]) or pd.api.types.is_bool_dtype(x[name]):
            raise ValueError(
                f"Feature {name!r} of the setting 'monotonic' must be numeric: LightGBM holds only a number to a direction."
            )
