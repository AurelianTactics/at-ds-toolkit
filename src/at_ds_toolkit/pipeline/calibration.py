"""Calibration: fitted on a model's predictions for the validation rows, then applied to any predictions of the model."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

# The calibration methods, which the calibration_method setting may name.
CALIBRATION_METHODS = ["sigmoid", "isotonic"]

# How near to 0 and 1 a prediction is moved before its log odds are taken, so a prediction of 0 or 1 has finite log odds.
EDGE = 1e-15


def fit_calibration(predictions: pd.Series, target: pd.Series, method: str) -> dict:
    """Fit a calibration of the predictions against the 0/1 target by ``method``, and return it as a plain dict.

    ``predictions`` are a model's predicted chances of the positive class
    for some rows, the validation rows in an experiment, and ``target``
    those rows' classes; they are matched by place. The dict holds only
    numbers and text, so it is written as JSON and read back as it was:

    - ``sigmoid``: ``{"method": "sigmoid", "slope": ..., "intercept": ...}``.
      A logistic regression with no penalty on the log odds of the
      predictions, so a calibrated chance is
      ``1 / (1 + exp(-(slope * log_odds + intercept)))``; a slope of 1 and an
      intercept of 0 change nothing. With a slope above 0, as for any model
      that ranks better than chance, it keeps the order of the predictions.
    - ``isotonic``: ``{"method": "isotonic", "predictions": [...],
      "calibrated": [...]}``. The target rates as a step line that never
      falls as the prediction rises (scikit-learn's ``IsotonicRegression``):
      where the target rate would fall, the rows are pooled into their mean.
      The two lists are the step line's corners, in the order of the
      predictions. Predictions on one step get the same chance, so ties can
      change the AUC.

    An unknown method raises a ValueError.
    """
    predictions, target = np.asarray(predictions, dtype=float), np.asarray(target)
    if method == "sigmoid":
        model = LogisticRegression(C=np.inf, tol=1e-10).fit(_log_odds(predictions).reshape(-1, 1), target)
        return {"method": "sigmoid", "slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip").fit(predictions, target)
        return {
            "method": "isotonic",
            "predictions": model.X_thresholds_.tolist(),
            "calibrated": model.y_thresholds_.tolist(),
        }
    raise ValueError(f"Calibration method {method!r} must be 'sigmoid' or 'isotonic'.")


def apply_calibration(predictions: pd.Series, calibration: dict) -> np.ndarray:
    """Return the calibrated chance of the positive class for each of a model's predictions, in their order.

    ``calibration`` is a fitted calibration, as ``fit_calibration`` returns
    it or as it reads back from a record's ``calibration.json``. With
    ``isotonic``, a prediction between two corners of the step line is read
    off the straight line between them, and one below the first corner or
    above the last takes that corner's chance.
    """
    predictions = np.asarray(predictions, dtype=float)
    if calibration["method"] == "sigmoid":
        score = calibration["slope"] * _log_odds(predictions) + calibration["intercept"]
        return 1 / (1 + np.exp(-score))
    return np.interp(predictions, calibration["predictions"], calibration["calibrated"])


def _log_odds(predictions: np.ndarray) -> np.ndarray:
    """The log odds of each prediction, ln(p / (1 - p)), with predictions first moved EDGE away from 0 and 1."""
    clipped = np.clip(predictions, EDGE, 1 - EDGE)
    return np.log(clipped / (1 - clipped))
