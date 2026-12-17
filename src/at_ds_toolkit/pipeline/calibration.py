"""Calibration: scikit-learn's CalibratedClassifierCV around a fitted model, frozen, fitted on the validation rows."""

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

# The calibration methods, which the calibration_method setting may name: scikit-learn's own.
CALIBRATION_METHODS = ["sigmoid", "isotonic"]


def calibrate_model(model, x: pd.DataFrame, y: pd.Series, method: str) -> CalibratedClassifierCV:
    """Return the fitted model calibrated by ``method`` on the rows of ``x`` and their 0/1 target ``y``.

    ``model`` is a fitted LightGBM or logistic regression model, and ``x``
    the treated features of the rows it is calibrated on, the validation
    rows in an experiment. The model returned is scikit-learn's
    ``CalibratedClassifierCV`` around the model frozen by ``FrozenEstimator``,
    so the model is not fitted again, and every row given is used for the
    calibration. Its ``predict_proba`` gives the calibrated chances.

    - ``sigmoid``: Platt scaling, a logistic curve fitted on the model's
      ``decision_function`` where it has one (logistic regression: its log
      odds) and on its predicted chances otherwise (LightGBM), with the 0/1
      targets smoothed a little towards each other.
    - ``isotonic``: a step line of the target rates that never falls as the
      model's score rises: where the target rate would fall, the rows are
      pooled into their mean, so many rows share a calibrated chance.

    An unknown method raises scikit-learn's own error.
    """
    return CalibratedClassifierCV(FrozenEstimator(model), method=method).fit(x, y)


def base_model(model: CalibratedClassifierCV):
    """Return the base model of a calibrated model: the fitted model inside it, as it was before its calibration.

    ``model`` is a calibrated model, as ``calibrate_model`` returns it or as
    a calibrated experiment saves it as ``model.pkl``. The base model is
    read from the calibrated model's own ``estimator``, the
    ``FrozenEstimator`` it was built around, and then from that frozen
    estimator's own ``estimator``, the fitted model.
    """
    return model.estimator.estimator
