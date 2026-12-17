"""The logistic regression algorithm: fit scikit-learn's logistic regression on the training rows, and predict with it."""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from ..eda.pandas_eda._helpers import _numeric_columns

# The coefficients table's name for the intercept, in its feature column.
INTERCEPT = "(intercept)"


def check_features(x: pd.DataFrame) -> None:
    """Raise a ValueError, in one line, unless every feature of the treated rows ``x`` is numeric with no missing value.

    The rows are every row set's, after the treatment steps. A feature that
    is not an integer or float column (a string, category or boolean one)
    names the ``one_hot`` step; a missing value names the ``impute`` step.
    """
    numeric = _numeric_columns(x)
    for name in x.columns:
        if name not in numeric:
            raise ValueError(
                f"Logistic regression needs every feature numeric after the treatment steps, but {name!r} is not: "
                "list one_hot in the treatment."
            )
    for name in x.columns:
        n_missing = int(x[name].isna().sum())
        if n_missing > 0:
            raise ValueError(
                f"Logistic regression cannot use missing values, but {name!r} has {n_missing:,} after the treatment "
                "steps: list impute in the treatment."
            )


def fit(x: pd.DataFrame, y: pd.Series, hyperparameters: dict, seed: int) -> LogisticRegression:
    """Fit and return scikit-learn's logistic regression on the features ``x`` and the 0/1 target ``y``.

    The ``hyperparameters`` settings are handed to ``LogisticRegression``
    unchanged, so they read against scikit-learn's own documentation; the
    pipeline adds only ``random_state=seed``.
    """
    model = LogisticRegression(**hyperparameters, random_state=seed)
    model.fit(x, y)
    return model


def predict(model: LogisticRegression | CalibratedClassifierCV, x: pd.DataFrame) -> np.ndarray:
    """The model's predicted chance of the positive class for each row of ``x``.

    ``model`` is the fitted logistic regression, or with ``calibrate`` on
    the calibrated model around it, whose chances are the calibrated ones.
    """
    return model.predict_proba(x)[:, 1]


def coefficients(model: LogisticRegression) -> pd.DataFrame:
    """Return the fitted model's coefficients as a table: the intercept first, then one row per feature, in order.

    The columns are ``feature`` (``(intercept)`` for the intercept) and
    ``coefficient``, on the log odds of the positive class. A coefficient
    is the change in the log odds for one more of the feature as the model
    was given it: one standard deviation of the training rows for a
    feature the ``scale`` step standardised, and the step from 0 to 1 for a
    ``one_hot`` column.
    """
    return pd.DataFrame(
        {
            "feature": [INTERCEPT, *model.feature_names_in_],
            "coefficient": [float(model.intercept_[0]), *model.coef_[0].tolist()],
        }
    )
