"""The LightGBM algorithm: fit a LightGBM classifier on the training rows, and predict with it.

``boosting_type: gbdt`` among the hyperparameters, LightGBM's default, is
gradient boosting, and ``boosting_type: rf`` is random forest.
"""

import lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV

# LightGBM's boosting type for gradient boosting, its default when the hyperparameters give no boosting_type.
GRADIENT_BOOSTING = "gbdt"
# LightGBM's boosting type for a random forest.
RANDOM_FOREST = "rf"
# The most test rows the SHAP values are worked out on: more are sampled down to this many, as they take time.
SHAP_ROWS = 10_000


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


def predict(model: LGBMClassifier | CalibratedClassifierCV, x: pd.DataFrame) -> np.ndarray:
    """The model's predicted chance of the positive class for each row of ``x``.

    ``model`` is the fitted LightGBM model, or with ``calibrate`` on the
    calibrated model around it, whose chances are the calibrated ones.
    """
    return model.predict_proba(x)[:, 1]


def lightgbm_importance_table(model: LGBMClassifier, x: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return LightGBM's built-in importance: a row per column the model was given, the largest gain first.

    ``gain`` is the total gain of the feature's splits and ``splits`` how
    many splits use it, both from fitting on the training rows; with early
    stopping, of the trees the model kept. ``mean_abs_shap`` is the mean
    absolute SHAP value (``lightgbm_shap_values``) of the rows of ``x``, the
    test rows, or of ``SHAP_ROWS`` of them drawn with ``seed`` when there
    are more, so the same rows and seed give the same table.
    """
    if len(x) > SHAP_ROWS:
        x = x.sample(n=SHAP_ROWS, random_state=seed)
    shap_values = lightgbm_shap_values(model, x).drop(columns="expected_value")
    table = pd.DataFrame(
        {
            "feature": list(x.columns),
            "gain": model.booster_.feature_importance(importance_type="gain"),
            "splits": model.booster_.feature_importance(importance_type="split"),
            "mean_abs_shap": shap_values.abs().mean().to_numpy(),
        }
    )
    return table.sort_values("gain", ascending=False, kind="stable").reset_index(drop=True)


def lightgbm_shap_values(model: LGBMClassifier, x: pd.DataFrame) -> pd.DataFrame:
    """Return LightGBM's own SHAP values of each row of ``x``: a column per feature, then ``expected_value``.

    They are LightGBM's built-in feature contributions (``pred_contrib``),
    on the log odds of the positive class, so a row's contributions and the
    expected value add up to the log odds of its prediction. A random
    forest's prediction is the mean of its trees, while LightGBM adds their
    contributions, so for a random forest (``boosting_type: rf``) each is
    divided by the number of trees. The rows keep the index of ``x``.
    """
    contributions = model.predict(x, pred_contrib=True)
    if model.boosting_type == RANDOM_FOREST:
        contributions = contributions / model.booster_.num_trees()
    return pd.DataFrame(contributions, index=x.index, columns=[*x.columns, "expected_value"])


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
