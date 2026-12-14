"""Settings files: read a yaml file into a plain dict, and check an experiment's settings against the known settings."""

from pathlib import Path

import yaml

from .evaluation import METRICS

# The experiment settings known so far, each with whether it must be given.
EXPERIMENT_SETTINGS = {
    "table": True,
    "target": True,
    "key": True,
    "features": True,
    "seed": True,
    "split": True,
    "algorithm": True,
    "treatment": True,
    "treatment_settings": False,
    "hyperparameters": True,
    "main_metric": True,
}

# The settings of the split section, each with whether it must be given. Without by, the split hashes the key.
SPLIT_SETTINGS = {
    "method": True,
    "seed": True,
    "by": False,
    "test_rate": True,
    "validation_rate": True,
}

# The settings of each treatment step that takes any, under the step's name in treatment_settings, each with whether
# it must be given. A step's settings may be given when the treatment does not list the step, as a base file may.
TREATMENT_SETTINGS = {
    "one_hot": {"top_n": False},
}

# The values some settings may take, so far; main_metric takes one of the metrics table's METRICS.
ALGORITHMS = ["lightgbm", "logistic"]
TREATMENT_STEPS = ["categories", "impute", "scale", "one_hot"]
SPLIT_METHODS = ["random"]

# LightGBM's names for its seed, which the hyperparameters may not give: the seed setting gives it.
SEED_HYPERPARAMETERS = ["random_state", "seed", "random_seed"]


def read_settings(path: str | Path) -> dict:
    """Read the settings file at ``path`` and return its settings as a plain dict, unchecked.

    The file is yaml, read with PyYAML's safe loader. A file that does not
    hold a mapping of settings, an empty file among them, raises a
    TypeError naming the file.
    """
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise TypeError(f"Settings file {path} must hold a mapping of settings.")
    return settings


def check_experiment_settings(settings: dict) -> None:
    """Check an experiment's resolved settings and return nothing; raise an error at the first fault.

    The error is one line that names the setting: a ValueError for an
    unknown setting, a missing setting or a value the setting does not
    allow, and a TypeError for a value of the wrong type. A split
    setting is named with its section, as in ``'split.seed'``, and a treatment
    step's setting with its step, as in ``'treatment_settings.one_hot.top_n'``. Every
    setting is listed, with the values it allows, on the settings page of
    the pipeline docs.
    """
    _check_names(settings, EXPERIMENT_SETTINGS, "")
    split = settings["split"]
    _check_mapping(split, "split")
    _check_names(split, SPLIT_SETTINGS, "split.")
    _check_one_of(settings["algorithm"], ALGORITHMS, "algorithm")
    _check_one_of(settings["main_metric"], METRICS, "main_metric")
    _check_one_of(split["method"], SPLIT_METHODS, "split.method")
    _check_features(settings["features"])
    _check_treatment(settings["treatment"])
    if "treatment_settings" in settings:
        _check_treatment_settings(settings["treatment_settings"])
    _check_whole_number(settings["seed"], "seed")
    _check_whole_number(split["seed"], "split.seed")
    _check_rate(split["test_rate"], "split.test_rate")
    _check_rate(split["validation_rate"], "split.validation_rate")
    _check_hyperparameters(settings["hyperparameters"])


def _check_names(settings: dict, known: dict, prefix: str) -> None:
    """Raise a ValueError naming the first setting that is not in known, then the first required one that is missing.

    known maps each setting's name to whether it must be given, and prefix
    starts each name in the message, such as ``"split."``.
    """
    for name in settings:
        if name not in known:
            raise ValueError(f"Unknown experiment setting {prefix + name!r}.")
    for name, required in known.items():
        if required and name not in settings:
            raise ValueError(f"Missing experiment setting {prefix + name!r}.")


def _check_mapping(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is a mapping."""
    if not isinstance(value, dict):
        raise TypeError(f"Setting {name!r} must be a mapping, not {value!r}.")


def _check_one_of(value, allowed: list[str], name: str) -> None:
    """Raise a ValueError naming the setting unless its value is one of allowed."""
    if value not in allowed:
        raise ValueError(f"Setting {name!r} must be one of {', '.join(map(repr, allowed))}, not {value!r}.")


def _check_features(features) -> None:
    """Raise a TypeError unless features is a list of column names, and a ValueError when it is empty."""
    if not isinstance(features, list) or not all(isinstance(name, str) for name in features):
        raise TypeError(f"Setting 'features' must be a list of column names, not {features!r}.")
    if not features:
        raise ValueError("Setting 'features' must list one or more column names, not none.")


def _check_treatment(steps) -> None:
    """Raise a TypeError unless steps is a list, and a ValueError naming its first step that is not known."""
    if not isinstance(steps, list):
        raise TypeError(f"Setting 'treatment' must be a list, not {steps!r}.")
    for step in steps:
        if step not in TREATMENT_STEPS:
            raise ValueError(
                f"Setting 'treatment' must list only {', '.join(map(repr, TREATMENT_STEPS))}, not {step!r}."
            )


def _check_treatment_settings(treatment_settings) -> None:
    """Raise an error naming the first setting of treatment_settings that TREATMENT_SETTINGS does not know or allow.

    treatment_settings maps a treatment step's name to the step's own
    settings, such as ``{"one_hot": {"top_n": 5}}``.
    """
    _check_mapping(treatment_settings, "treatment_settings")
    _check_names(treatment_settings, {step: False for step in TREATMENT_SETTINGS}, "treatment_settings.")
    for step, step_settings in treatment_settings.items():
        _check_mapping(step_settings, f"treatment_settings.{step}")
        _check_names(step_settings, TREATMENT_SETTINGS[step], f"treatment_settings.{step}.")
    top_n = treatment_settings.get("one_hot", {}).get("top_n", 1)
    _check_whole_number(top_n, "treatment_settings.one_hot.top_n")
    if top_n < 1:
        raise ValueError(f"Setting 'treatment_settings.one_hot.top_n' must be 1 or more, not {top_n!r}.")


def _check_whole_number(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is an integer (True and False are not)."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"Setting {name!r} must be a whole number, not {value!r}.")


def _check_rate(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is a number, and a ValueError unless it is above 0 and below 1."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"Setting {name!r} must be a number, not {value!r}.")
    if not 0 < value < 1:
        raise ValueError(f"Setting {name!r} must be above 0 and below 1, not {value!r}.")


def _check_hyperparameters(hyperparameters) -> None:
    """Raise a ValueError unless hyperparameters is a mapping that gives no seed of its own."""
    _check_mapping(hyperparameters, "hyperparameters")
    for name in SEED_HYPERPARAMETERS:
        if name in hyperparameters:
            raise ValueError(f"Hyperparameter {name!r} must not be given: the seed comes from the setting 'seed'.")
