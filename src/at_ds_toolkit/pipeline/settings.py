"""Settings files: read a yaml file into a plain dict, and check an experiment's settings against the known settings."""

from pathlib import Path

import yaml

from .evaluation import MIN_SEGMENT_ROWS, metric_names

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
    "hyperparameters": True,
    "main_metric": True,
    "thresholds": False,
    "segments": False,
    "min_segment_rows": False,
}

# The settings of the split section, each with whether it must be given. Without by, the split hashes the key.
SPLIT_SETTINGS = {
    "method": True,
    "seed": True,
    "by": False,
    "test_rate": True,
    "validation_rate": True,
}

# The values some settings may take, so far; main_metric takes one of the metrics table's metric_names.
ALGORITHMS = ["lightgbm"]
TREATMENT_STEPS = ["categories"]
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
    setting is named with its section, as in ``'split.seed'``. Every
    setting is listed, with the values it allows, on the settings page of
    the pipeline docs.
    """
    _check_names(settings, EXPERIMENT_SETTINGS, "")
    split = settings["split"]
    _check_mapping(split, "split")
    _check_names(split, SPLIT_SETTINGS, "split.")
    _check_one_of(settings["algorithm"], ALGORITHMS, "algorithm")
    thresholds = settings.get("thresholds", [])
    _check_thresholds(thresholds)
    _check_one_of(settings["main_metric"], metric_names(thresholds), "main_metric")
    _check_segments(settings.get("segments", []))
    _check_min_segment_rows(settings.get("min_segment_rows", MIN_SEGMENT_ROWS))
    _check_one_of(split["method"], SPLIT_METHODS, "split.method")
    _check_features(settings["features"])
    _check_treatment(settings["treatment"])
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


def _check_thresholds(thresholds) -> None:
    """Raise a TypeError unless thresholds is a list of numbers, and a ValueError for one outside 0 to 1 or named twice."""
    if not isinstance(thresholds, list) or not all(_is_number(value) for value in thresholds):
        raise TypeError(f"Setting 'thresholds' must be a list of numbers, not {thresholds!r}.")
    for place, threshold in enumerate(thresholds):
        if not 0 < threshold < 1:
            raise ValueError(f"Setting 'thresholds' must hold numbers above 0 and below 1, not {threshold!r}.")
        if threshold in thresholds[:place]:
            raise ValueError(f"Setting 'thresholds' names {threshold!r} twice.")


def _check_segments(segments) -> None:
    """Raise a TypeError unless segments is a list of column names, which may be empty."""
    if not isinstance(segments, list) or not all(isinstance(name, str) for name in segments):
        raise TypeError(f"Setting 'segments' must be a list of column names, not {segments!r}.")


def _check_min_segment_rows(value) -> None:
    """Raise a TypeError unless min_segment_rows is a whole number, and a ValueError unless it is 1 or more."""
    _check_whole_number(value, "min_segment_rows")
    if value < 1:
        raise ValueError(f"Setting 'min_segment_rows' must be 1 or more, not {value!r}.")


def _is_number(value) -> bool:
    """Whether value is an integer or a float (True and False are not)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_treatment(steps) -> None:
    """Raise a TypeError unless steps is a list, and a ValueError naming its first step that is not known."""
    if not isinstance(steps, list):
        raise TypeError(f"Setting 'treatment' must be a list, not {steps!r}.")
    for step in steps:
        if step not in TREATMENT_STEPS:
            raise ValueError(
                f"Setting 'treatment' must list only {', '.join(map(repr, TREATMENT_STEPS))}, not {step!r}."
            )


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
