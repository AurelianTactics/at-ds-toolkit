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
    "hyperparameters": True,
    "main_metric": True,
    "early_stopping_rounds": False,
    "monotonic": False,
    "tune": False,
}

# The settings of the split section, each with whether it must be given. Without by, the split hashes the key.
SPLIT_SETTINGS = {
    "method": True,
    "seed": True,
    "by": False,
    "test_rate": True,
    "validation_rate": True,
}

# The settings of the tune section, each with whether it must be given.
TUNE_SETTINGS = {
    "metric": True,
    "trials": True,
    "search": True,
    "ranges": True,
}

# The values some settings may take, so far; main_metric takes one of the metrics table's METRICS.
ALGORITHMS = ["lightgbm"]
TREATMENT_STEPS = ["categories"]
SPLIT_METHODS = ["random"]
SEARCHES = ["random", "bayes"]

# The algorithms with no hyperparameters, so nothing to tune: an experiment of one of them takes no tune section.
NOTHING_TO_TUNE = ["woe", "iv"]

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
    _check_one_of(settings["main_metric"], METRICS, "main_metric")
    _check_one_of(split["method"], SPLIT_METHODS, "split.method")
    _check_features(settings["features"])
    _check_treatment(settings["treatment"])
    _check_whole_number(settings["seed"], "seed")
    _check_whole_number(split["seed"], "split.seed")
    _check_rate(split["test_rate"], "split.test_rate")
    _check_rate(split["validation_rate"], "split.validation_rate")
    _check_hyperparameters(settings["hyperparameters"])
    if "early_stopping_rounds" in settings:
        _check_early_stopping_rounds(settings["early_stopping_rounds"])
    if "monotonic" in settings:
        _check_monotonic(settings["monotonic"], settings["features"])
    if "tune" in settings:
        _check_tune(settings["tune"], settings["algorithm"])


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


def _check_early_stopping_rounds(rounds) -> None:
    """Raise a TypeError unless the early stopping rounds are a whole number, and a ValueError unless it is 1 or more."""
    _check_whole_number(rounds, "early_stopping_rounds")
    if rounds < 1:
        raise ValueError(f"Setting 'early_stopping_rounds' must be 1 or more, not {rounds!r}.")


def _check_monotonic(monotonic, features: list[str]) -> None:
    """Raise an error unless monotonic maps listed features to the direction 1 or -1.

    A TypeError when monotonic is not a mapping; a ValueError naming the
    first feature that is not listed in features, or whose direction is
    not 1 or -1 (True is not 1).
    """
    _check_mapping(monotonic, "monotonic")
    for feature, direction in monotonic.items():
        if feature not in features:
            raise ValueError(f"Feature {feature!r} of the setting 'monotonic' is not a listed feature.")
        if direction not in (1, -1) or isinstance(direction, bool):
            raise ValueError(f"Setting 'monotonic.{feature}' must be 1 or -1, not {direction!r}.")


def _check_tune(tune, algorithm: str) -> None:
    """Raise an error naming the first fault of the tune section, or saying the algorithm has nothing to tune.

    A TypeError when the section, its ``trials`` or its ``ranges`` is of
    the wrong type; a ValueError for an unknown or missing tune setting, a
    value the setting does not allow, or an algorithm of NOTHING_TO_TUNE.
    """
    _check_mapping(tune, "tune")
    _check_names(tune, TUNE_SETTINGS, "tune.")
    if algorithm in NOTHING_TO_TUNE:
        raise ValueError(f"Algorithm {algorithm!r} has nothing to tune: leave out the setting 'tune'.")
    _check_one_of(tune["metric"], METRICS, "tune.metric")
    _check_one_of(tune["search"], SEARCHES, "tune.search")
    _check_whole_number(tune["trials"], "tune.trials")
    if tune["trials"] < 1:
        raise ValueError(f"Setting 'tune.trials' must be 1 or more, not {tune['trials']!r}.")
    _check_ranges(tune["ranges"])


def _check_ranges(ranges) -> None:
    """Raise an error unless ranges maps one or more hyperparameters, none of them a seed, to a low and a high.

    A TypeError when ranges is not a mapping or a range is not a list of
    two numbers (True and False are not numbers); a ValueError when ranges
    is empty, names a seed hyperparameter, or a range's low is above its
    high.
    """
    _check_mapping(ranges, "tune.ranges")
    if not ranges:
        raise ValueError("Setting 'tune.ranges' must give a range for one or more hyperparameters, not none.")
    for name, bounds in ranges.items():
        if name in SEED_HYPERPARAMETERS:
            raise ValueError(f"Hyperparameter {name!r} must not be tuned: the seed comes from the setting 'seed'.")
        if not _is_range(bounds):
            raise TypeError(f"Setting 'tune.ranges.{name}' must be a low and a high, two numbers, not {bounds!r}.")
        if bounds[0] > bounds[1]:
            raise ValueError(f"Setting 'tune.ranges.{name}' must have its low no higher than its high, not {bounds!r}.")


def _is_range(bounds) -> bool:
    """Whether bounds is a list of two numbers, a low and a high; True and False are not numbers."""
    if not isinstance(bounds, list) or len(bounds) != 2:
        return False
    return all(isinstance(bound, (int, float)) and not isinstance(bound, bool) for bound in bounds)
