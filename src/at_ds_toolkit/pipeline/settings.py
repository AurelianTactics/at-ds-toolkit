"""Settings files: read a yaml file into a plain dict, and check an experiment's settings against the known settings."""

from itertools import pairwise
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
    "early_stopping_rounds": False,
    "monotonic": False,
}

# The settings each treatment step takes under treatment_settings, each with whether it must be given.
TREATMENT_STEP_SETTINGS = {
    "woe": {"n_buckets": False, "top_n": False, "edges": False},
}

# The algorithms that score a row from the WoE the woe step gives it, so need it as the last treatment step.
WOE_ALGORITHMS = ["woe", "iv"]

# The settings of the split section, each with whether it must be given. Without by, the split hashes the key.
SPLIT_SETTINGS = {
    "method": True,
    "seed": True,
    "by": False,
    "test_rate": True,
    "validation_rate": True,
}

# The values some settings may take, so far; main_metric takes one of the metrics table's METRICS.
ALGORITHMS = ["lightgbm", "woe", "iv"]
TREATMENT_STEPS = ["categories", "woe"]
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
    _check_one_of(settings["main_metric"], METRICS, "main_metric")
    _check_one_of(split["method"], SPLIT_METHODS, "split.method")
    _check_features(settings["features"])
    _check_treatment(settings["treatment"])
    _check_treatment_settings(settings.get("treatment_settings", {}))
    _check_algorithm_treatment(settings["algorithm"], settings["treatment"])
    _check_whole_number(settings["seed"], "seed")
    _check_whole_number(split["seed"], "split.seed")
    _check_rate(split["test_rate"], "split.test_rate")
    _check_rate(split["validation_rate"], "split.validation_rate")
    _check_hyperparameters(settings["hyperparameters"])
    if "early_stopping_rounds" in settings:
        _check_early_stopping_rounds(settings["early_stopping_rounds"])
    if "monotonic" in settings:
        _check_monotonic(settings["monotonic"], settings["features"])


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
    """Raise an error naming the first setting under treatment_settings that is not known or not allowed.

    A step's settings may be given whether or not the treatment setting
    lists the step; they are used only when it does.
    """
    _check_mapping(treatment_settings, "treatment_settings")
    _check_names(treatment_settings, {step: False for step in TREATMENT_STEP_SETTINGS}, "treatment_settings.")
    if "woe" in treatment_settings:
        _check_woe_settings(treatment_settings["woe"])


def _check_woe_settings(woe: dict) -> None:
    """Raise an error naming the first setting of the woe step that is not known or not allowed."""
    _check_mapping(woe, "treatment_settings.woe")
    _check_names(woe, TREATMENT_STEP_SETTINGS["woe"], "treatment_settings.woe.")
    for name in ["n_buckets", "top_n"]:
        if name in woe:
            _check_whole_number(woe[name], f"treatment_settings.woe.{name}")
            if woe[name] < 1:
                raise ValueError(f"Setting 'treatment_settings.woe.{name}' must be 1 or more, not {woe[name]!r}.")
    edges = woe.get("edges", {})
    _check_mapping(edges, "treatment_settings.woe.edges")
    for feature, feature_edges in edges.items():
        _check_edges(feature, feature_edges)


def _check_edges(feature: str, edges) -> None:
    """Raise an error unless edges, the bucket edges given for a feature, are two or more numbers, each above the last."""
    name = "treatment_settings.woe.edges"
    is_number = isinstance(edges, list) and all(
        isinstance(edge, (int, float)) and not isinstance(edge, bool) for edge in edges
    )
    if not is_number:
        raise TypeError(f"Setting {name!r} must give {feature!r} a list of numbers, not {edges!r}.")
    if len(edges) < 2 or any(low >= high for low, high in pairwise(edges)):
        raise ValueError(
            f"Setting {name!r} must give {feature!r} two or more edges, each above the one before, not {edges!r}."
        )


def _check_algorithm_treatment(algorithm: str, steps: list[str]) -> None:
    """Raise a ValueError when the algorithm scores from WoE and the woe step is not the last treatment step."""
    if algorithm in WOE_ALGORITHMS and steps[-1:] != ["woe"]:
        raise ValueError(
            f"Algorithm {algorithm!r} needs the woe treatment step, as the last step of the setting 'treatment'."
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
