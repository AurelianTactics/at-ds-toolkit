"""Settings files: read a yaml file into a plain dict, resolve an experiment's settings, and check the settings of each
stage."""

import copy
import itertools
import re
from datetime import date, datetime
from pathlib import Path

import yaml

from .calibration import CALIBRATION_METHODS
from .evaluation import TUNE_METRICS, metric_direction, metric_names

# The experiment settings, each with whether it must be given. A split by dates needs the date.
EXPERIMENT_SETTINGS = {
    "table": True,
    "target": True,
    "key": True,
    "date": False,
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
    "hypothesis": False,
    "tune": False,
    "thresholds": False,
    "top_shares": False,
    "segments": False,
    "min_segment_rows": False,
    "calibrate": False,
    "calibration_method": False,
    "scorecard": False,
}

# The default of each optional experiment setting that has one, filled in by fill_experiment_defaults when the settings
# leave it out (ADR 0007): no thresholds, four top shares, no segments, 30 rows at least in a segment's level for its
# metrics, and no calibration. The other optional settings switch something on by being given, so have no default.
EXPERIMENT_DEFAULTS = {
    "thresholds": [],
    "top_shares": [0.01, 0.05, 0.1, 0.25],
    "segments": [],
    "min_segment_rows": 30,
    "calibrate": False,
}

# The calibration method filled in when calibrate is on and the calibration_method setting is not given.
DEFAULT_CALIBRATION_METHOD = "sigmoid"

# The settings each treatment step takes under treatment_settings, each with whether it must be given.
TREATMENT_STEP_SETTINGS = {
    "one_hot": {"top_n": False},
    "woe": {"n_buckets": False, "top_n": False, "edges": False},
}

# The default of each setting of each treatment step that takes any, filled in for each step the treatment lists: the
# 10 most frequent levels of a categorical feature, at most 10 buckets of a numeric one, and no bucket edges given.
TREATMENT_STEP_DEFAULTS = {
    "one_hot": {"top_n": 10},
    "woe": {"n_buckets": 10, "top_n": 10, "edges": {}},
}

# The algorithms that score a row from the WoE the woe step gives it, so need it as the last treatment step.
WOE_ALGORITHMS = ["woe", "iv", "scorecard"]

# The settings of the scorecard section, which scale the scorecard's points, each with whether it must be given.
SCORECARD_SETTINGS = {
    "base_points": True,
    "base_odds": True,
    "points_to_double_odds": True,
}

# The settings of the split section with method random, each with whether it must be given. Without by, the split
# hashes the key.
RANDOM_SPLIT_SETTINGS = {
    "method": True,
    "seed": True,
    "by": False,
    "test_rate": True,
    "validation_rate": True,
}

# The settings of the split section with method dates: three date ranges, or two and validation: sample.
DATE_SPLIT_SETTINGS = {
    "method": True,
    "train": True,
    "test": True,
    "validation": True,
}

# The split settings that the split by dates also takes when validation is sample, to hash the rows of the training
# range as the random split does.
SAMPLE_SPLIT_SETTINGS = {
    "seed": True,
    "by": False,
    "validation_rate": True,
}

# The settings of the tune section, each with whether it must be given.
TUNE_SETTINGS = {
    "metric": True,
    "trials": True,
    "search": True,
    "ranges": True,
}

# The values some settings may take; main_metric takes one of the metrics table's metric_names that has a direction.
ALGORITHMS = ["lightgbm", "logistic", "woe", "iv", "scorecard"]
TREATMENT_STEPS = ["categories", "impute", "scale", "one_hot", "woe"]
SPLIT_METHODS = ["random", "dates"]
SEARCHES = ["random", "bayes"]

# The algorithms with no hyperparameters, so nothing to tune: an experiment of one of them takes no tune section.
NOTHING_TO_TUNE = ["woe", "iv"]

# The algorithms an experiment may calibrate. The WoE and IV models are plain dicts, which scikit-learn's calibration
# cannot wrap, and a scorecard's points would stop adding up to the calibrated chance.
CALIBRATED_ALGORITHMS = ["lightgbm", "logistic"]

# The settings of an experiment settings file that change its base file's features. Resolving the base uses them up,
# so they are never among the resolved settings.
FEATURE_CHANGES = ["drop_features", "add_features"]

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


def resolve_experiment_settings(path: str | Path) -> dict:
    """Read the experiment settings file at ``path`` and return its resolved settings: laid over its base file, checked,
    and with every default filled in.

    The settings file is laid over the base file it names, if any
    (``_laid_over_base``), then checked (``check_experiment_settings``),
    which raises at the first fault with one line that names the setting,
    then given the default of each setting it leaves out that has one
    (``fill_experiment_defaults``). These are the settings the record
    writes, the run of the project's Snowflake experiment logs and the
    ``settings_hash`` is taken of (ADR 0007).
    """
    settings = _laid_over_base(path)
    check_experiment_settings(settings)
    return fill_experiment_defaults(settings)


def fill_experiment_defaults(settings: dict) -> dict:
    """Return a copy of checked experiment settings with the default of every setting they leave out that has one.

    Filled in when not given (``EXPERIMENT_DEFAULTS``): ``thresholds``
    (none), ``top_shares`` (1%, 5%, 10% and 25%), ``segments`` (none),
    ``min_segment_rows`` (30) and ``calibrate`` (off); then
    ``calibration_method`` (sigmoid), only when ``calibrate`` is on;
    ``split.by`` (the key), when the split hashes rows: a random split, or
    a split by dates whose validation rows are sampled; and
    ``treatment_settings``, holding the settings of each step the
    treatment lists that takes any (``TREATMENT_STEP_DEFAULTS``), each
    default filled in beside those given. ``treatment_settings`` is always
    there, empty when no listed step takes a setting and none are given.

    ``hypothesis``, ``tune``, ``date``, ``monotonic``,
    ``early_stopping_rounds`` and ``scorecard`` switch something on by
    being given, so stay absent when not given. The settings must have
    passed ``check_experiment_settings``, so their shapes are trusted.
    Filling settings that are already filled returns them unchanged, and
    the settings given are left as they were.
    """
    filled = copy.deepcopy(settings)
    for name, default in EXPERIMENT_DEFAULTS.items():
        filled.setdefault(name, copy.deepcopy(default))
    if filled["calibrate"]:
        filled.setdefault("calibration_method", DEFAULT_CALIBRATION_METHOD)
    split = filled["split"]
    if split["method"] == "random" or split["validation"] == "sample":
        split.setdefault("by", filled["key"])
    treatment_settings = filled.setdefault("treatment_settings", {})
    for step in filled["treatment"]:
        if step in TREATMENT_STEP_DEFAULTS:
            treatment_settings[step] = copy.deepcopy(TREATMENT_STEP_DEFAULTS[step]) | treatment_settings.get(step, {})
    return filled


def _laid_over_base(path: str | Path) -> dict:
    """Read the experiment settings file at ``path``, lay it over its base file, and return its settings, unchecked.

    A file with no ``base`` is a whole experiment, returned as it reads. A
    file that names a ``base``, by a path relative to itself, has its
    settings laid over the base file's:

    - a mapping in both is merged key by key, at any depth;
    - but a ``split`` that gives a ``method`` or a ``validation`` that
      differs from the base's, a different validation range included,
      replaces the base's split whole (``_changes_split_kind``);
    - a list, or any other value, replaces the base's;
    - ``drop_features`` removes features from the base's ``features``, then
      ``add_features`` adds features at its end, in the order given;
    - the base's ``hypothesis`` is never taken: it belongs to the base.

    The settings returned hold no ``base``, ``drop_features`` or
    ``add_features``. A base file that names a base of its own, dropping a feature the base
    does not list, adding one it already lists, giving ``features`` with
    either, or either in a file with no base raises a ValueError that
    names it; a ``base`` that is not text, or a change to the features
    that is not a list of column names, a TypeError.
    """
    settings = read_settings(path)
    changes = [name for name in FEATURE_CHANGES if name in settings]
    for name in changes:
        _check_list_of_names(settings[name], name, "column")
        if "base" not in settings:
            raise ValueError(f"Setting {name!r} changes the base file's features, so it needs a base.")
        if "features" in settings:
            raise ValueError(f"Setting {name!r} changes the base file's features, so 'features' must not be given too.")
    if "base" not in settings:
        return settings
    base = _read_base(Path(path), settings.pop("base"))
    base.pop("hypothesis", None)
    resolved = _merged(base, settings)
    if _changes_split_kind(base.get("split"), settings.get("split")):
        resolved["split"] = settings["split"]
    if changes:
        drop, add = resolved.pop("drop_features", []), resolved.pop("add_features", [])
        resolved["features"] = _changed_features(base.get("features", []), drop, add)
    return resolved


def _read_base(path: Path, base) -> dict:
    """The settings of the base file named ``base`` by the settings file at ``path``, which names it relative to itself.

    A base that is not text raises a TypeError, and a base file that names a
    base of its own a ValueError.
    """
    if not isinstance(base, str):
        raise TypeError(f"Setting 'base' must be the path of a settings file, not {base!r}.")
    base_path = path.parent / base
    settings = read_settings(base_path)
    if "base" in settings:
        raise ValueError(
            f"Base file {base_path} names a base of its own, {settings['base']!r}: a base file must be a whole experiment."
        )
    return settings


def _changes_split_kind(base_split: dict | None, split: dict | None) -> bool:
    """Whether a settings file's split gives a ``method`` or a ``validation`` that differs from its base file's split.

    A ``validation`` differs when it is another value than the base split's,
    or the base split gives none: ``validation: sample`` over a range,
    one range over another range, or any ``validation`` over a base split
    with ``method: random``. Such a split replaces the base's whole, since
    the base's split settings may not be settings of the file's split. A
    split that is not given, or that is not a mapping, is left to the merge
    and the check.
    """
    if not isinstance(base_split, dict) or not isinstance(split, dict):
        return False
    return any(name in split and split[name] != base_split.get(name) for name in ["method", "validation"])


def _merged(base: dict, overrides: dict) -> dict:
    """The base's settings with the overrides laid over them: a mapping in both is merged key by key, at any depth."""
    result = dict(base)
    for name, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(name), dict):
            result[name] = _merged(base[name], value)
        else:
            result[name] = value
    return result


def _changed_features(features: list[str], drop: list[str], add: list[str]) -> list[str]:
    """The base's features without those in ``drop``, then with those in ``add`` at the end, in the order given.

    Dropping a feature the base does not list, or adding one it already
    lists, raises a ValueError that names the feature.
    """
    for name in drop:
        if name not in features:
            raise ValueError(f"Feature {name!r} in 'drop_features' is not in the base file's features.")
    for name in add:
        if name in features:
            raise ValueError(f"Feature {name!r} in 'add_features' is already in the base file's features.")
    return [name for name in features if name not in drop] + add


def check_experiment_settings(settings: dict) -> None:
    """Check an experiment's resolved settings and return nothing; raise an error at the first fault.

    The error is one line that names the setting: a ValueError for an
    unknown setting, a missing setting or a value the setting does not
    allow, and a TypeError for a value of the wrong type. A split
    setting is named with its section, as in ``'split.seed'``, and a treatment
    step's setting with its section and step, as in
    ``'treatment_settings.one_hot.top_n'``. The split settings known hang on
    ``split.method``, so a setting of the other method, such as
    ``test_rate`` with ``dates``, is unknown. The table must be an
    upper-case Snowflake table name (``_check_table_name``). Every
    setting is listed, with the values it allows, on the settings page of
    the pipeline docs.
    """
    _check_names(settings, EXPERIMENT_SETTINGS, "")
    _check_table_name(settings["table"], "table")
    _check_split_names(settings["split"])
    _check_one_of(settings["algorithm"], ALGORITHMS, "algorithm")
    _check_evaluation(settings)
    _check_features(settings["features"])
    _check_treatment_and_its_settings(settings)
    _check_scorecard_section(settings)
    _check_whole_number(settings["seed"], "seed")
    _check_split(settings)
    _check_fit(settings)
    if "hypothesis" in settings:
        _check_text(settings["hypothesis"], "hypothesis")
    if "tune" in settings:
        _check_tune(settings["tune"], settings["algorithm"])
    _check_calibration(settings)


def _check_split_names(split) -> None:
    """Raise an error unless the split section is a mapping whose settings are those its method knows, none missing."""
    _check_mapping(split, "split")
    _check_names(split, _split_settings(split), "split.")


def _check_evaluation(settings: dict) -> None:
    """Raise an error at the first fault of the thresholds, the top shares, the main metric, the segments or the min
    segment rows."""
    thresholds = settings.get("thresholds", EXPERIMENT_DEFAULTS["thresholds"])
    _check_numbers_above_0_and_below_1(thresholds, "thresholds")
    top_shares = settings.get("top_shares", EXPERIMENT_DEFAULTS["top_shares"])
    _check_numbers_above_0_and_below_1(top_shares, "top_shares")
    _check_one_of(settings["main_metric"], metric_names(thresholds, top_shares), "main_metric")
    _check_main_metric_direction(settings["main_metric"])
    _check_list_of_names(settings.get("segments", EXPERIMENT_DEFAULTS["segments"]), "segments", "column")
    _check_count(settings.get("min_segment_rows", EXPERIMENT_DEFAULTS["min_segment_rows"]), "min_segment_rows")


def _check_main_metric_direction(main_metric: str) -> None:
    """Raise a ValueError naming main_metric when it is a metric with no direction, such as the baseline."""
    if metric_direction(main_metric) is None:
        raise ValueError(
            f"Setting 'main_metric' must be a metric for which higher, or lower, is better, not {main_metric!r}, "
            "which only describes the rows."
        )


def _check_treatment_and_its_settings(settings: dict) -> None:
    """Raise an error at the first fault of the treatment steps, their settings, or the steps the algorithm needs."""
    _check_treatment(settings["treatment"])
    _check_treatment_settings(settings.get("treatment_settings", {}))
    _check_algorithm_treatment(settings["algorithm"], settings["treatment"])


def _check_scorecard_section(settings: dict) -> None:
    """Raise an error when the scorecard algorithm has no scorecard section, or at the section's first fault."""
    if settings["algorithm"] == "scorecard" and "scorecard" not in settings:
        raise ValueError("Missing experiment setting 'scorecard': algorithm 'scorecard' reads it.")
    if "scorecard" in settings:
        _check_scorecard(settings["scorecard"])


def _check_split(settings: dict) -> None:
    """Raise an error at the first fault of the split's values: a split by dates, or the random split's seed and rates."""
    split = settings["split"]
    if split["method"] == "dates":
        _check_split_by_dates(settings)
    else:
        _check_whole_number(split["seed"], "split.seed")
        _check_rate(split["test_rate"], "split.test_rate")
        _check_rate(split["validation_rate"], "split.validation_rate")


def _check_fit(settings: dict) -> None:
    """Raise an error at the first fault of the hyperparameters, the early stopping rounds or the monotonic directions."""
    _check_hyperparameters(settings["hyperparameters"])
    if "early_stopping_rounds" in settings:
        _check_count(settings["early_stopping_rounds"], "early_stopping_rounds")
    if "monotonic" in settings:
        _check_monotonic(settings["monotonic"], settings["features"])


def _check_calibration(settings: dict) -> None:
    """Raise an error unless calibrate is true or false, true only for CALIBRATED_ALGORITHMS, and the method is known."""
    calibrate = settings.get("calibrate", EXPERIMENT_DEFAULTS["calibrate"])
    _check_true_or_false(calibrate, "calibrate")
    if calibrate and settings["algorithm"] not in CALIBRATED_ALGORITHMS:
        raise ValueError(
            f"Setting 'calibrate' cannot be true for algorithm {settings['algorithm']!r}: "
            f"only {', '.join(map(repr, CALIBRATED_ALGORITHMS))} can be calibrated."
        )
    _check_one_of(
        settings.get("calibration_method", DEFAULT_CALIBRATION_METHOD), CALIBRATION_METHODS, "calibration_method"
    )


def _check_names(settings: dict, known: dict, prefix: str, stage: str = "experiment") -> None:
    """Raise a ValueError naming the first setting that is not in known, then the first required one that is missing.

    known maps each setting's name to whether it must be given, prefix
    starts each name in the message, such as ``"split."``, and stage names
    the stage whose settings they are, such as ``"pull"``.
    """
    for name in settings:
        if name not in known:
            raise ValueError(f"Unknown {stage} setting {prefix + name!r}.")
    for name, required in known.items():
        if required and name not in settings:
            raise ValueError(f"Missing {stage} setting {prefix + name!r}.")


def _split_settings(split: dict) -> dict:
    """The known settings of the split section, which hang on its method and, with dates, on its validation.

    A missing method, or one not in SPLIT_METHODS, raises a ValueError.
    """
    if "method" not in split:
        raise ValueError("Missing experiment setting 'split.method'.")
    _check_one_of(split["method"], SPLIT_METHODS, "split.method")
    if split["method"] == "random":
        return RANDOM_SPLIT_SETTINGS
    if split.get("validation") == "sample":
        return DATE_SPLIT_SETTINGS | SAMPLE_SPLIT_SETTINGS
    return DATE_SPLIT_SETTINGS


def _check_split_by_dates(settings: dict) -> None:
    """Raise an error at the first fault of a split by dates: no date setting, a bad range, or two ranges that overlap.

    With validation sample, the split seed and the validation rate are
    checked as the random split's are; otherwise validation is a third range.
    """
    if "date" not in settings:
        raise ValueError("Missing experiment setting 'date': split.method 'dates' reads it.")
    split = settings["split"]
    ranges = {"split.train": split["train"], "split.test": split["test"]}
    if split["validation"] == "sample":
        _check_whole_number(split["seed"], "split.seed")
        _check_rate(split["validation_rate"], "split.validation_rate")
    elif isinstance(split["validation"], str):
        raise ValueError(
            f"Setting 'split.validation' must be a list of two dates or 'sample', not {split['validation']!r}."
        )
    else:
        ranges["split.validation"] = split["validation"]
    for name, days in ranges.items():
        _check_date_range(days, name)
    for first_name, second_name in itertools.combinations(ranges, 2):
        _check_no_overlap(ranges[first_name], first_name, ranges[second_name], second_name)


def _check_date_range(days, name: str) -> None:
    """Raise a TypeError naming the setting unless it is a list of two dates, and a ValueError when the last comes first.

    A date is a day with no time, as PyYAML reads ``2023-01-01``; a
    datetime is not one.
    """
    two_days = isinstance(days, list) and len(days) == 2
    if not two_days or not all(isinstance(day, date) and not isinstance(day, datetime) for day in days):
        raise TypeError(f"Setting {name!r} must be a list of two dates, its first and last day, not {days!r}.")
    first, last = days
    if last < first:
        raise ValueError(f"Setting {name!r} must end on or after its first day, not run from {first} to {last}.")


def _check_no_overlap(first_range: list, first_name: str, second_range: list, second_name: str) -> None:
    """Raise a ValueError naming both settings when two date ranges share a day, as a range includes both its ends."""
    if first_range[0] <= second_range[1] and second_range[0] <= first_range[1]:
        raise ValueError(
            f"Date ranges {first_name!r} ({first_range[0]} to {first_range[1]}) and "
            f"{second_name!r} ({second_range[0]} to {second_range[1]}) overlap."
        )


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
    _check_list_of_names(features, "features", "column")
    if not features:
        raise ValueError("Setting 'features' must list one or more column names, not none.")


def _check_numbers_above_0_and_below_1(values, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is a list of numbers, and a ValueError for one outside 0
    to 1 or named twice: the check of thresholds and of top_shares."""
    if not isinstance(values, list) or not all(_is_number(value) for value in values):
        raise TypeError(f"Setting {name!r} must be a list of numbers, not {values!r}.")
    for place, value in enumerate(values):
        if not 0 < value < 1:
            raise ValueError(f"Setting {name!r} must hold numbers above 0 and below 1, not {value!r}.")
        if value in values[:place]:
            raise ValueError(f"Setting {name!r} names {value!r} twice.")


def _is_number(value) -> bool:
    """Whether value is an integer or a float (True and False are not)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_text(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is text."""
    if not isinstance(value, str):
        raise TypeError(f"Setting {name!r} must be text, not {value!r}.")


def _check_list_of_names(value, name: str, kind: str) -> None:
    """Raise a TypeError naming the setting unless its value is a list of names, which may be empty.

    kind says what the names name, ``"column"`` or ``"function"``, as in
    "must be a list of column names".
    """
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"Setting {name!r} must be a list of {kind} names, not {value!r}.")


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
    if "one_hot" in treatment_settings:
        _check_one_hot_settings(treatment_settings["one_hot"])
    if "woe" in treatment_settings:
        _check_woe_settings(treatment_settings["woe"])


def _check_one_hot_settings(one_hot: dict) -> None:
    """Raise an error naming the first setting of the one_hot step that is not known or not allowed."""
    _check_mapping(one_hot, "treatment_settings.one_hot")
    _check_names(one_hot, TREATMENT_STEP_SETTINGS["one_hot"], "treatment_settings.one_hot.")
    if "top_n" in one_hot:
        _check_count(one_hot["top_n"], "treatment_settings.one_hot.top_n")


def _check_woe_settings(woe: dict) -> None:
    """Raise an error naming the first setting of the woe step that is not known or not allowed."""
    _check_mapping(woe, "treatment_settings.woe")
    _check_names(woe, TREATMENT_STEP_SETTINGS["woe"], "treatment_settings.woe.")
    for name in ["n_buckets", "top_n"]:
        if name in woe:
            _check_count(woe[name], f"treatment_settings.woe.{name}")
    edges = woe.get("edges", TREATMENT_STEP_DEFAULTS["woe"]["edges"])
    _check_mapping(edges, "treatment_settings.woe.edges")
    for feature, feature_edges in edges.items():
        _check_edges(feature, feature_edges)


def _check_edges(feature: str, edges) -> None:
    """Raise an error unless edges, the bucket edges given for a feature, are two or more numbers, each above the last."""
    name = "treatment_settings.woe.edges"
    if not isinstance(edges, list) or not all(_is_number(edge) for edge in edges):
        raise TypeError(f"Setting {name!r} must give {feature!r} a list of numbers, not {edges!r}.")
    if len(edges) < 2 or any(low >= high for low, high in itertools.pairwise(edges)):
        raise ValueError(
            f"Setting {name!r} must give {feature!r} two or more edges, each above the one before, not {edges!r}."
        )


def _check_algorithm_treatment(algorithm: str, steps: list[str]) -> None:
    """Raise a ValueError when the algorithm scores from WoE and the woe step is not the last treatment step."""
    if algorithm in WOE_ALGORITHMS and steps[-1:] != ["woe"]:
        raise ValueError(
            f"Algorithm {algorithm!r} needs the woe treatment step, as the last step of the setting 'treatment'."
        )


def _check_scorecard(scorecard) -> None:
    """Raise an error naming the first setting of the scorecard section that is not known, given or allowed.

    A TypeError when the section is not a mapping or a setting is not a
    number (True and False are not numbers); a ValueError for an unknown or
    missing setting, or base odds or points to double the odds that are not
    above 0. The base points may be any number.
    """
    _check_mapping(scorecard, "scorecard")
    _check_names(scorecard, SCORECARD_SETTINGS, "scorecard.")
    for name in SCORECARD_SETTINGS:
        if not _is_number(scorecard[name]):
            raise TypeError(f"Setting 'scorecard.{name}' must be a number, not {scorecard[name]!r}.")
    for name in ["base_odds", "points_to_double_odds"]:
        if scorecard[name] <= 0:
            raise ValueError(f"Setting 'scorecard.{name}' must be above 0, not {scorecard[name]!r}.")


def _check_whole_number(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is an integer (True and False are not)."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"Setting {name!r} must be a whole number, not {value!r}.")


def _check_count(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is a whole number, and a ValueError unless it is 1 or more."""
    _check_whole_number(value, name)
    if value < 1:
        raise ValueError(f"Setting {name!r} must be 1 or more, not {value!r}.")


def _check_rate(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is a number, and a ValueError unless it is above 0 and below 1."""
    if not _is_number(value):
        raise TypeError(f"Setting {name!r} must be a number, not {value!r}.")
    if not 0 < value < 1:
        raise ValueError(f"Setting {name!r} must be above 0 and below 1, not {value!r}.")


def _check_hyperparameters(hyperparameters) -> None:
    """Raise a ValueError unless hyperparameters is a mapping that gives no seed of its own."""
    _check_mapping(hyperparameters, "hyperparameters")
    for name in SEED_HYPERPARAMETERS:
        if name in hyperparameters:
            raise ValueError(f"Hyperparameter {name!r} must not be given: the seed comes from the setting 'seed'.")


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
    _check_one_of(tune["metric"], TUNE_METRICS, "tune.metric")
    _check_one_of(tune["search"], SEARCHES, "tune.search")
    _check_count(tune["trials"], "tune.trials")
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
    return all(_is_number(bound) for bound in bounds)


# The pull settings, each with whether it must be given.
PULL_SETTINGS = {
    "sql": True,
    "treatment_functions": True,
    "write_table": True,
    "overwrite": True,
    "max_rows": True,
    "limit_rows": False,
    "pii_columns": True,
    "not_pii": True,
}


def check_pull_settings(settings: dict) -> None:
    """Check a pull's settings and return nothing; raise an error at the first fault.

    The error is one line that names the setting: a ValueError for an
    unknown or a missing setting, a TypeError for a value of the wrong
    type, and a ValueError for a table name that is not upper case
    (``_check_table_name``). ``max_rows`` is a whole number, 1 or more,
    with no default; ``limit_rows`` may be left out, and when given is a
    whole number, 1 or more, not above ``max_rows``. ``pii_columns`` and
    ``not_pii`` are lists of column names. Whether the treatment functions
    are in the project's Python file, and whether the rows have the
    columns ``pii_columns`` and ``not_pii`` name, are checked when the pull
    runs.
    """
    _check_names(settings, PULL_SETTINGS, "", "pull")
    _check_name(settings["sql"], "sql", "a file name")
    _check_list_of_names(settings["treatment_functions"], "treatment_functions", "function")
    _check_table_name(settings["write_table"], "write_table")
    _check_true_or_false(settings["overwrite"], "overwrite")
    _check_count(settings["max_rows"], "max_rows")
    if "limit_rows" in settings:
        _check_count(settings["limit_rows"], "limit_rows")
        if settings["limit_rows"] > settings["max_rows"]:
            raise ValueError(
                f"Setting 'limit_rows' must not be above 'max_rows', {settings['max_rows']}, "
                f"and it is {settings['limit_rows']}."
            )
    _check_list_of_names(settings["pii_columns"], "pii_columns", "column")
    _check_list_of_names(settings["not_pii"], "not_pii", "column")


# The features settings, each with whether it must be given.
FEATURES_SETTINGS = {
    "read_table": True,
    "feature_functions": True,
    "write_table": True,
    "overwrite": True,
}


def check_features_settings(settings: dict) -> None:
    """Check the features stage's settings and return nothing; raise an error at the first fault.

    The error is one line that names the setting: a ValueError for an
    unknown or a missing setting, a TypeError for a value of the wrong
    type, a ValueError for a table name that is not upper case
    (``_check_table_name``), and a ValueError when ``write_table`` is the
    table ``read_table`` names, as the stage would destroy its own input.
    Whether the feature functions are in the project's Python file is
    checked when the features stage runs.
    """
    _check_names(settings, FEATURES_SETTINGS, "", "features")
    _check_table_name(settings["read_table"], "read_table")
    _check_list_of_names(settings["feature_functions"], "feature_functions", "function")
    _check_table_name(settings["write_table"], "write_table")
    _check_true_or_false(settings["overwrite"], "overwrite")
    if settings["write_table"] == settings["read_table"]:
        raise ValueError(
            f"Setting 'write_table' must not be {settings['write_table']}, the table 'read_table' names: "
            "the features stage would replace the table it reads."
        )


def _check_name(value, name: str, kind: str) -> None:
    """Raise a TypeError naming the setting unless its value is a name: text that is not empty; kind says what it names."""
    if not isinstance(value, str) or not value:
        raise TypeError(f"Setting {name!r} must be {kind}, not {value!r}.")


# An upper-case Snowflake name: capital letters, digits and underscores, starting with a letter or an underscore.
UPPER_CASE_NAME = r"[A-Z_][A-Z0-9_]*"


def _check_table_name(value, name: str) -> None:
    """Raise an error naming the setting unless its value is an upper-case Snowflake table name.

    A TypeError for a value that is not text, or is empty, and a ValueError
    for text that is not capital letters, digits and underscores starting
    with a letter or an underscore, such as ``CUSTOMER_CHURN``, ``CHURN_2026``
    or ``_STAGING``. Writing a table quotes its name and reading one does
    not, so only a name Snowflake already shows in upper case is the same
    table both ways.
    """
    _check_name(value, name, "a table name")
    if not re.fullmatch(UPPER_CASE_NAME, value):
        raise ValueError(
            f"Setting {name!r} must be an upper-case Snowflake table name: capital letters, digits and underscores, "
            f"starting with a letter or an underscore, not {value!r}."
        )


def _check_true_or_false(value, name: str) -> None:
    """Raise a TypeError naming the setting unless its value is True or False."""
    if not isinstance(value, bool):
        raise TypeError(f"Setting {name!r} must be true or false, not {value!r}.")


# The project settings file, in the project folder: what every stage of the project shares on Snowflake.
PROJECT_SETTINGS_FILE = "project.yaml"

# The project settings, every one of which must be given, each with what it names, for the message of a fault. There
# is no setting for an account, a user or a credential: the connection comes from the owner's own connection file.
PROJECT_SETTINGS = {
    "database": "a database name",
    "schema": "a schema name",
    "source_database": "a database name",
    "compute_pool": "a compute pool name",
    "snowflake_stage": "a Snowflake stage name",
    "runtime": 'a runtime version as text, such as "3.1"',
    "snowflake_experiment": "a Snowflake experiment name",
    "keep_rows": "whether the rows rest in tables",
}

# The values of keep_rows: tables keeps the pull's and the features stage's tables, as transient tables;
# temporary_tables writes them as temporary tables, which Snowflake removes when the job's session ends; none writes no
# table (ADR 0009). None is refused until it is built.
KEEP_ROWS_VALUES = ["tables", "temporary_tables", "none"]

# The project settings that name a Snowflake object, each held to a plain upper-case name, so that none can carry SQL
# into a statement. The runtime is a version, with its own check.
PROJECT_SNOWFLAKE_NAMES = [
    "database", "schema", "source_database", "compute_pool", "snowflake_stage", "snowflake_experiment",
]  # fmt: skip


def check_project_settings(settings: dict) -> None:
    """Check a project's settings and return nothing; raise an error at the first fault.

    The error is one line that names the setting: a ValueError for an
    unknown or a missing setting, a TypeError for a value that is not
    text, or is empty, and a ValueError for a setting of
    ``PROJECT_SNOWFLAKE_NAMES`` that is not a plain upper-case Snowflake
    name (``_check_upper_case_name``). A runtime written ``3.1`` without
    quotes is read by PyYAML as a number, and so is refused. No setting may
    give an account, a user or a credential, so any such setting is unknown.
    ``keep_rows`` must be one of ``KEEP_ROWS_VALUES`` (``_check_keep_rows``).
    """
    _check_names(settings, dict.fromkeys(PROJECT_SETTINGS, True), "", "project")
    for name, what in PROJECT_SETTINGS.items():
        if name != "keep_rows":
            _check_name(settings[name], name, what)
    for name in PROJECT_SNOWFLAKE_NAMES:
        _check_upper_case_name(settings[name], name)
    _check_keep_rows(settings["keep_rows"])


def _check_keep_rows(value) -> None:
    """Raise a ValueError unless ``keep_rows`` is ``tables`` or ``temporary_tables``.

    Any value not of ``KEEP_ROWS_VALUES`` is refused naming the three, and
    ``none``, which is not built yet, with one line of its own.
    """
    _check_one_of(value, KEEP_ROWS_VALUES, "keep_rows")
    if value == "none":
        raise ValueError(
            "Setting 'keep_rows' cannot be 'none' yet: writing no table is not built, "
            "so give 'tables' or 'temporary_tables'."
        )


def _check_upper_case_name(value: str, name: str) -> None:
    """Raise a ValueError naming the setting unless its text is a plain upper-case Snowflake name, such as ``PIPELINE``.

    Capital letters, digits and underscores, starting with a letter or an
    underscore: no dot, quote, space or semicolon, so the name cannot carry
    SQL into a statement.
    """
    if not re.fullmatch(UPPER_CASE_NAME, value):
        raise ValueError(
            f"Setting {name!r} must be a plain upper-case Snowflake name: capital letters, digits and underscores, "
            f"starting with a letter or an underscore, not {value!r}."
        )


def read_project_settings(project_folder: str | Path) -> dict:
    """Read the project settings file, ``project.yaml`` in ``project_folder``, check it, and return its settings."""
    settings = read_settings(Path(project_folder) / PROJECT_SETTINGS_FILE)
    check_project_settings(settings)
    return settings


# The register settings, every one of which must be given, each with what it names, for the message of a fault.
REGISTER_SETTINGS = {
    "run": "the name of a run of the project's Snowflake experiment",
    "model_name": "a model name",
    "version_name": "a version name",
}


def check_register_settings(settings: dict) -> None:
    """Check the register stage's settings and return nothing; raise an error at the first fault.

    The error is one line that names the setting: a ValueError for an
    unknown or a missing setting, a TypeError for a value that is not text,
    or is empty, and a ValueError for one that is not a plain Snowflake name
    (``_check_plain_name``), so a fault is found before a job is submitted.
    """
    _check_names(settings, dict.fromkeys(REGISTER_SETTINGS, True), "", "register")
    for name, what in REGISTER_SETTINGS.items():
        _check_name(settings[name], name, what)
        _check_plain_name(settings[name], name)


def _check_plain_name(value: str, name: str) -> None:
    """Raise a ValueError naming the setting unless its value is a plain Snowflake name.

    A plain name is ASCII letters, digits and underscores, and does not
    start with a digit, such as ``CUSTOMER_CHURN`` or ``V1``. Snowflake
    reads it in upper case, as a run's name is written.
    """
    if not (value.isascii() and value.replace("_", "").isalnum() and not value[0].isdigit()):
        raise ValueError(
            f"Setting {name!r} must be a plain Snowflake name: letters, digits and underscores, "
            f"not starting with a digit, not {value!r}."
        )
