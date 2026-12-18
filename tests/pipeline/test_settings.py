"""Experiment settings files are read into a plain dict and checked by one function."""

import copy
import re
from datetime import date, datetime

import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.settings import CALIBRATION_METHODS, read_project_settings

from data.pipeline_settings import (
    DATE_SPLIT,
    DATE_SPLIT_YAML,
    EXPERIMENT,
    EXPERIMENT_YAML,
    LOGISTIC,
    NOT_UPPER_CASE_TABLES,
    SCORECARD_EXPERIMENT,
    UPPER_CASE_TABLES,
    not_upper_case_table_message,
)


def changed(**settings) -> dict:
    """A deep copy of EXPERIMENT with the settings given replaced."""
    result = copy.deepcopy(EXPERIMENT)
    result.update(settings)
    return result


def without(name: str) -> dict:
    """A deep copy of EXPERIMENT without the setting name."""
    result = copy.deepcopy(EXPERIMENT)
    del result[name]
    return result


def split_changed(**split) -> dict:
    """A deep copy of EXPERIMENT with the split settings given replaced."""
    result = copy.deepcopy(EXPERIMENT)
    result["split"].update(split)
    return result


def dates_split(**split) -> dict:
    """A deep copy of EXPERIMENT split by the dates of signup_date, its split settings those of DATE_SPLIT and split."""
    result = copy.deepcopy(EXPERIMENT)
    result["date"] = "signup_date"
    result["split"] = copy.deepcopy(DATE_SPLIT) | split
    return result


def sampled_split(**split) -> dict:
    """dates_split with the validation rows a sample of the training range, by the split seed 11 and a rate of 0.25."""
    return dates_split(**({"validation": "sample", "seed": 11, "validation_rate": 0.25} | split))


def dates_split_without(name: str) -> dict:
    """dates_split, or sampled_split for its seed and validation_rate, without the split setting name."""
    result = sampled_split() if name in ["seed", "validation_rate"] else dates_split()
    del result["split"][name]
    return result


# --- read_settings -----------------------------------------------------------


def test_read_settings_reads_a_settings_file_into_a_plain_dict(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(EXPERIMENT_YAML, encoding="utf-8")

    assert pipeline.read_settings(path) == EXPERIMENT


def test_read_settings_takes_the_path_as_text_too(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(EXPERIMENT_YAML, encoding="utf-8")

    assert pipeline.read_settings(str(path)) == EXPERIMENT


@pytest.mark.parametrize("text", ["", "- table\n- target\n", "just a line\n"])
def test_read_settings_says_a_file_must_hold_a_mapping_of_settings(tmp_path, text):
    path = tmp_path / "base.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(TypeError, match=r"^Settings file .*base\.yaml must hold a mapping of settings\.$"):
        pipeline.read_settings(path)


# --- check_experiment_settings: names ----------------------------------------


def test_check_experiment_settings_accepts_a_whole_experiment():
    pipeline.check_experiment_settings(copy.deepcopy(EXPERIMENT))


def test_check_experiment_settings_accepts_a_split_by_another_column():
    pipeline.check_experiment_settings(split_changed(by="household_id"))


def test_check_experiment_settings_names_an_unknown_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'tabel'\.$"):
        pipeline.check_experiment_settings(changed(tabel="CHURN"))


def test_check_experiment_settings_names_an_unknown_split_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'split\.sed'\.$"):
        pipeline.check_experiment_settings(split_changed(sed=3))


@pytest.mark.parametrize(
    "name",
    ["table", "target", "key", "features", "seed", "split", "algorithm", "treatment", "hyperparameters", "main_metric"],
)
def test_check_experiment_settings_names_a_missing_setting(name):
    with pytest.raises(ValueError, match=rf"^Missing experiment setting '{name}'\.$"):
        pipeline.check_experiment_settings(without(name))


@pytest.mark.parametrize("name", ["method", "seed", "test_rate", "validation_rate"])
def test_check_experiment_settings_names_a_missing_split_setting(name):
    settings = copy.deepcopy(EXPERIMENT)
    del settings["split"][name]

    with pytest.raises(ValueError, match=rf"^Missing experiment setting 'split\.{name}'\.$"):
        pipeline.check_experiment_settings(settings)


def test_check_experiment_settings_says_the_split_is_a_mapping():
    with pytest.raises(TypeError, match=r"^Setting 'split' must be a mapping, not 'random'\.$"):
        pipeline.check_experiment_settings(changed(split="random"))


def test_check_experiment_settings_says_the_hyperparameters_are_a_mapping():
    with pytest.raises(TypeError, match=r"^Setting 'hyperparameters' must be a mapping, not \[1, 2\]\.$"):
        pipeline.check_experiment_settings(changed(hyperparameters=[1, 2]))


# --- check_experiment_settings: table ----------------------------------------


@pytest.mark.parametrize("table", NOT_UPPER_CASE_TABLES)
def test_check_experiment_settings_refuses_a_table_that_is_not_upper_case_in_one_line_naming_it_and_the_name(table):
    with pytest.raises(ValueError, match=not_upper_case_table_message("table", table)):
        pipeline.check_experiment_settings(changed(table=table))


@pytest.mark.parametrize("table", UPPER_CASE_TABLES)
def test_check_experiment_settings_accepts_an_upper_case_table(table):
    pipeline.check_experiment_settings(changed(table=table))


@pytest.mark.parametrize("table", [None, ""])
def test_check_experiment_settings_says_the_table_is_a_table_name(table):
    with pytest.raises(TypeError, match="^" + re.escape(f"Setting 'table' must be a table name, not {table!r}.") + "$"):
        pipeline.check_experiment_settings(changed(table=table))


# --- check_experiment_settings: values ---------------------------------------


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            changed(algorithm="xgboost"),
            "Setting 'algorithm' must be one of 'lightgbm', 'logistic', 'woe', 'iv', 'scorecard', not 'xgboost'.",
        ),
        (
            changed(main_metric="accuracy", top_shares=[]),
            (
                "Setting 'main_metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', 'average_precision', "
                "'baseline', 'mean_prediction', 'accuracy_always_no', 'ece', 'target_rate_rises', not 'accuracy'."
            ),
        ),
        (
            changed(main_metric="precision_at_0.5", thresholds=[0.3], top_shares=[]),
            (
                "Setting 'main_metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', 'average_precision', "
                "'baseline', 'mean_prediction', 'accuracy_always_no', 'ece', 'target_rate_rises', 'precision_at_0.3', "
                "'recall_at_0.3', 'f1_at_0.3', 'accuracy_at_0.3', not 'precision_at_0.5'."
            ),
        ),
        (changed(thresholds=[0.5, 1]), "Setting 'thresholds' must hold numbers above 0 and below 1, not 1."),
        (changed(thresholds=[0.0]), "Setting 'thresholds' must hold numbers above 0 and below 1, not 0.0."),
        (changed(thresholds=[0.5, 0.2, 0.5]), "Setting 'thresholds' names 0.5 twice."),
        (changed(top_shares=[0.1, 1]), "Setting 'top_shares' must hold numbers above 0 and below 1, not 1."),
        (changed(top_shares=[0.0]), "Setting 'top_shares' must hold numbers above 0 and below 1, not 0.0."),
        (changed(top_shares=[0.1, 0.05, 0.1]), "Setting 'top_shares' names 0.1 twice."),
        (
            changed(main_metric="lift_top_0.3", top_shares=[0.1]),
            (
                "Setting 'main_metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', 'average_precision', "
                "'baseline', 'mean_prediction', 'accuracy_always_no', 'ece', 'target_rate_rises', 'lift_top_0.1', "
                "'capture_rate_top_0.1', not 'lift_top_0.3'."
            ),
        ),
        (changed(min_segment_rows=0), "Setting 'min_segment_rows' must be 1 or more, not 0."),
        (
            changed(treatment=["categories", "clip"]),
            "Setting 'treatment' must list only 'categories', 'impute', 'scale', 'one_hot', 'woe', not 'clip'.",
        ),
        (split_changed(method="weekly"), "Setting 'split.method' must be one of 'random', 'dates', not 'weekly'."),
        (changed(features=[]), "Setting 'features' must list one or more column names, not none."),
        (split_changed(test_rate=0), "Setting 'split.test_rate' must be above 0 and below 1, not 0."),
        (split_changed(test_rate=1), "Setting 'split.test_rate' must be above 0 and below 1, not 1."),
        (split_changed(validation_rate=1.5), "Setting 'split.validation_rate' must be above 0 and below 1, not 1.5."),
        (
            changed(hyperparameters={"n_estimators": 20, "random_state": 3}),
            "Hyperparameter 'random_state' must not be given: the seed comes from the setting 'seed'.",
        ),
        (
            changed(hyperparameters={"seed": 3}),
            "Hyperparameter 'seed' must not be given: the seed comes from the setting 'seed'.",
        ),
    ],
)
def test_check_experiment_settings_names_a_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(treatment="categories"), "Setting 'treatment' must be a list, not 'categories'."),
        (changed(features="tenure_months"), "Setting 'features' must be a list of column names, not 'tenure_months'."),
        (changed(features=["tenure_months", 3]), "Setting 'features' must be a list of column names, not ['tenure_mon"),
        (changed(seed="7"), "Setting 'seed' must be a whole number, not '7'."),
        (changed(seed=True), "Setting 'seed' must be a whole number, not True."),
        (split_changed(seed=1.5), "Setting 'split.seed' must be a whole number, not 1.5."),
        (split_changed(validation_rate="0.2"), "Setting 'split.validation_rate' must be a number, not '0.2'."),
        (changed(thresholds=0.5), "Setting 'thresholds' must be a list of numbers, not 0.5."),
        (changed(thresholds=[0.5, "0.7"]), "Setting 'thresholds' must be a list of numbers, not [0.5, '0.7']."),
        (changed(thresholds=[True]), "Setting 'thresholds' must be a list of numbers, not [True]."),
        (changed(top_shares=0.1), "Setting 'top_shares' must be a list of numbers, not 0.1."),
        (changed(top_shares=[0.1, "0.25"]), "Setting 'top_shares' must be a list of numbers, not [0.1, '0.25']."),
        (changed(top_shares=[True]), "Setting 'top_shares' must be a list of numbers, not [True]."),
        (changed(segments="plan"), "Setting 'segments' must be a list of column names, not 'plan'."),
        (changed(segments=["plan", 3]), "Setting 'segments' must be a list of column names, not ['plan', 3]."),
        (changed(min_segment_rows=30.0), "Setting 'min_segment_rows' must be a whole number, not 30.0."),
    ],
)
def test_check_experiment_settings_names_a_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message)):
        pipeline.check_experiment_settings(settings)


def test_check_experiment_settings_accepts_no_treatment_steps():
    pipeline.check_experiment_settings(changed(treatment=[]))


# --- check_experiment_settings: treatment steps and their settings ----------


def test_check_experiment_settings_accepts_logistic_regression_with_impute_scale_and_one_hot():
    pipeline.check_experiment_settings(changed(algorithm="logistic", treatment=["impute", "scale", "one_hot"]))


def test_check_experiment_settings_accepts_a_steps_own_settings_under_its_name_in_treatment_settings():
    pipeline.check_experiment_settings(changed(treatment_settings={"one_hot": {"top_n": 5}}))


def test_check_experiment_settings_accepts_settings_of_a_step_the_treatment_does_not_list():
    pipeline.check_experiment_settings(changed(treatment=[], treatment_settings={"one_hot": {"top_n": 5}}))


@pytest.mark.parametrize(
    ("treatment_settings", "message"),
    [
        ({"scale": {"top_n": 5}}, "Unknown experiment setting 'treatment_settings.scale'."),
        ({"one_hot": {"top": 5}}, "Unknown experiment setting 'treatment_settings.one_hot.top'."),
        ({"one_hot": {"top_n": 0}}, "Setting 'treatment_settings.one_hot.top_n' must be 1 or more, not 0."),
    ],
)
def test_check_experiment_settings_names_a_treatment_setting_it_does_not_allow(treatment_settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(changed(treatment_settings=treatment_settings))


@pytest.mark.parametrize(
    ("treatment_settings", "message"),
    [
        (["one_hot"], "Setting 'treatment_settings' must be a mapping, not ['one_hot']."),
        ({"one_hot": 5}, "Setting 'treatment_settings.one_hot' must be a mapping, not 5."),
        ({"one_hot": {"top_n": 2.5}}, "Setting 'treatment_settings.one_hot.top_n' must be a whole number, not 2.5."),
    ],
)
def test_check_experiment_settings_names_a_treatment_setting_of_the_wrong_type(treatment_settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(changed(treatment_settings=treatment_settings))


# --- check_experiment_settings: thresholds, segments and the main metric -----


def test_check_experiment_settings_accepts_thresholds_segments_and_a_minimum_of_rows_for_a_segment():
    pipeline.check_experiment_settings(changed(thresholds=[0.5, 0.25], segments=["plan", "region"], min_segment_rows=1))


def test_check_experiment_settings_accepts_no_segments_and_no_thresholds():
    pipeline.check_experiment_settings(changed(thresholds=[], segments=[]))


@pytest.mark.parametrize(
    "main_metric",
    [
        "gini",
        "ks",
        "brier_score",
        "average_precision",
        "ece",
        "target_rate_rises",
    ],
)
def test_check_experiment_settings_accepts_any_metric_of_the_metrics_table_with_a_direction_as_the_main_metric(
    main_metric,
):
    pipeline.check_experiment_settings(changed(main_metric=main_metric))


@pytest.mark.parametrize("main_metric", ["baseline", "mean_prediction", "accuracy_always_no"])
def test_check_experiment_settings_refuses_a_main_metric_with_no_direction_in_one_line_naming_the_setting(
    main_metric,
):
    message = (
        f"Setting 'main_metric' must be a metric for which higher, or lower, is better, not {main_metric!r}, "
        "which only describes the rows."
    )
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(changed(main_metric=main_metric))


@pytest.mark.parametrize("main_metric", ["precision_at_0.5", "recall_at_0.25", "f1_at_0.5", "accuracy_at_0.25"])
def test_check_experiment_settings_accepts_a_metric_at_a_threshold_named_as_the_main_metric(main_metric):
    pipeline.check_experiment_settings(changed(main_metric=main_metric, thresholds=[0.5, 0.25]))


@pytest.mark.parametrize("main_metric", ["lift_top_0.01", "capture_rate_top_0.1", "lift_top_0.25"])
def test_check_experiment_settings_accepts_the_lift_or_capture_rate_at_a_default_top_share_as_the_main_metric(
    main_metric,
):
    pipeline.check_experiment_settings(changed(main_metric=main_metric))


def test_check_experiment_settings_accepts_the_lift_or_capture_rate_at_a_top_share_the_settings_name():
    pipeline.check_experiment_settings(changed(main_metric="lift_top_0.3", top_shares=[0.3, 0.02]))
    pipeline.check_experiment_settings(changed(main_metric="capture_rate_top_0.02", top_shares=[0.3, 0.02]))


def test_check_experiment_settings_accepts_no_top_shares():
    pipeline.check_experiment_settings(changed(top_shares=[]))


def test_check_experiment_settings_refuses_a_top_share_metric_once_top_shares_leaves_its_share_out():
    with pytest.raises(ValueError, match=r"^Setting 'main_metric' must be one of .*, not 'lift_top_0\.1'\.$"):
        pipeline.check_experiment_settings(changed(main_metric="lift_top_0.1", top_shares=[0.05]))


# --- check_experiment_settings: the split by dates -----------------------------------------------------------------


def test_check_experiment_settings_accepts_a_split_by_dates_with_a_validation_range():
    pipeline.check_experiment_settings(dates_split())


def test_check_experiment_settings_accepts_a_split_by_dates_with_validation_rows_sampled():
    pipeline.check_experiment_settings(sampled_split())


def test_check_experiment_settings_accepts_a_sample_by_another_column():
    pipeline.check_experiment_settings(sampled_split(by="household_id"))


def test_check_experiment_settings_accepts_ranges_that_meet_without_overlapping():
    split = {"train": [date(2023, 1, 1), date(2023, 1, 31)], "test": [date(2023, 2, 1), date(2023, 2, 1)]}

    pipeline.check_experiment_settings(sampled_split(**split))


def test_check_experiment_settings_accepts_a_date_column_with_a_random_split():
    pipeline.check_experiment_settings(changed(date="signup_date"))


def test_check_experiment_settings_says_a_split_by_dates_needs_the_date_setting():
    settings = dates_split()
    del settings["date"]

    with pytest.raises(ValueError, match=r"^Missing experiment setting 'date': split\.method 'dates' reads it\.$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize("name", ["train", "test", "validation", "seed", "validation_rate"])
def test_check_experiment_settings_names_a_missing_setting_of_the_split_by_dates(name):
    with pytest.raises(ValueError, match=rf"^Missing experiment setting 'split\.{name}'\.$"):
        pipeline.check_experiment_settings(dates_split_without(name))


@pytest.mark.parametrize(
    ("settings", "name"),
    [
        (dates_split(test_rate=0.2), "test_rate"),
        (sampled_split(test_rate=0.2), "test_rate"),
        (dates_split(validation_rate=0.2), "validation_rate"),
        (dates_split(seed=11), "seed"),
        (dates_split(by="household_id"), "by"),
        (split_changed(train=[date(2023, 1, 1), date(2023, 6, 30)]), "train"),
        (split_changed(validation="sample"), "validation"),
    ],
)
def test_check_experiment_settings_names_a_split_setting_of_the_other_method_as_unknown(settings, name):
    with pytest.raises(ValueError, match=rf"^Unknown experiment setting 'split\.{name}'\.$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("split", "message"),
    [
        (
            {"test": [date(2023, 6, 30), date(2023, 8, 31)]},
            "Date ranges 'split.train' (2023-01-01 to 2023-06-30) and 'split.test' (2023-06-30 to 2023-08-31) overlap.",
        ),
        (
            {"validation": [date(2023, 6, 1), date(2023, 7, 31)]},
            (
                "Date ranges 'split.train' (2023-01-01 to 2023-06-30) and 'split.validation' (2023-06-01 to 2023-07-31) "
                "overlap."
            ),
        ),
        (
            {"validation": [date(2023, 7, 1), date(2023, 9, 30)]},
            (
                "Date ranges 'split.test' (2023-08-01 to 2023-08-31) and 'split.validation' (2023-07-01 to 2023-09-30) "
                "overlap."
            ),
        ),
    ],
)
def test_check_experiment_settings_says_two_date_ranges_overlap(split, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(dates_split(**split))


def test_check_experiment_settings_says_a_date_range_ends_before_it_starts():
    message = "Setting 'split.test' must end on or after its first day, not run from 2023-08-31 to 2023-08-01."

    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(dates_split(test=[date(2023, 8, 31), date(2023, 8, 1)]))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (dates_split(train="2023-01-01"), "Setting 'split.train' must be a list of two dates, its first and last day"),
        (dates_split(train=[date(2023, 1, 1)]), "Setting 'split.train' must be a list of two dates"),
        (
            dates_split(test=[date(2023, 8, 1), date(2023, 8, 15), date(2023, 8, 31)]),
            "Setting 'split.test' must be a list of two dates",
        ),
        (dates_split(test=["2023-08-01", "2023-08-31"]), "Setting 'split.test' must be a list of two dates"),
        (
            dates_split(test=[datetime(2023, 8, 1, 9, 0), date(2023, 8, 31)]),
            "Setting 'split.test' must be a list of two dates",
        ),
        (dates_split(validation=7), "Setting 'split.validation' must be a list of two dates"),
        (sampled_split(seed="11"), "Setting 'split.seed' must be a whole number, not '11'."),
        (sampled_split(validation_rate="0.2"), "Setting 'split.validation_rate' must be a number, not '0.2'."),
    ],
)
def test_check_experiment_settings_names_a_split_by_dates_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message)):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            dates_split(validation="samples"),
            "Setting 'split.validation' must be a list of two dates or 'sample', not 'samples'.",
        ),
        (sampled_split(validation_rate=0), "Setting 'split.validation_rate' must be above 0 and below 1, not 0."),
    ],
)
def test_check_experiment_settings_names_a_split_by_dates_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


def test_read_settings_reads_the_days_of_a_split_by_dates_as_dates(tmp_path):
    path = tmp_path / "dates.yaml"
    path.write_text(DATE_SPLIT_YAML, encoding="utf-8")

    assert pipeline.read_settings(path) == {"split": DATE_SPLIT}


# --- check_experiment_settings: early stopping and monotonic directions ------


def test_check_experiment_settings_accepts_early_stopping_rounds_and_monotonic_directions():
    pipeline.check_experiment_settings(changed(early_stopping_rounds=50, monotonic={"tenure_months": -1}))


def test_check_experiment_settings_names_a_feature_of_monotonic_that_is_not_a_listed_feature():
    with pytest.raises(ValueError, match=r"^Feature 'income' of the setting 'monotonic' is not a listed feature\.$"):
        pipeline.check_experiment_settings(changed(monotonic={"tenure_months": 1, "income": 1}))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(monotonic={"tenure_months": 0}), "Setting 'monotonic.tenure_months' must be 1 or -1, not 0."),
        (changed(monotonic={"tenure_months": 2}), "Setting 'monotonic.tenure_months' must be 1 or -1, not 2."),
        (changed(monotonic={"tenure_months": True}), "Setting 'monotonic.tenure_months' must be 1 or -1, not True."),
        (changed(early_stopping_rounds=0), "Setting 'early_stopping_rounds' must be 1 or more, not 0."),
    ],
)
def test_check_experiment_settings_names_a_direction_or_a_number_of_rounds_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(monotonic=["tenure_months"]), "Setting 'monotonic' must be a mapping, not ['tenure_months']."),
        (changed(early_stopping_rounds=10.0), "Setting 'early_stopping_rounds' must be a whole number, not 10.0."),
    ],
)
def test_check_experiment_settings_names_a_monotonic_or_rounds_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


# --- check_experiment_settings: the woe step and the WoE and IV models -------


# The start of the line that says bucket edges given for tenure_months are not allowed.
EDGES_RULE = "Setting 'treatment_settings.woe.edges' must give 'tenure_months' two or more edges, each above the one before, not "


def woe_changed(**woe) -> dict:
    """A deep copy of EXPERIMENT with the woe step's settings given under treatment_settings."""
    return changed(treatment=["woe"], treatment_settings={"woe": woe})


@pytest.mark.parametrize("algorithm", ["woe", "iv"])
def test_check_experiment_settings_accepts_the_woe_and_iv_models_after_the_woe_step(algorithm):
    pipeline.check_experiment_settings(changed(algorithm=algorithm, treatment=["categories", "woe"]))


def test_check_experiment_settings_accepts_the_woe_steps_own_settings():
    pipeline.check_experiment_settings(woe_changed(n_buckets=5, top_n=3, edges={"tenure_months": [0, 12, 24.5]}))


def test_check_experiment_settings_accepts_empty_treatment_settings():
    pipeline.check_experiment_settings(changed(treatment_settings={}))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            changed(algorithm="woe", treatment=["categories"]),
            "Algorithm 'woe' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (
            changed(algorithm="iv", treatment=["woe", "categories"]),
            "Algorithm 'iv' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (
            changed(algorithm="woe", treatment=[]),
            "Algorithm 'woe' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (woe_changed(buckets=5), "Unknown experiment setting 'treatment_settings.woe.buckets'."),
        (woe_changed(n_buckets=0), "Setting 'treatment_settings.woe.n_buckets' must be 1 or more, not 0."),
        (woe_changed(top_n=-1), "Setting 'treatment_settings.woe.top_n' must be 1 or more, not -1."),
        (woe_changed(edges={"tenure_months": [0]}), EDGES_RULE + "[0]."),
        (woe_changed(edges={"tenure_months": [0, 12, 12]}), EDGES_RULE + "[0, 12, 12]."),
    ],
)
def test_check_experiment_settings_names_a_woe_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(treatment_settings=["woe"]), "Setting 'treatment_settings' must be a mapping, not ['woe']."),
        (changed(treatment_settings={"woe": 5}), "Setting 'treatment_settings.woe' must be a mapping, not 5."),
        (woe_changed(n_buckets=2.5), "Setting 'treatment_settings.woe.n_buckets' must be a whole number, not 2.5."),
        (woe_changed(edges=[0, 12]), "Setting 'treatment_settings.woe.edges' must be a mapping, not [0, 12]."),
        (
            woe_changed(edges={"tenure_months": 12}),
            "Setting 'treatment_settings.woe.edges' must give 'tenure_months' a list of numbers, not 12.",
        ),
        (
            woe_changed(edges={"tenure_months": [0, "12"]}),
            "Setting 'treatment_settings.woe.edges' must give 'tenure_months' a list of numbers, not [0, '12'].",
        ),
    ],
)
def test_check_experiment_settings_names_a_woe_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


# --- check_experiment_settings: tuning ---------------------------------------

# A tune section that tunes one integer and one number hyperparameter.
TUNE = {
    "metric": "auc",
    "trials": 30,
    "search": "random",
    "ranges": {"num_leaves": [15, 255], "learning_rate": [0.01, 0.2]},
}


def tune_changed(**tune) -> dict:
    """A deep copy of EXPERIMENT with the tune section TUNE, with the tune settings given replaced."""
    return changed(tune=copy.deepcopy(TUNE) | tune)


def test_check_experiment_settings_accepts_a_tune_section():
    pipeline.check_experiment_settings(tune_changed())


@pytest.mark.parametrize("metric", ["auc", "gini", "ks", "log_loss", "brier_score", "average_precision"])
def test_check_experiment_settings_accepts_each_tune_metric(metric):
    pipeline.check_experiment_settings(tune_changed(metric=metric))


def test_check_experiment_settings_accepts_a_bayesian_search_and_a_range_whose_low_is_its_high():
    pipeline.check_experiment_settings(tune_changed(search="bayes", ranges={"num_leaves": [31, 31]}))


def test_check_experiment_settings_names_an_unknown_or_a_missing_tune_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'tune\.metirc'\.$"):
        pipeline.check_experiment_settings(tune_changed(metirc="auc"))
    tune = copy.deepcopy(TUNE)
    del tune["trials"]
    with pytest.raises(ValueError, match=r"^Missing experiment setting 'tune\.trials'\.$"):
        pipeline.check_experiment_settings(changed(tune=tune))


@pytest.mark.parametrize("algorithm", ["woe", "iv"])
def test_check_experiment_settings_says_an_algorithm_with_nothing_to_tune_takes_no_tune_section(algorithm):
    settings = tune_changed() | {"algorithm": algorithm, "treatment": ["woe"]}

    message = f"Algorithm {algorithm!r} has nothing to tune: leave out the setting 'tune'."
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            tune_changed(metric="baseline"),
            (
                "Setting 'tune.metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', "
                "'average_precision', not 'baseline'."
            ),
        ),
        (
            tune_changed(metric="lift_top_0.1"),
            (
                "Setting 'tune.metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', "
                "'average_precision', not 'lift_top_0.1'."
            ),
        ),
        (
            tune_changed(metric="capture_rate_top_0.1"),
            (
                "Setting 'tune.metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', "
                "'average_precision', not 'capture_rate_top_0.1'."
            ),
        ),
        (tune_changed(search="grid"), "Setting 'tune.search' must be one of 'random', 'bayes', not 'grid'."),
        (tune_changed(trials=0), "Setting 'tune.trials' must be 1 or more, not 0."),
        (tune_changed(ranges={}), "Setting 'tune.ranges' must give a range for one or more hyperparameters, not none."),
        (
            tune_changed(ranges={"num_leaves": [255, 15]}),
            "Setting 'tune.ranges.num_leaves' must have its low no higher than its high, not [255, 15].",
        ),
        (
            tune_changed(ranges={"random_state": [1, 9]}),
            "Hyperparameter 'random_state' must not be tuned: the seed comes from the setting 'seed'.",
        ),
    ],
)
def test_check_experiment_settings_names_a_tune_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize("metric", ["lift_top_0.1", "ece", "target_rate_rises", "f1_at_0.5", "accuracy_at_0.5"])
def test_check_experiment_settings_refuses_the_metrics_main_metric_may_name_but_tuning_may_not(metric):
    settings = tune_changed(metric=metric) | {"thresholds": [0.5], "main_metric": metric}

    message = (
        "Setting 'tune.metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', "
        f"'average_precision', not {metric!r}."
    )
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(tune=["auc", 30]), "Setting 'tune' must be a mapping, not ['auc', 30]."),
        (tune_changed(trials=30.0), "Setting 'tune.trials' must be a whole number, not 30.0."),
        (tune_changed(ranges=[15, 255]), "Setting 'tune.ranges' must be a mapping, not [15, 255]."),
        (
            tune_changed(ranges={"num_leaves": [15, 63, 255]}),
            "Setting 'tune.ranges.num_leaves' must be a low and a high, two numbers, not [15, 63, 255].",
        ),
        (
            tune_changed(ranges={"num_leaves": 31}),
            "Setting 'tune.ranges.num_leaves' must be a low and a high, two numbers, not 31.",
        ),
        (
            tune_changed(ranges={"learning_rate": ["0.01", 0.2]}),
            "Setting 'tune.ranges.learning_rate' must be a low and a high, two numbers, not ['0.01', 0.2].",
        ),
        (
            tune_changed(ranges={"extra_trees": [False, True]}),
            "Setting 'tune.ranges.extra_trees' must be a low and a high, two numbers, not [False, True].",
        ),
    ],
)
def test_check_experiment_settings_names_a_tune_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


# --- check_experiment_settings: the scorecard --------------------------------

# The scorecard's three settings: 600 points at odds of 50 to 1, and 20 points to double the odds.
SCORECARD = {"base_points": 600, "base_odds": 50, "points_to_double_odds": 20}


def scorecard_changed(**scorecard) -> dict:
    """A deep copy of EXPERIMENT as a scorecard after the woe step, with the scorecard settings given replaced."""
    return changed(
        algorithm="scorecard", treatment=["woe"], hyperparameters={"C": 1.0}, scorecard=SCORECARD | scorecard
    )


def test_check_experiment_settings_accepts_a_scorecard_after_the_woe_step():
    pipeline.check_experiment_settings(scorecard_changed())


def test_check_experiment_settings_accepts_a_scorecard_whose_settings_are_numbers_with_a_point():
    pipeline.check_experiment_settings(scorecard_changed(base_points=500.5, base_odds=0.5, points_to_double_odds=40.0))


def test_check_experiment_settings_accepts_a_tuned_scorecard():
    pipeline.check_experiment_settings(
        scorecard_changed() | {"tune": copy.deepcopy(TUNE) | {"ranges": {"C": [0.1, 10.0]}}}
    )


def test_check_experiment_settings_leaves_the_scorecard_settings_of_another_algorithm_alone():
    pipeline.check_experiment_settings(changed(scorecard=copy.deepcopy(SCORECARD)))


def test_check_experiment_settings_names_an_unknown_or_a_missing_scorecard_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'scorecard\.base_point'\.$"):
        pipeline.check_experiment_settings(scorecard_changed(base_point=600))
    settings = scorecard_changed()
    del settings["scorecard"]["base_odds"]
    with pytest.raises(ValueError, match=r"^Missing experiment setting 'scorecard\.base_odds'\.$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            changed(algorithm="scorecard", treatment=["categories"], scorecard=SCORECARD),
            "Algorithm 'scorecard' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (
            changed(algorithm="scorecard", treatment=["woe", "scale"], scorecard=SCORECARD),
            "Algorithm 'scorecard' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (
            changed(algorithm="scorecard", treatment=["woe"]),
            "Missing experiment setting 'scorecard': algorithm 'scorecard' reads it.",
        ),
        (scorecard_changed(base_odds=0), "Setting 'scorecard.base_odds' must be above 0, not 0."),
        (scorecard_changed(base_odds=-2.5), "Setting 'scorecard.base_odds' must be above 0, not -2.5."),
        (
            scorecard_changed(points_to_double_odds=0),
            "Setting 'scorecard.points_to_double_odds' must be above 0, not 0.",
        ),
    ],
)
def test_check_experiment_settings_names_a_scorecard_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(scorecard=[600, 50, 20]), "Setting 'scorecard' must be a mapping, not [600, 50, 20]."),
        (scorecard_changed(base_points="600"), "Setting 'scorecard.base_points' must be a number, not '600'."),
        (scorecard_changed(base_odds=True), "Setting 'scorecard.base_odds' must be a number, not True."),
        (
            scorecard_changed(points_to_double_odds=None),
            "Setting 'scorecard.points_to_double_odds' must be a number, not None.",
        ),
    ],
)
def test_check_experiment_settings_names_a_scorecard_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


# --- calibrate and calibration_method ----------------------------------------


@pytest.mark.parametrize("method", CALIBRATION_METHODS)
def test_check_experiment_settings_accepts_calibration_on_with_either_method(method):
    pipeline.check_experiment_settings(changed(calibrate=True, calibration_method=method))


def test_check_experiment_settings_accepts_calibration_on_without_a_method_and_off_with_one():
    pipeline.check_experiment_settings(changed(calibrate=True))
    pipeline.check_experiment_settings(changed(calibrate=False, calibration_method="isotonic"))


def test_check_experiment_settings_names_a_calibration_method_it_does_not_allow():
    message = "Setting 'calibration_method' must be one of 'sigmoid', 'isotonic', not 'platt'."
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(changed(calibrate=True, calibration_method="platt"))


# A whole experiment of each algorithm the settings allow.
EXPERIMENT_OF = {
    "lightgbm": EXPERIMENT,
    "logistic": LOGISTIC,
    "woe": EXPERIMENT | {"algorithm": "woe", "treatment": ["woe"]},
    "iv": EXPERIMENT | {"algorithm": "iv", "treatment": ["woe"]},
    "scorecard": SCORECARD_EXPERIMENT,
}


@pytest.mark.parametrize("algorithm", ["woe", "iv", "scorecard"])
def test_check_experiment_settings_refuses_calibration_for_the_woe_iv_and_scorecard_models(algorithm):
    settings = copy.deepcopy(EXPERIMENT_OF[algorithm]) | {"calibrate": True}
    message = (
        f"Setting 'calibrate' cannot be true for algorithm {algorithm!r}: "
        "only 'lightgbm', 'logistic' can be calibrated."
    )
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize("algorithm", ["lightgbm", "logistic", "woe", "iv", "scorecard"])
def test_check_experiment_settings_accepts_calibration_off_or_left_out_for_every_algorithm(algorithm):
    pipeline.check_experiment_settings(copy.deepcopy(EXPERIMENT_OF[algorithm]))
    pipeline.check_experiment_settings(copy.deepcopy(EXPERIMENT_OF[algorithm]) | {"calibrate": False})


def test_check_experiment_settings_accepts_calibration_on_for_the_logistic_regression():
    pipeline.check_experiment_settings(copy.deepcopy(LOGISTIC) | {"calibrate": True, "calibration_method": "isotonic"})


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_check_experiment_settings_says_calibrate_is_true_or_false(value):
    message = f"Setting 'calibrate' must be true or false, not {value!r}."
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(changed(calibrate=value))


# --- the project settings ------------------------------------------------------

# A whole project settings file's settings.
PROJECT = {
    "database": "AT_DS_TOOLKIT",
    "schema": "PIPELINE",
    "source_database": "DEVELOP",
    "compute_pool": "AT_DS_TOOLKIT_POOL",
    "snowflake_stage": "CUSTOMER_CHURN_JOBS",
    "runtime": "3.1",
    "snowflake_experiment": "CUSTOMER_CHURN",
    "keep_rows": "tables",
}


def test_check_project_settings_accepts_a_whole_project():
    pipeline.check_project_settings(dict(PROJECT))


@pytest.mark.parametrize("value", ["tables", "temporary_tables"])
def test_keep_rows_may_be_tables_or_temporary_tables(value):
    pipeline.check_project_settings(PROJECT | {"keep_rows": value})


@pytest.mark.parametrize("value", ["table", "TABLES", "", None, True])
def test_keep_rows_of_any_other_value_is_refused_with_the_three_it_allows(value):
    message = f"Setting 'keep_rows' must be one of 'tables', 'temporary_tables', 'none', not {value!r}."

    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_project_settings(PROJECT | {"keep_rows": value})


def test_keep_rows_none_is_refused_with_one_line_until_it_is_built():
    with pytest.raises(ValueError) as refused:
        pipeline.check_project_settings(PROJECT | {"keep_rows": "none"})

    assert str(refused.value) == (
        "Setting 'keep_rows' cannot be 'none' yet: writing no table is not built, so give 'tables' or 'temporary_tables'."
    )


@pytest.mark.parametrize("name", ["password", "account", "databse"])
def test_check_project_settings_names_an_unknown_setting_so_no_credential_can_be_given(name):
    with pytest.raises(ValueError, match=rf"^Unknown project setting {name!r}\.$"):
        pipeline.check_project_settings(PROJECT | {name: "x"})


@pytest.mark.parametrize("name", list(PROJECT))
def test_check_project_settings_names_a_missing_setting(name):
    settings = {key: value for key, value in PROJECT.items() if key != name}

    with pytest.raises(ValueError, match=rf"^Missing project setting {name!r}\.$"):
        pipeline.check_project_settings(settings)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("database", "", "Setting 'database' must be a database name, not ''."),
        ("schema", 3, "Setting 'schema' must be a schema name, not 3."),
        ("source_database", "", "Setting 'source_database' must be a database name, not ''."),
        ("compute_pool", None, "Setting 'compute_pool' must be a compute pool name, not None."),
        ("snowflake_stage", ["JOBS"], "Setting 'snowflake_stage' must be a Snowflake stage name, not ['JOBS']."),
        # PyYAML reads 3.1 written without quotes as a number.
        ("runtime", 3.1, "Setting 'runtime' must be a runtime version as text, such as \"3.1\", not 3.1."),
        ("snowflake_experiment", "", "Setting 'snowflake_experiment' must be a Snowflake experiment name, not ''."),
    ],
)
def test_check_project_settings_names_a_setting_of_the_wrong_type(name, value, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_project_settings(PROJECT | {name: value})


def test_read_project_settings_reads_and_checks_the_project_settings_file_of_a_project_folder(tmp_path):
    (tmp_path / "project.yaml").write_text(
        "database: DB\nschema: S\nsource_database: SOURCE\ncompute_pool: POOL\nsnowflake_stage: JOBS\nruntime: '3.1'\n"
        "snowflake_experiment: E\nkeep_rows: temporary_tables\n",
        encoding="utf-8",
    )

    assert read_project_settings(tmp_path) == {
        "database": "DB",
        "schema": "S",
        "source_database": "SOURCE",
        "compute_pool": "POOL",
        "snowflake_stage": "JOBS",
        "runtime": "3.1",
        "snowflake_experiment": "E",
        "keep_rows": "temporary_tables",
    }


def test_read_project_settings_stops_at_a_fault_of_the_file(tmp_path):
    (tmp_path / "project.yaml").write_text("database: DB\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"^Missing project setting 'schema'\.$"):
        read_project_settings(tmp_path)
