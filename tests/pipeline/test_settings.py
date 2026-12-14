"""Experiment settings files are read into a plain dict and checked by one function."""

import copy
import re

import pytest

from at_ds_toolkit import pipeline

from data.pipeline_settings import EXPERIMENT, EXPERIMENT_YAML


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


# --- check_experiment_settings: values ---------------------------------------


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(algorithm="xgboost"), "Setting 'algorithm' must be one of 'lightgbm', not 'xgboost'."),
        (
            changed(main_metric="accuracy"),
            (
                "Setting 'main_metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', 'average_precision', "
                "'baseline', 'mean_prediction', not 'accuracy'."
            ),
        ),
        (
            changed(main_metric="precision_at_0.5", thresholds=[0.3]),
            (
                "Setting 'main_metric' must be one of 'auc', 'gini', 'ks', 'log_loss', 'brier_score', 'average_precision', "
                "'baseline', 'mean_prediction', 'precision_at_0.3', 'recall_at_0.3', not 'precision_at_0.5'."
            ),
        ),
        (changed(thresholds=[0.5, 1]), "Setting 'thresholds' must hold numbers above 0 and below 1, not 1."),
        (changed(thresholds=[0.0]), "Setting 'thresholds' must hold numbers above 0 and below 1, not 0.0."),
        (changed(thresholds=[0.5, 0.2, 0.5]), "Setting 'thresholds' names 0.5 twice."),
        (changed(min_segment_rows=0), "Setting 'min_segment_rows' must be 1 or more, not 0."),
        (changed(treatment=["categories", "scale"]), "Setting 'treatment' must list only 'categories', not 'scale'."),
        (split_changed(method="dates"), "Setting 'split.method' must be one of 'random', not 'dates'."),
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


# --- check_experiment_settings: thresholds, segments and the main metric -----


def test_check_experiment_settings_accepts_thresholds_segments_and_a_minimum_of_rows_for_a_segment():
    pipeline.check_experiment_settings(changed(thresholds=[0.5, 0.25], segments=["plan", "region"], min_segment_rows=1))


def test_check_experiment_settings_accepts_no_segments_and_no_thresholds():
    pipeline.check_experiment_settings(changed(thresholds=[], segments=[]))


@pytest.mark.parametrize("main_metric", ["gini", "ks", "brier_score", "average_precision", "mean_prediction"])
def test_check_experiment_settings_accepts_any_metric_of_the_metrics_table_as_the_main_metric(main_metric):
    pipeline.check_experiment_settings(changed(main_metric=main_metric))


@pytest.mark.parametrize("main_metric", ["precision_at_0.5", "recall_at_0.25"])
def test_check_experiment_settings_accepts_precision_or_recall_at_a_threshold_named_as_the_main_metric(main_metric):
    pipeline.check_experiment_settings(changed(main_metric=main_metric, thresholds=[0.5, 0.25]))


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
