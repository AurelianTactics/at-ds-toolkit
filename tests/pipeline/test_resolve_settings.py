"""An experiment settings file may name one base file and hold only the settings that differ from it; its resolved
settings are checked and hold every default (ADR 0007)."""

import copy

import pytest
import yaml

from at_ds_toolkit import pipeline

from data.pipeline_settings import DATE_SPLIT, DATE_SPLIT_YAML, EXPERIMENT, EXPERIMENT_RESOLVED, EXPERIMENT_YAML


def resolved(tmp_path, ablation: str, base: str = EXPERIMENT_YAML) -> dict:
    """The resolved settings of the ablation's text, written beside a base file base.yaml holding the base's text."""
    (tmp_path / "base.yaml").write_text(base, encoding="utf-8")
    (tmp_path / "ablation.yaml").write_text(ablation, encoding="utf-8")
    return pipeline.resolve_experiment_settings(tmp_path / "ablation.yaml")


def expected(**settings) -> dict:
    """A deep copy of EXPERIMENT_RESOLVED, the base's resolved settings, with the settings given replaced.

    A split given replaces the whole split, ``by`` and all.
    """
    result = copy.deepcopy(EXPERIMENT_RESOLVED)
    result.update(settings)
    return result


def test_resolve_experiment_settings_reads_a_file_with_no_base_as_a_whole_experiment(tmp_path):
    (tmp_path / "base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")

    assert pipeline.resolve_experiment_settings(tmp_path / "base.yaml") == expected()


def test_resolve_experiment_settings_changes_one_hyperparameter_and_keeps_the_others(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nhyperparameters: {learning_rate: 0.05}\n")

    hyperparameters = {**EXPERIMENT["hyperparameters"], "learning_rate": 0.05}
    assert settings == expected(hyperparameters=hyperparameters)


def test_resolve_experiment_settings_changes_one_split_setting_and_keeps_the_others(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nsplit: {seed: 12}\n")

    split = {"method": "random", "seed": 12, "test_rate": 0.2, "validation_rate": 0.25, "by": "customer_id"}
    assert settings == expected(split=split)


def test_resolve_experiment_settings_takes_a_split_of_another_method_whole_in_place_of_the_base_s(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ndate: signup_date\n" + DATE_SPLIT_YAML)

    assert settings == expected(date="signup_date", split=DATE_SPLIT)


def test_resolve_experiment_settings_takes_a_split_with_another_validation_whole_in_place_of_the_base_s(tmp_path):
    sample_split = DATE_SPLIT | {"validation": "sample", "seed": 11, "validation_rate": 0.25}
    base = yaml.safe_dump(EXPERIMENT | {"date": "signup_date", "split": sample_split})

    settings = resolved(tmp_path, "base: base.yaml\n" + DATE_SPLIT_YAML, base=base)

    assert settings == expected(date="signup_date", split=DATE_SPLIT)


def test_resolve_experiment_settings_changes_the_test_rate_of_the_same_method_and_keeps_the_others(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nsplit: {method: random, test_rate: 0.3}\n")

    split = {"method": "random", "seed": 11, "test_rate": 0.3, "validation_rate": 0.25, "by": "customer_id"}
    assert settings == expected(split=split)


def test_resolve_experiment_settings_merges_a_mapping_key_by_key_at_any_depth(tmp_path):
    base = EXPERIMENT_YAML + "treatment_settings: {woe: {top_n: 5, n_buckets: 10}, one_hot: {top_n: 20}}\n"

    settings = resolved(tmp_path, "base: base.yaml\ntreatment_settings: {woe: {top_n: 3}}\n", base=base)

    assert settings == expected(treatment_settings={"woe": {"top_n": 3, "n_buckets": 10}, "one_hot": {"top_n": 20}})


def test_resolve_experiment_settings_replaces_a_list_whole(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nfeatures: [monthly_charge]\ntreatment: []\n")

    assert settings == expected(features=["monthly_charge"], treatment=[])


def test_resolve_experiment_settings_replaces_a_value_that_is_neither_a_mapping_nor_a_list(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\nmain_metric: log_loss\n")

    assert settings == expected(seed=8, main_metric="log_loss")


def test_resolve_experiment_settings_adds_a_setting_the_base_does_not_give(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nhypothesis: A second seed gives the same AUC.\nseed: 8\n")

    assert settings == expected(seed=8, hypothesis="A second seed gives the same AUC.")


def test_resolve_experiment_settings_leaves_no_base_in_the_resolved_settings(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\n")

    assert "base" not in settings


def test_resolve_experiment_settings_reads_the_base_by_a_path_relative_to_the_settings_file(tmp_path):
    (tmp_path / "base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")
    (tmp_path / "ablations").mkdir()
    (tmp_path / "ablations" / "seed_8.yaml").write_text("base: ../base.yaml\nseed: 8\n", encoding="utf-8")

    assert pipeline.resolve_experiment_settings(tmp_path / "ablations" / "seed_8.yaml") == expected(seed=8)


def test_resolve_experiment_settings_says_a_base_file_may_not_name_a_base_of_its_own(tmp_path):
    (tmp_path / "first.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")
    base = "base: first.yaml\nseed: 8\n"

    with pytest.raises(
        ValueError,
        match=r"^Base file .*base\.yaml names a base of its own, 'first\.yaml': a base file must be a whole experiment\.$",
    ):
        resolved(tmp_path, "base: base.yaml\nseed: 9\n", base=base)


def test_resolve_experiment_settings_says_a_file_may_not_be_its_own_base(tmp_path):
    (tmp_path / "ablation.yaml").write_text("base: ablation.yaml\nseed: 8\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"names a base of its own, 'ablation\.yaml'"):
        pipeline.resolve_experiment_settings(tmp_path / "ablation.yaml")


def test_resolve_experiment_settings_says_the_base_is_a_path(tmp_path):
    with pytest.raises(
        TypeError, match=r"^Setting 'base' must be the path of a settings file, not \['base\.yaml'\]\.$"
    ):
        resolved(tmp_path, "base: [base.yaml]\nseed: 8\n")


# --- drop_features and add_features -------------------------------------------

# The base's features are [tenure_months, contract_type].


def test_resolve_experiment_settings_drops_features_from_the_base_list(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ndrop_features: [tenure_months]\n")

    assert settings == expected(features=["contract_type"])


def test_resolve_experiment_settings_adds_features_to_the_end_of_the_base_list(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nadd_features: [monthly_charge, region]\n")

    assert settings == expected(features=["tenure_months", "contract_type", "monthly_charge", "region"])


def test_resolve_experiment_settings_drops_features_then_adds_features(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ndrop_features: [contract_type]\nadd_features: [region]\n")

    assert settings == expected(features=["tenure_months", "region"])


def test_resolve_experiment_settings_names_a_dropped_feature_the_base_does_not_list(tmp_path):
    message = r"^Feature 'region' in 'drop_features' is not in the base file's features\.$"
    with pytest.raises(ValueError, match=message):
        resolved(tmp_path, "base: base.yaml\ndrop_features: [contract_type, region]\n")


def test_resolve_experiment_settings_names_an_added_feature_the_base_already_lists(tmp_path):
    message = r"^Feature 'tenure_months' in 'add_features' is already in the base file's features\.$"
    with pytest.raises(ValueError, match=message):
        resolved(tmp_path, "base: base.yaml\nadd_features: [region, tenure_months]\n")


@pytest.mark.parametrize("name", ["drop_features", "add_features"])
def test_resolve_experiment_settings_says_features_and_a_change_to_them_are_not_both_given(tmp_path, name):
    message = rf"^Setting '{name}' changes the base file's features, so 'features' must not be given too\.$"
    with pytest.raises(ValueError, match=message):
        resolved(tmp_path, f"base: base.yaml\nfeatures: [region]\n{name}: [contract_type]\n")


@pytest.mark.parametrize("name", ["drop_features", "add_features"])
def test_resolve_experiment_settings_says_a_change_to_the_features_needs_a_base(tmp_path, name):
    (tmp_path / "base.yaml").write_text(EXPERIMENT_YAML + f"{name}: [region]\n", encoding="utf-8")

    with pytest.raises(ValueError, match=rf"^Setting '{name}' changes the base file's features, so it needs a base\.$"):
        pipeline.resolve_experiment_settings(tmp_path / "base.yaml")


@pytest.mark.parametrize("name", ["drop_features", "add_features"])
def test_resolve_experiment_settings_says_a_change_to_the_features_is_a_list_of_column_names(tmp_path, name):
    with pytest.raises(TypeError, match=rf"^Setting '{name}' must be a list of column names, not 'region'\.$"):
        resolved(tmp_path, f"base: base.yaml\n{name}: region\n")


# --- hypothesis ------------------------------------------------------------------


def test_resolve_experiment_settings_keeps_the_hypothesis_of_the_settings_file(tmp_path):
    base = EXPERIMENT_YAML + "hypothesis: The base's features rank the rows.\n"

    settings = resolved(
        tmp_path,
        "base: base.yaml\nhypothesis: Tenure alone ranks the rows.\ndrop_features: [contract_type]\n",
        base=base,
    )

    assert settings == expected(features=["tenure_months"], hypothesis="Tenure alone ranks the rows.")


def test_resolve_experiment_settings_never_takes_the_hypothesis_of_the_base(tmp_path):
    base = EXPERIMENT_YAML + "hypothesis: The base's features rank the rows.\n"

    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\n", base=base)

    assert settings == expected(seed=8)


def test_resolve_experiment_settings_keeps_the_hypothesis_of_a_base_file_run_by_itself(tmp_path):
    text = EXPERIMENT_YAML + "hypothesis: The base's features rank the rows.\n"
    (tmp_path / "base.yaml").write_text(text, encoding="utf-8")

    settings = pipeline.resolve_experiment_settings(tmp_path / "base.yaml")

    assert settings == expected(hypothesis="The base's features rank the rows.")


def test_check_experiment_settings_says_the_hypothesis_is_text():
    with pytest.raises(TypeError, match=r"^Setting 'hypothesis' must be text, not \['Tenure'\]\.$"):
        pipeline.check_experiment_settings(expected(hypothesis=["Tenure"]))


# --- the check runs on the settings laid over the base -----------------------------


def test_the_resolved_settings_of_an_ablation_pass_the_check(tmp_path):
    settings = resolved(
        tmp_path, "base: base.yaml\nhypothesis: Tenure alone ranks the rows.\ndrop_features: [contract_type]\n"
    )

    pipeline.check_experiment_settings(settings)


def test_resolve_experiment_settings_names_an_unknown_setting_of_an_ablation(tmp_path):
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'sed'\.$"):
        resolved(tmp_path, "base: base.yaml\nhyperparameters: {learning_rate: 0.05}\nsed: 8\n")


def test_resolve_experiment_settings_names_a_setting_neither_file_gives(tmp_path):
    base = EXPERIMENT_YAML.replace("main_metric: auc\n", "")

    with pytest.raises(ValueError, match=r"^Missing experiment setting 'main_metric'\.$"):
        resolved(tmp_path, "base: base.yaml\nseed: 8\n", base=base)


def test_resolve_experiment_settings_raises_the_check_s_one_line_for_a_value_a_setting_does_not_allow(tmp_path):
    with pytest.raises(ValueError, match=r"^Setting 'top_shares' must hold numbers above 0 and below 1, not 2\.$"):
        resolved(tmp_path, "base: base.yaml\ntop_shares: [0.1, 2]\n")


# --- the defaults are filled after the check (ADR 0007) ------------------------------


def resolved_whole(tmp_path, settings: dict) -> dict:
    """The resolved settings of a whole experiment settings file, with no base, that holds ``settings``."""
    (tmp_path / "whole.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    return pipeline.resolve_experiment_settings(tmp_path / "whole.yaml")


def test_resolve_experiment_settings_fills_the_evaluation_and_calibration_settings_the_file_leaves_out(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\n")

    assert settings["thresholds"] == []
    assert settings["top_shares"] == [0.01, 0.05, 0.1, 0.25]
    assert settings["segments"] == []
    assert settings["min_segment_rows"] == 30
    assert settings["calibrate"] is False


def test_resolve_experiment_settings_keeps_each_setting_the_file_gives_in_place_of_its_default(tmp_path):
    given = {"thresholds": [0.5], "top_shares": [0.2], "segments": ["region"], "min_segment_rows": 5}

    settings = resolved_whole(tmp_path, EXPERIMENT | given | {"calibrate": True, "calibration_method": "isotonic"})

    assert {name: settings[name] for name in given} == given
    assert settings["calibration_method"] == "isotonic"


def test_resolve_experiment_settings_fills_sigmoid_as_the_calibration_method_when_calibrate_is_on(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ncalibrate: true\n")

    assert settings["calibration_method"] == "sigmoid"


def test_resolve_experiment_settings_fills_no_calibration_method_when_calibrate_is_off(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ncalibrate: false\n")

    assert "calibration_method" not in settings


def test_resolve_experiment_settings_fills_the_key_as_the_column_a_random_split_hashes(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\n")

    assert settings["split"]["by"] == "customer_id"


def test_resolve_experiment_settings_keeps_the_column_a_split_names_to_hash(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nsplit: {by: household_id}\n")

    assert settings["split"]["by"] == "household_id"


def test_resolve_experiment_settings_fills_the_key_as_the_column_a_split_by_dates_hashes_to_sample_validation_rows(
    tmp_path,
):
    split = DATE_SPLIT | {"validation": "sample", "seed": 11, "validation_rate": 0.25}

    settings = resolved_whole(tmp_path, EXPERIMENT | {"date": "signup_date", "split": split})

    assert settings["split"] == split | {"by": "customer_id"}


def test_resolve_experiment_settings_fills_no_column_to_hash_for_a_split_by_three_date_ranges(tmp_path):
    settings = resolved_whole(tmp_path, EXPERIMENT | {"date": "signup_date", "split": DATE_SPLIT})

    assert settings["split"] == DATE_SPLIT


def test_resolve_experiment_settings_fills_the_settings_of_the_one_hot_step_when_the_treatment_lists_it(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ntreatment: [categories, one_hot]\n")

    assert settings["treatment_settings"] == {"one_hot": {"top_n": 10}}


def test_resolve_experiment_settings_fills_the_settings_of_the_woe_step_beside_those_given(tmp_path):
    settings = resolved(
        tmp_path, "base: base.yaml\nalgorithm: woe\ntreatment: [woe]\ntreatment_settings: {woe: {n_buckets: 4}}\n"
    )

    assert settings["treatment_settings"] == {"woe": {"n_buckets": 4, "top_n": 10, "edges": {}}}


def test_resolve_experiment_settings_fills_no_settings_for_a_step_the_treatment_does_not_list(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ntreatment_settings: {woe: {n_buckets: 4}}\n")

    assert settings["treatment_settings"] == {"woe": {"n_buckets": 4}}


def test_resolve_experiment_settings_leaves_out_each_setting_that_switches_something_on_by_being_given(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\n")

    switches = ["hypothesis", "tune", "date", "monotonic", "early_stopping_rounds", "scorecard"]
    assert [name for name in switches if name in settings] == []


def test_resolve_experiment_settings_resolves_a_base_and_a_file_that_only_repeats_it_to_the_same_settings(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nseed: 7\nmain_metric: auc\n")

    assert settings == pipeline.resolve_experiment_settings(tmp_path / "base.yaml")


def test_fill_experiment_defaults_returns_settings_already_filled_unchanged(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\ncalibrate: true\ntreatment: [categories, one_hot]\n")

    assert pipeline.fill_experiment_defaults(settings) == settings


def test_fill_experiment_defaults_leaves_the_settings_given_as_they_were():
    settings = copy.deepcopy(EXPERIMENT)

    pipeline.fill_experiment_defaults(settings)

    assert settings == EXPERIMENT
