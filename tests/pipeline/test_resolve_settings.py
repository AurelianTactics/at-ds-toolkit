"""An experiment settings file may name one base file and hold only the settings that differ from it."""

import copy

import pytest

from at_ds_toolkit import pipeline

from data.pipeline_settings import EXPERIMENT, EXPERIMENT_YAML


def resolved(tmp_path, ablation: str, base: str = EXPERIMENT_YAML) -> dict:
    """The resolved settings of the ablation's text, written beside a base file base.yaml holding the base's text."""
    (tmp_path / "base.yaml").write_text(base, encoding="utf-8")
    (tmp_path / "ablation.yaml").write_text(ablation, encoding="utf-8")
    return pipeline.resolve_experiment_settings(tmp_path / "ablation.yaml")


def expected(**settings) -> dict:
    """A deep copy of EXPERIMENT, the base's settings, with the settings given replaced."""
    result = copy.deepcopy(EXPERIMENT)
    result.update(settings)
    return result


def test_resolve_experiment_settings_reads_a_file_with_no_base_as_a_whole_experiment(tmp_path):
    (tmp_path / "base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")

    assert pipeline.resolve_experiment_settings(tmp_path / "base.yaml") == EXPERIMENT


def test_resolve_experiment_settings_changes_one_hyperparameter_and_keeps_the_others(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nhyperparameters: {learning_rate: 0.05}\n")

    hyperparameters = {**EXPERIMENT["hyperparameters"], "learning_rate": 0.05}
    assert settings == expected(hyperparameters=hyperparameters)


def test_resolve_experiment_settings_changes_one_split_setting_and_keeps_the_others(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nsplit: {seed: 12}\n")

    assert settings == expected(split={"method": "random", "seed": 12, "test_rate": 0.2, "validation_rate": 0.25})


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


# --- the check runs on the resolved settings ---------------------------------------


def test_the_resolved_settings_of_an_ablation_pass_the_check(tmp_path):
    settings = resolved(
        tmp_path, "base: base.yaml\nhypothesis: Tenure alone ranks the rows.\ndrop_features: [contract_type]\n"
    )

    pipeline.check_experiment_settings(settings)


def test_the_check_of_the_resolved_settings_names_an_unknown_setting_of_an_ablation(tmp_path):
    settings = resolved(tmp_path, "base: base.yaml\nhyperparameters: {learning_rate: 0.05}\nsed: 8\n")

    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'sed'\.$"):
        pipeline.check_experiment_settings(settings)


def test_the_check_of_the_resolved_settings_names_a_setting_neither_file_gives(tmp_path):
    base = EXPERIMENT_YAML.replace("main_metric: auc\n", "")

    settings = resolved(tmp_path, "base: base.yaml\nseed: 8\n", base=base)

    with pytest.raises(ValueError, match=r"^Missing experiment setting 'main_metric'\.$"):
        pipeline.check_experiment_settings(settings)
