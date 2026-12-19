"""The demo project runs on the customer-churn demo data: its pull's treatment, its features stage and its experiments."""

import platform
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.settings import ALGORITHMS

from data.pipeline_evaluation_tables import EVALUATION_FILES, LIGHTGBM_EVALUATION_FILES
from data.pipeline_runs import saved_model

REPO = Path(__file__).parent.parent.parent
DEMO_PROJECT = REPO / "projects" / "customer_churn"
PULL_SETTINGS = DEMO_PROJECT / "pull.yaml"
FEATURES_SETTINGS = DEMO_PROJECT / "features.yaml"
BASE_SETTINGS = DEMO_PROJECT / "experiments" / "base.yaml"
LOGISTIC_SETTINGS = DEMO_PROJECT / "experiments" / "logistic.yaml"
SCORECARD_SETTINGS = DEMO_PROJECT / "experiments" / "scorecard.yaml"
DEMO_CSV = REPO / "data" / "customer_churn.csv"

# A made-up git commit, passed in as the job entry passes the one the submit command read.
GIT_COMMIT = "0123456789abcdef0123456789abcdef01234567"


# The columns the demo project's feature functions add.
DEMO_FEATURES = ["channel_and_offer", "days_to_last_update"]


@pytest.fixture(scope="module")
def demo_table() -> pd.DataFrame:
    """The table the demo project's experiments read: the demo csv after the pull's treatment and the features stage.

    The demo csv stands in for the rows the pull's SQL returns.
    """
    df = pd.read_csv(DEMO_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])
    pulled = pipeline.run_pull(pipeline.read_settings(PULL_SETTINGS), df, DEMO_PROJECT)
    return pipeline.run_features(pipeline.read_settings(FEATURES_SETTINGS), pulled, DEMO_PROJECT)


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory, demo_table) -> tuple[Path, datetime, datetime]:
    """The demo project's base experiment, run once on demo_table with GIT_COMMIT.

    Returns its record folder, and the times just before and just after it ran.
    """
    record = tmp_path_factory.mktemp("demo") / "base"
    before = datetime.now(UTC)
    pipeline.run_experiment(pipeline.read_settings(BASE_SETTINGS), demo_table, record, git_commit=GIT_COMMIT)
    return record, before, datetime.now(UTC)


@pytest.fixture
def demo_record(demo_run) -> Path:
    """The record folder of the demo project's base experiment."""
    return demo_run[0]


def run_facts(record: Path) -> dict:
    """The run facts of a record folder, read back from its run_facts.yaml."""
    return yaml.safe_load((record / "run_facts.yaml").read_text(encoding="utf-8"))


def test_the_demo_settings_files_pass_their_checks():
    pipeline.check_pull_settings(pipeline.read_settings(PULL_SETTINGS))
    pipeline.check_features_settings(pipeline.read_settings(FEATURES_SETTINGS))
    pipeline.check_experiment_settings(pipeline.read_settings(BASE_SETTINGS))
    pipeline.check_project_settings(pipeline.read_settings(DEMO_PROJECT / "project.yaml"))


def test_the_demo_project_has_its_sql_file():
    sql = DEMO_PROJECT / pipeline.read_settings(PULL_SETTINGS)["sql"]

    assert "select" in sql.read_text(encoding="utf-8").lower()


def test_each_demo_stage_reads_the_table_the_stage_before_it_writes():
    pull = pipeline.read_settings(PULL_SETTINGS)
    features = pipeline.read_settings(FEATURES_SETTINGS)
    experiment = pipeline.read_settings(BASE_SETTINGS)

    assert features["read_table"] == pull["write_table"]
    assert experiment["table"] == features["write_table"]


def test_the_demo_pull_drops_the_duplicate_rows_and_reused_ids_and_treats_the_sentinels(churn_pd):
    pulled = pipeline.run_pull(pipeline.read_settings(PULL_SETTINGS), churn_pd, DEMO_PROJECT)

    # 5,000 rows, less 10 duplicate rows and the 12 rows of the 6 ids reused on different customers.
    assert len(pulled) == 4_978
    assert pulled["customer_id"].is_unique
    assert not pulled["income"].eq(-999).any()
    assert not pulled["plan"].eq("").any()
    assert sorted(pulled["referral_source"].dropna().unique()) == [
        "friend",
        "online ad",
        "partner store",
        "podcast",
        "web search",
    ]


def test_the_demo_pull_drops_its_pii_columns_and_keeps_every_other_column(churn_pd):
    pulled = pipeline.run_pull(pipeline.read_settings(PULL_SETTINGS), churn_pd, DEMO_PROJECT)

    pii = ["full_name", "email", "phone", "dob", "contact"]
    assert list(pulled.columns) == [name for name in churn_pd.columns if name not in pii]


def test_the_demo_pull_stops_on_a_pii_column_its_settings_leave_out(churn_pd):
    settings = pipeline.read_settings(PULL_SETTINGS)
    settings["pii_columns"].remove("contact")

    with pytest.raises(ValueError, match=r"^These columns look like PII .*: contact \(values look like emails\)\. "):
        pipeline.run_pull(settings, churn_pd, DEMO_PROJECT)


def test_each_demo_feature_of_a_row_depends_on_that_row_only_so_nothing_is_fitted(churn_pd):
    settings = pipeline.read_settings(FEATURES_SETTINGS)

    on_all_rows = pipeline.run_features(settings, churn_pd, DEMO_PROJECT)
    on_some_rows = pipeline.run_features(settings, churn_pd.iloc[::7], DEMO_PROJECT)

    pd.testing.assert_frame_equal(on_some_rows[DEMO_FEATURES], on_all_rows[DEMO_FEATURES].iloc[::7])


def test_the_demo_project_runs_from_the_demo_csv_through_its_pull_features_and_experiment(demo_table, demo_record):
    settings = pipeline.resolve_experiment_settings(BASE_SETTINGS)
    # A segment level is read back as written, not as missing, with keep_default_na.
    metrics = pd.read_csv(demo_record / "metrics.csv", keep_default_na=False, na_values={"value": [""]})

    assert set(DEMO_FEATURES) <= set(settings["features"])
    files = [
        "log.txt",
        "metrics.csv",
        "metrics_key.csv",
        "model.pkl",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
    ]
    assert sorted(path.name for path in demo_record.iterdir()) == sorted(files + LIGHTGBM_EVALUATION_FILES)
    assert pipeline.read_settings(demo_record / "settings.yaml") == settings
    all_rows = metrics[metrics["segment"] == "(all rows)"]
    assert all_rows.drop_duplicates("row_set")["n"].sum() == len(demo_table) == 4_978
    assert all_rows["value"].notna().all()
    assert set(metrics["segment"]) == {"(all rows)", "plan", "tenure_months"}
    # The demo data's churn follows its features, so the model ranks the test rows well above chance.
    test_auc = all_rows.loc[(all_rows["row_set"] == "test") & (all_rows["metric"] == "auc"), "value"].item()
    assert test_auc > 0.7


# --- the ablations of the base file -------------------------------------------------

EXPERIMENTS = DEMO_PROJECT / "experiments"


def test_the_demo_project_has_a_base_file_and_ablations_of_it():
    ablations = [path.name for path in sorted(EXPERIMENTS.glob("*.yaml")) if "base" in pipeline.read_settings(path)]

    assert ablations == [
        "calibrated.yaml",
        "drop_income.yaml",
        "early_stopping.yaml",
        "fewer_leaves.yaml",
        "random_forest.yaml",
        "tuned.yaml",
    ]


def test_every_demo_experiment_settings_file_resolves_to_settings_that_pass_the_check():
    for path in sorted(EXPERIMENTS.glob("*.yaml")):
        pipeline.check_experiment_settings(pipeline.resolve_experiment_settings(path))


def test_the_demo_project_has_an_experiment_for_each_algorithm_and_each_lightgbm_boosting_type():
    resolved = [pipeline.resolve_experiment_settings(path) for path in sorted(EXPERIMENTS.glob("*.yaml"))]
    algorithms = {settings["algorithm"] for settings in resolved}
    boosting_types = {
        settings["hyperparameters"]["boosting_type"] for settings in resolved if settings["algorithm"] == "lightgbm"
    }

    assert algorithms == set(ALGORITHMS)
    # LightGBM is two of the spec's algorithms: gradient boosting and random forest.
    assert boosting_types == {"gbdt", "rf"}


def test_the_drop_income_ablation_is_the_base_without_income():
    base = pipeline.resolve_experiment_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "drop_income.yaml")

    features = [name for name in base["features"] if name != "income"]
    hypothesis = "Income adds nothing once tenure, plan and the other features are known."
    assert settings == {**base, "features": features, "hypothesis": hypothesis}


def test_the_calibrated_ablation_is_the_base_with_calibration_on():
    base = pipeline.resolve_experiment_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "calibrated.yaml")

    hypothesis = (
        "A sigmoid calibration on the validation rows brings the mean prediction to the target rate of the test rows."
    )
    assert settings == {**base, "calibrate": True, "calibration_method": "sigmoid", "hypothesis": hypothesis}


def test_the_fewer_leaves_ablation_changes_num_leaves_and_keeps_the_other_hyperparameters():
    base = pipeline.resolve_experiment_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "fewer_leaves.yaml")

    hyperparameters = {**base["hyperparameters"], "num_leaves": 7}
    hypothesis = "Trees of 7 leaves rank the validation rows as well as trees of 15."
    assert settings == {**base, "hyperparameters": hyperparameters, "hypothesis": hypothesis}


def test_a_demo_ablation_writes_its_resolved_settings_and_hypothesis_into_its_record(tmp_path, demo_table):
    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "drop_income.yaml")

    pipeline.run_experiment(settings, demo_table, tmp_path / "drop_income")

    recorded = pipeline.read_settings(tmp_path / "drop_income" / "settings.yaml")
    assert recorded == settings
    assert recorded["hypothesis"] == "Income adds nothing once tenure, plan and the other features are known."
    assert "base" not in recorded
    assert "income" not in recorded["features"]


# --- the run facts: what is needed to repeat the experiment -------------------


def test_the_demo_run_facts_hold_the_seed_and_the_split_seed(demo_record):
    facts = run_facts(demo_record)

    assert facts["seed"] == 7
    assert facts["split_seed"] == 11


def test_the_demo_run_facts_hold_the_git_commit_passed_in(demo_record):
    assert run_facts(demo_record)["git_commit"] == GIT_COMMIT


def test_the_demo_run_facts_hold_the_python_version(demo_record):
    python = run_facts(demo_record)["python"]

    assert python == platform.python_version()
    assert python.startswith("3.12.")


def test_the_demo_run_facts_hold_the_version_of_every_pinned_runtime_package(demo_record):
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = dict(pin.split("==") for pin in project["dependencies"])

    assert run_facts(demo_record)["packages"] == pins


def test_the_demo_run_facts_hold_the_name_of_the_table_read_and_its_row_count(demo_record):
    facts = run_facts(demo_record)

    assert facts["table"] == "CUSTOMER_CHURN_FEATURES_V1"
    # The demo csv's 5,000 rows, less the pull's 10 duplicate rows and the 12 rows of 6 ids reused on different customers.
    assert facts["table_rows"] == 4_978


def test_the_demo_run_facts_hold_the_features_the_model_was_fitted_on(demo_record):
    model = saved_model(demo_record)
    features = ["plan", "autopay", "tenure_months", "income", "referral_source"]
    features += ["device_os", "app_version", "channel", "offer", *DEMO_FEATURES]

    assert run_facts(demo_record)["features"] == features
    assert model.feature_name_ == features


def test_the_demo_run_facts_hold_the_dtype_of_each_treated_column_the_model_was_fitted_on(demo_record):
    # The categories step makes each text and true/false column a category; the numbers keep their dtypes.
    category = "category"
    assert run_facts(demo_record)["feature_dtypes"] == {
        "plan": category,
        "autopay": category,
        "tenure_months": "int64",
        "income": "float64",
        "referral_source": category,
        "device_os": category,
        "app_version": category,
        "channel": category,
        "offer": category,
        "channel_and_offer": category,
        "days_to_last_update": "float64",
    }


def test_the_demo_run_facts_hold_the_row_count_and_the_target_rate_of_each_row_set(demo_record):
    metrics = pd.read_csv(demo_record / "metrics.csv")
    counts = metrics[(metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")].set_index("row_set")

    row_sets = run_facts(demo_record)["row_sets"]

    assert list(row_sets) == ["test", "training", "validation"]
    assert sum(facts["rows"] for facts in row_sets.values()) == 4_978
    for row_set, facts in row_sets.items():
        assert facts["rows"] == counts.loc[row_set, "n"]
        assert facts["target_rate"] == pytest.approx(counts.loc[row_set, "n_positive"] / counts.loc[row_set, "n"])


def test_the_demo_run_facts_hold_the_start_time_the_end_time_and_the_run_time(demo_run):
    record, before, after = demo_run
    facts = run_facts(record)
    started, ended = datetime.fromisoformat(facts["started"]), datetime.fromisoformat(facts["ended"])

    # The times are UTC, to the second, so each may read up to a second before the moment it was taken.
    assert started.utcoffset() == timedelta(0)
    assert before - timedelta(seconds=1) <= started <= ended <= after
    assert abs(facts["run_time_seconds"] - (ended - started).total_seconds()) <= 1
    assert 0 < facts["run_time_seconds"] <= (after - before).total_seconds() + 0.1


# --- the demo project's other LightGBM experiments ---------------------------


def test_the_early_stopping_ablation_raises_the_most_trees_and_stops_early():
    base = pipeline.resolve_experiment_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "early_stopping.yaml")

    hyperparameters = {**base["hyperparameters"], "n_estimators": 2000}
    hypothesis = "Early stopping on the validation rows keeps as many trees as rank them best."
    assert settings == {
        **base,
        "hyperparameters": hyperparameters,
        "early_stopping_rounds": 50,
        "hypothesis": hypothesis,
    }


def test_the_random_forest_ablation_changes_the_boosting_type_and_the_sampling_and_keeps_the_other_hyperparameters():
    base = pipeline.resolve_experiment_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "random_forest.yaml")

    forest = {"boosting_type": "rf", "n_estimators": 300, "num_leaves": 63}
    forest |= {"subsample": 0.632, "subsample_freq": 1, "colsample_bytree": 0.6}
    hypothesis = "A LightGBM random forest ranks the validation rows as well as gradient boosting."
    assert settings == {**base, "hyperparameters": {**base["hyperparameters"], **forest}, "hypothesis": hypothesis}


def test_the_demo_early_stopping_experiment_keeps_fewer_trees_than_its_most(tmp_path, demo_table):
    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "early_stopping.yaml")

    metrics = pipeline.run_experiment(settings, demo_table, tmp_path / "early_stopping")

    kept = saved_model(tmp_path / "early_stopping").booster_.num_trees()
    assert kept < settings["hyperparameters"]["n_estimators"]
    log = (tmp_path / "early_stopping" / "log.txt").read_text(encoding="utf-8")
    assert f"Early stopping kept {kept:,} trees of at most 2,000" in log
    assert auc_on_the_test_rows(metrics) > 0.7


def test_the_demo_random_forest_experiment_fits_every_tree_of_a_random_forest(tmp_path, demo_table):
    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "random_forest.yaml")

    metrics = pipeline.run_experiment(settings, demo_table, tmp_path / "random_forest")

    model = saved_model(tmp_path / "random_forest")
    assert model.get_params()["boosting_type"] == "rf"
    assert model.booster_.num_trees() == settings["hyperparameters"]["n_estimators"]
    assert auc_on_the_test_rows(metrics) > 0.7


def auc_on_the_test_rows(metrics: pd.DataFrame) -> float:
    """The AUC on all the test rows of a metrics table."""
    is_auc = (metrics["row_set"] == "test") & (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")
    return metrics.loc[is_auc, "value"].item()


# --- the demo project's WoE model and IV model -------------------------------


@pytest.mark.parametrize("name", ["woe", "iv"])
def test_the_demo_woe_and_iv_experiment_settings_files_pass_the_check(name):
    pipeline.check_experiment_settings(pipeline.read_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml"))


@pytest.mark.parametrize("name", ["woe", "iv"])
def test_the_demo_woe_and_iv_experiments_run_on_the_demo_csv_and_save_their_model_as_tables(tmp_path, demo_table, name):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml")

    metrics = pipeline.run_experiment(settings, demo_table, tmp_path / name)

    files = [
        "log.txt",
        "metrics.csv",
        "metrics_key.csv",
        "model.json",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
    ]
    assert sorted(path.name for path in (tmp_path / name).iterdir()) == sorted(files + EVALUATION_FILES)
    assert settings["algorithm"] == name
    all_rows = metrics[metrics["segment"] == "(all rows)"]
    # Precision is missing at a threshold no chance reaches: the IV model's chances stay below 0.5.
    assert all_rows.loc[~all_rows["metric"].str.startswith("precision_at_"), "value"].notna().all()
    assert set(metrics["segment"]) == {"(all rows)", "plan", "tenure_months"}
    # Even with the features taken as independent, the WoE tables rank the test rows above chance.
    assert auc_on_the_test_rows(metrics) > 0.65


# --- the demo project's tuned experiment ---------------------------------------

# The line with which the plain random search stops tuned.yaml, which asks for Snowflake's Bayesian search.
NO_BAYES_SEARCH = "The plain random search has no search 'bayes'"


def test_the_tuned_ablation_is_the_base_with_a_tune_section():
    base = pipeline.resolve_experiment_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "tuned.yaml")

    tune = {
        "metric": "auc",
        "trials": 20,
        "search": "bayes",
        "ranges": {"num_leaves": [2, 63], "learning_rate": [0.01, 0.2]},
    }
    hypothesis = "Tuned tree sizes and learning rate beat the hand-set ones."
    assert settings == {**base, "hypothesis": hypothesis, "tune": tune}


def test_the_demo_tuned_experiment_asks_for_snowflake_s_bayesian_search_so_stops_outside_snowflake(
    tmp_path, demo_table
):
    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "tuned.yaml")

    with pytest.raises(ValueError, match=NO_BAYES_SEARCH):
        pipeline.run_experiment(settings, demo_table, tmp_path / "tuned")


def test_the_jobs_page_s_copy_of_tuned_yaml_beside_project_yaml_is_tuned_yaml_with_the_random_search(tmp_path):
    # As docs/pipeline/jobs.md has the owner save it: in the project folder, outside experiments/, whose every file
    # the tests run, so its base is experiments/base.yaml.
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "base.yaml").write_bytes(BASE_SETTINGS.read_bytes())
    text = (EXPERIMENTS / "tuned.yaml").read_text(encoding="utf-8")
    text = text.replace("base: base.yaml", "base: experiments/base.yaml").replace("search: bayes", "search: random")
    (tmp_path / "tuned_random.yaml").write_text(text, encoding="utf-8")

    settings = pipeline.resolve_experiment_settings(tmp_path / "tuned_random.yaml")

    tuned = pipeline.resolve_experiment_settings(EXPERIMENTS / "tuned.yaml")
    assert settings == tuned | {"tune": tuned["tune"] | {"search": "random"}}


def test_the_demo_tuned_experiment_with_random_search_runs_its_trials_and_fits_its_model_with_the_best(
    tmp_path, demo_table
):
    # As the docs say: give search random to run the tuned experiment outside Snowflake.
    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "tuned.yaml")
    settings["tune"]["search"] = "random"

    metrics = pipeline.run_experiment(settings, demo_table, tmp_path / "tuned")

    trials = pd.read_csv(tmp_path / "tuned" / "trials.csv")
    assert trials.columns.tolist() == ["trial", "num_leaves", "learning_rate", "score"]
    assert len(trials) == settings["tune"]["trials"]
    is_auc = (metrics["row_set"] == "validation") & (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")
    validation_auc = metrics.loc[is_auc, "value"].item()
    assert trials["score"].max() == pytest.approx(validation_auc, abs=1e-12)
    assert auc_on_the_test_rows(metrics) > 0.7


# --- the demo project's logistic regression ----------------------------------


def test_the_demo_logistic_regression_settings_file_passes_the_check():
    pipeline.check_experiment_settings(pipeline.read_settings(LOGISTIC_SETTINGS))


def test_the_demo_logistic_regression_runs_on_the_demo_csv_and_writes_its_coefficients(tmp_path, demo_table):
    settings = pipeline.read_settings(LOGISTIC_SETTINGS)

    metrics = pipeline.run_experiment(settings, demo_table, tmp_path / "logistic")

    files = [
        "coefficients.csv",
        "log.txt",
        "metrics.csv",
        "metrics_key.csv",
        "model.pkl",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
    ]
    assert sorted(path.name for path in (tmp_path / "logistic").iterdir()) == sorted(files + EVALUATION_FILES)
    coefficients = pd.read_csv(tmp_path / "logistic" / "coefficients.csv")
    assert coefficients["feature"].iloc[0] == "(intercept)"
    assert {"tenure_months", "days_to_last_update", "plan__missing"} <= set(coefficients["feature"])
    all_rows = metrics[metrics["segment"] == "(all rows)"]
    assert all_rows["value"].notna().all()
    # A sum of one term per feature ranks the test rows less well than LightGBM, but well above chance.
    assert auc_on_the_test_rows(metrics) > 0.65


# --- the demo project's scorecard --------------------------------------------


def test_the_demo_scorecard_settings_file_passes_the_check():
    pipeline.check_experiment_settings(pipeline.read_settings(SCORECARD_SETTINGS))


def test_the_demo_scorecard_runs_on_the_demo_csv_and_writes_its_coefficients_and_its_points(tmp_path, demo_table):
    settings = pipeline.read_settings(SCORECARD_SETTINGS)

    metrics = pipeline.run_experiment(settings, demo_table, tmp_path / "scorecard")

    files = [
        "coefficients.csv",
        "log.txt",
        "metrics.csv",
        "metrics_key.csv",
        "model.pkl",
        "points.csv",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
    ]
    assert sorted(path.name for path in (tmp_path / "scorecard").iterdir()) == sorted(files + EVALUATION_FILES)
    points = pd.read_csv(tmp_path / "scorecard" / "points.csv", keep_default_na=False)
    assert points["feature"].unique().tolist() == settings["features"]
    # The owner's tenure buckets: the shortest tenures churn most, so they get the fewest points.
    tenure = points[points["feature"] == "tenure_months"].set_index("level")["points"]
    assert tenure["(-0.001, 6.0]"] < tenure["(48.0, 72.0]"]
    all_rows = metrics[metrics["segment"] == "(all rows)"]
    assert all_rows["value"].notna().all()
    assert auc_on_the_test_rows(metrics) > 0.65


# --- the demo project's experiments as one batch -----------------------------


def test_the_demo_project_s_experiments_run_as_one_batch_the_base_file_among_them_and_only_the_bayesian_one_fails(
    tmp_path, demo_table
):
    # Outside Snowflake the plain random search stops tuned.yaml, which asks for Snowflake's Bayesian search; the
    # experiments after it still run.
    table = pipeline.run_batch(EXPERIMENTS, demo_table, tmp_path / "records")

    names = [
        "base",
        "calibrated",
        "drop_income",
        "early_stopping",
        "fewer_leaves",
        "iv",
        "logistic",
        "random_forest",
        "scorecard",
        "tuned",
        "woe",
    ]
    assert table["settings_file"].tolist() == [f"{name}.yaml" for name in names]
    assert table["status"].tolist() == ["failed" if name == "tuned" else "finished" for name in names]
    tuned = table[table["settings_file"] == "tuned.yaml"].iloc[0]
    assert tuned["error"].startswith(f"ValueError: {NO_BAYES_SEARCH}")
    finished = table[table["status"] == "finished"]
    assert finished["error"].isna().all()
    # The calibrated experiment's model is its calibrated model, around the base model, with no calibration beside it.
    calibrated = tmp_path / "records" / "calibrated"
    assert not (calibrated / "calibration.json").exists()
    assert type(pipeline.base_model(saved_model(calibrated))).__name__ == "LGBMClassifier"
    for _, row in finished.iterrows():
        # Each metric once, the calibrated model's for the calibrated experiment.
        metrics = pd.read_csv(tmp_path / "records" / row["settings_file"].removesuffix(".yaml") / "metrics.csv")
        assert "calibration" not in metrics
        is_main = (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")
        # The closing table keeps full precision; metrics.csv is rounded to 3 decimals.
        for row_set in ["test", "validation"]:
            written = metrics.loc[is_main & (metrics["row_set"] == row_set), "value"].item()
            assert row[f"{row_set}_value"] == pytest.approx(written, abs=0.0005)
