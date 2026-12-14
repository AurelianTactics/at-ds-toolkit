"""The demo project's experiments run on the customer-churn demo data and write their records."""

import pickle
import platform
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml

from at_ds_toolkit import pipeline

REPO = Path(__file__).parent.parent.parent
DEMO_PROJECT = REPO / "projects" / "customer_churn"
BASE_SETTINGS = DEMO_PROJECT / "experiments" / "base.yaml"
DEMO_CSV = REPO / "data" / "customer_churn.csv"

# A made-up git commit, passed in as the job entry passes the one the submit command read.
GIT_COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory) -> tuple[Path, datetime, datetime]:
    """The demo project's base experiment, run once on the demo csv with GIT_COMMIT.

    Returns its record folder, and the times just before and just after it ran.
    """
    df = pd.read_csv(DEMO_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])
    # The demo data's key has 16 duplicate keys, which stop an experiment before fitting, so their rows are left out.
    df = df.drop_duplicates("customer_id", keep=False)
    record = tmp_path_factory.mktemp("demo") / "base"
    before = datetime.now(UTC)
    pipeline.run_experiment(pipeline.read_settings(BASE_SETTINGS), df, record, git_commit=GIT_COMMIT)
    return record, before, datetime.now(UTC)


@pytest.fixture
def demo_record(demo_run) -> Path:
    """The record folder of the demo project's base experiment."""
    return demo_run[0]


def run_facts(record: Path) -> dict:
    """The run facts of a record folder, read back from its run_facts.yaml."""
    return yaml.safe_load((record / "run_facts.yaml").read_text(encoding="utf-8"))


def test_the_demo_experiment_settings_file_passes_the_check():
    pipeline.check_experiment_settings(pipeline.read_settings(BASE_SETTINGS))


def test_the_demo_experiment_runs_on_the_demo_csv_and_writes_its_record(tmp_path, churn_pd):
    settings = pipeline.read_settings(BASE_SETTINGS)
    # The demo data's key has 16 duplicate keys, which stop an experiment before fitting, so their rows are left out.
    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "base")

    record = tmp_path / "base"
    files = ["log.txt", "metrics.csv", "model.pkl", "run_facts.yaml", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in record.iterdir()) == files
    assert pipeline.read_settings(record / "settings.yaml") == settings
    pd.testing.assert_frame_equal(pd.read_csv(record / "metrics.csv"), metrics)
    assert metrics["n"].iloc[::2].sum() == len(df)
    assert metrics["value"].notna().all()
    # The demo data's churn follows its features, so the model ranks the test rows well above chance.
    test_auc = metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()
    assert test_auc > 0.7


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

    assert facts["table"] == "CUSTOMER_CHURN"
    # The demo csv's 5,000 rows, less the 32 rows of its 16 duplicate keys.
    assert facts["table_rows"] == 4_968


def test_the_demo_run_facts_hold_the_features_the_model_was_fitted_on(demo_record):
    with open(demo_record / "model.pkl", "rb") as file:
        model = pickle.load(file)
    features = ["plan", "autopay", "tenure_months", "income", "referral_source"]
    features += ["device_os", "app_version", "channel", "offer"]

    assert run_facts(demo_record)["features"] == features
    assert model.feature_name_ == features


def test_the_demo_run_facts_hold_the_row_count_and_the_target_rate_of_each_row_set(demo_record):
    metrics = pd.read_csv(demo_record / "metrics.csv")
    counts = metrics[metrics["metric"] == "auc"].set_index("row_set")

    row_sets = run_facts(demo_record)["row_sets"]

    assert list(row_sets) == ["training", "validation", "test"]
    assert sum(facts["rows"] for facts in row_sets.values()) == 4_968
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


@pytest.mark.parametrize("name", ["early_stopping.yaml", "random_forest.yaml"])
def test_the_demo_lightgbm_experiment_settings_files_pass_the_check(name):
    pipeline.check_experiment_settings(pipeline.read_settings(DEMO_PROJECT / "experiments" / name))


def test_the_demo_early_stopping_experiment_keeps_fewer_trees_than_its_most(tmp_path, churn_pd):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / "early_stopping.yaml")

    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "early_stopping")

    with open(tmp_path / "early_stopping" / "model.pkl", "rb") as file:
        kept = pickle.load(file).booster_.num_trees()
    assert kept < settings["hyperparameters"]["n_estimators"]
    log = (tmp_path / "early_stopping" / "log.txt").read_text(encoding="utf-8")
    assert f"Early stopping kept {kept:,} trees of at most 2,000" in log
    assert auc_on_the_test_rows(metrics) > 0.7


def test_the_demo_random_forest_experiment_fits_every_tree_of_a_random_forest(tmp_path, churn_pd):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / "random_forest.yaml")

    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "random_forest")

    with open(tmp_path / "random_forest" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    assert model.get_params()["boosting_type"] == "rf"
    assert model.booster_.num_trees() == settings["hyperparameters"]["n_estimators"]
    assert auc_on_the_test_rows(metrics) > 0.7


def auc_on_the_test_rows(metrics: pd.DataFrame) -> float:
    """The AUC on the test rows of a metrics table."""
    return metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()


# --- the demo project's WoE model and IV model -------------------------------


@pytest.mark.parametrize("name", ["woe", "iv"])
def test_the_demo_woe_and_iv_experiment_settings_files_pass_the_check(name):
    pipeline.check_experiment_settings(pipeline.read_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml"))


@pytest.mark.parametrize("name", ["woe", "iv"])
def test_the_demo_woe_and_iv_experiments_run_on_the_demo_csv_and_save_their_model_as_tables(tmp_path, churn_pd, name):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml")
    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / name)

    files = ["log.txt", "metrics.csv", "model.json", "run_facts.yaml", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in (tmp_path / name).iterdir()) == files
    assert settings["algorithm"] == name
    assert metrics["value"].notna().all()
    # Even with the features taken as independent, the WoE tables rank the test rows above chance.
    assert auc_on_the_test_rows(metrics) > 0.65
