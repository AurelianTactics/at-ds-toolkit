"""The pull, features and end-to-end runs of the job entry, scripts/job_entry.py, with no Snowflake connection.

CI has no connection (ADR 0005), so the Snowflake module's table calls are
replaced by stand-ins that keep the tables of the project's schema in a
dict: running the pull's SQL hands back the demo csv, as the demo project's
tests do, and writing a table puts it in the dict, where reading and
checking that it exists find it. What these tests check is plain: the
overwrite rule given whether the table exists, the order of the stages of
an end-to-end run, and the stop at the first failure.
"""

import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from data.pipeline_runs import load_script

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"
DEMO_CSV = REPO_DIR / "data" / "customer_churn.csv"

job = load_script(REPO_DIR / "scripts" / "job_entry.py")
submit = load_script(REPO_DIR / "scripts" / "submit_job.py")

# The project settings the job entry is handed: the database and schema every table is in, the source database a
# pull's SQL may read beside it, and the Snowflake experiment an end-to-end run logs to.
PROJECT = {
    "database": "AT_DS_TOOLKIT",
    "schema": "PIPELINE",
    "source_database": "SOURCE",
    "snowflake_experiment": "CUSTOMER_CHURN",
}


def demo_rows() -> pd.DataFrame:
    """The demo csv, read as the demo project's tests read it, standing in for the rows the pull's SQL returns."""
    return pd.read_csv(DEMO_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])


@pytest.fixture
def schema(monkeypatch):
    """Replace the Snowflake module's table calls in the job entry with stand-ins, and return what they keep.

    Returns a dict: ``tables``, the tables of the stand-in schema by name,
    and ``calls``, each call in order as a tuple of its name and the table
    or SQL it was given. The stand-in schema is the project's database and
    schema: a table call that names another fails the test.
    """
    kept = {"tables": {}, "calls": []}

    def run_sql(session, sql):
        kept["calls"].append(("run_sql", sql))
        return demo_rows()

    def table_exists(session, database, schema, name):
        assert (database, schema) == (PROJECT["database"], PROJECT["schema"])
        return name in kept["tables"]

    def write_table(session, df, database, schema, name):
        assert (database, schema) == (PROJECT["database"], PROJECT["schema"])
        kept["calls"].append(("write_table", name))
        kept["tables"][name] = df.copy()

    def read_table(session, database, schema, name):
        assert (database, schema) == (PROJECT["database"], PROJECT["schema"])
        kept["calls"].append(("read_table", name))
        return kept["tables"][name].copy()

    def log_record(session, snowflake_experiment, run_name, record_folder, settings, metrics, failed):
        kept["calls"].append(("log_record", "failed" if failed else "finished"))

    monkeypatch.setattr(job.snowflake, "log_record", log_record)
    monkeypatch.setattr(job.snowflake, "run_sql", run_sql)
    monkeypatch.setattr(job.snowflake, "table_exists", table_exists)
    monkeypatch.setattr(job.snowflake, "write_table", write_table)
    monkeypatch.setattr(job.snowflake, "read_table", read_table)
    return kept


# --- the pull ---------------------------------------------------------------


def test_the_pull_job_runs_its_sql_applies_its_treatment_functions_and_writes_its_table(schema):
    written = job.run_pull_job(None, PROJECT, DEMO_PROJECT, "pull.yaml")

    sql = (DEMO_PROJECT / "pull.sql").read_text(encoding="utf-8")
    assert written == "CUSTOMER_CHURN"
    assert schema["calls"] == [("run_sql", sql), ("write_table", "CUSTOMER_CHURN")]
    assert len(schema["tables"]["CUSTOMER_CHURN"]) == 4_978


def test_the_pull_stops_before_running_its_sql_when_its_table_already_exists(schema):
    schema["tables"]["CUSTOMER_CHURN"] = pd.DataFrame({"kept": [1]})

    with pytest.raises(ValueError, match=r"^The table CUSTOMER_CHURN already exists: .*overwrite: true"):
        job.run_pull_job(None, PROJECT, DEMO_PROJECT, "pull.yaml")

    assert schema["calls"] == []
    assert schema["tables"]["CUSTOMER_CHURN"].equals(pd.DataFrame({"kept": [1]}))


def demo_project_with(tmp_path: Path, settings_file: str, changed: dict) -> Path:
    """A copy of the demo project in tmp_path whose settings file ``settings_file`` has the settings ``changed``."""
    folder = tmp_path / "customer_churn"
    shutil.copytree(DEMO_PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__"))
    settings = yaml.safe_load((folder / settings_file).read_text(encoding="utf-8")) | changed
    (folder / settings_file).write_text(yaml.safe_dump(settings), encoding="utf-8")
    return folder


def test_with_overwrite_true_the_pull_replaces_a_table_that_exists(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {"overwrite": True})
    schema["tables"]["CUSTOMER_CHURN"] = pd.DataFrame({"kept": [1]})

    job.run_pull_job(None, PROJECT, folder, "pull.yaml")

    assert len(schema["tables"]["CUSTOMER_CHURN"]) == 4_978


def test_the_pull_runs_the_sql_rule_again_and_stops_before_running_sql_that_breaks_it(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    (folder / "pull.sql").write_text(
        "select * from CUSTOMER_CHURN_RAW; drop table CUSTOMER_CHURN_RAW", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"^The pull's SQL must be one statement with no semicolon, and it has ';'\.$"):
        job.run_pull_job(None, PROJECT, folder, "pull.yaml")

    assert schema["calls"] == []


def test_the_pull_stops_before_running_sql_that_reads_a_table_outside_the_projects_two_databases(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    (folder / "pull.sql").write_text("select * from PRODUCTION.SALES.CUSTOMERS", encoding="utf-8")

    with pytest.raises(ValueError, match=r"^The pull's SQL must read only tables in the source database, SOURCE, or "):
        job.run_pull_job(None, PROJECT, folder, "pull.yaml")

    assert schema["calls"] == []


def test_the_pull_reads_a_table_of_the_source_database(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    (folder / "pull.sql").write_text("select * from SOURCE.SALES.CUSTOMERS", encoding="utf-8")

    job.run_pull_job(None, PROJECT, folder, "pull.yaml")

    assert schema["calls"][0] == ("run_sql", "select * from SOURCE.SALES.CUSTOMERS")


# --- the features stage -----------------------------------------------------


def test_the_features_job_reads_its_table_applies_its_feature_functions_and_writes_its_table(schema):
    schema["tables"]["CUSTOMER_CHURN"] = demo_rows().head(100)

    written = job.run_features_job(None, PROJECT, DEMO_PROJECT, "features.yaml")

    assert written == "CUSTOMER_CHURN_FEATURES_V1"
    assert schema["calls"] == [("read_table", "CUSTOMER_CHURN"), ("write_table", "CUSTOMER_CHURN_FEATURES_V1")]
    featured = schema["tables"]["CUSTOMER_CHURN_FEATURES_V1"]
    assert len(featured) == 100
    assert {"channel_and_offer", "days_to_last_update"} <= set(featured.columns)


def test_the_features_stage_stops_before_reading_when_its_table_already_exists(schema):
    schema["tables"]["CUSTOMER_CHURN"] = demo_rows().head(100)
    schema["tables"]["CUSTOMER_CHURN_FEATURES_V1"] = pd.DataFrame({"kept": [1]})

    with pytest.raises(ValueError, match=r"^The table CUSTOMER_CHURN_FEATURES_V1 already exists: "):
        job.run_features_job(None, PROJECT, DEMO_PROJECT, "features.yaml")

    assert schema["calls"] == []


# --- the end-to-end run -----------------------------------------------------

# The demo project's three settings files of an end-to-end run.
END_TO_END = ["pull.yaml", "features.yaml", "experiments/base.yaml"]


def test_an_end_to_end_run_runs_the_pull_the_features_stage_and_the_experiment_in_order(schema, tmp_path):
    job.run_end_to_end_job(None, PROJECT, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    assert [call[0] for call in schema["calls"]] == [
        "run_sql",
        "write_table",
        "read_table",
        "write_table",
        "read_table",
        "log_record",
    ]
    assert schema["calls"][1:] == [
        ("write_table", "CUSTOMER_CHURN"),
        ("read_table", "CUSTOMER_CHURN"),
        ("write_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
    ]


def test_an_end_to_end_run_stops_at_the_first_stage_that_fails(schema, tmp_path):
    schema["tables"]["CUSTOMER_CHURN_FEATURES_V1"] = pd.DataFrame({"kept": [1]})

    with pytest.raises(ValueError, match=r"^The table CUSTOMER_CHURN_FEATURES_V1 already exists: "):
        job.run_end_to_end_job(None, PROJECT, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    # The pull ran and wrote its table; the features stage stopped; the experiment never ran.
    assert schema["calls"][1:] == [("write_table", "CUSTOMER_CHURN")]
    assert not (tmp_path / "record").exists()


def test_a_failed_experiment_in_an_end_to_end_run_is_logged_failed_and_fails_the_run(schema, tmp_path):
    folder = demo_project_with(tmp_path, "experiments/base.yaml", {"features": ["tenure_months", "not_a_column"]})

    with pytest.raises(ValueError, match="not_a_column"):
        job.run_end_to_end_job(None, PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert schema["calls"][-1] == ("log_record", "failed")


def test_an_end_to_end_run_checks_all_three_settings_files_before_the_pull_runs(schema, tmp_path):
    folder = demo_project_with(tmp_path, "experiments/base.yaml", {"sed": 8})

    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'sed'\.$"):
        job.run_end_to_end_job(None, PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert schema["calls"] == []


@pytest.mark.parametrize(
    ("settings_file", "changed", "message"),
    [
        (
            "features.yaml",
            {"read_table": "CUSTOMER_CHURN_OLD"},
            "The features stage reads CUSTOMER_CHURN_OLD, not CUSTOMER_CHURN, the table the pull writes.",
        ),
        (
            "experiments/base.yaml",
            {"table": "CUSTOMER_CHURN_FEATURES_V0"},
            (
                "The experiment reads CUSTOMER_CHURN_FEATURES_V0, not CUSTOMER_CHURN_FEATURES_V1, "
                "the table the features stage writes."
            ),
        ),
    ],
)
def test_an_end_to_end_run_stops_before_the_pull_when_a_stage_does_not_read_the_table_before_it_writes(
    schema, tmp_path, settings_file, changed, message
):
    folder = demo_project_with(tmp_path, settings_file, changed)

    with pytest.raises(ValueError) as stopped:
        job.run_end_to_end_job(None, PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert str(stopped.value) == message
    assert schema["calls"] == []


# --- the command lines ------------------------------------------------------


@pytest.mark.parametrize("stage", ["pull", "features"])
def test_the_job_entry_and_the_submit_command_run_the_pull_and_the_features_stage(stage):
    assert job.parse_arguments([stage, f"{stage}.yaml", "--role", "DS_ROLE"]).settings == f"{stage}.yaml"
    assert submit.parse_arguments(["projects/customer_churn", stage, f"{stage}.yaml"]).settings == f"{stage}.yaml"


def test_an_end_to_end_run_is_given_three_settings_files_through_both_scripts():
    passed = submit.job_arguments(
        "end_to_end", "pull.yaml", "DS_ROLE", "abc123", ["features.yaml", "experiments/base.yaml"]
    )
    arguments = job.parse_arguments(passed)

    assert passed == [
        "end_to_end",
        "pull.yaml",
        "features.yaml",
        "experiments/base.yaml",
        "--role",
        "DS_ROLE",
        "--git-commit",
        "abc123",
    ]
    assert (arguments.stage, arguments.settings, arguments.more_settings, arguments.git_commit) == (
        "end_to_end",
        "pull.yaml",
        ["features.yaml", "experiments/base.yaml"],
        "abc123",
    )
    given = ["projects/customer_churn", "end_to_end", "pull.yaml", "features.yaml", "experiments/base.yaml"]
    assert submit.parse_arguments(given).more_settings == ["features.yaml", "experiments/base.yaml"]


@pytest.mark.parametrize(
    "argv",
    [
        ["end_to_end", "pull.yaml", "features.yaml"],
        ["end_to_end", "pull.yaml", "features.yaml", "experiments/base.yaml", "more.yaml"],
        ["pull", "pull.yaml", "features.yaml"],
    ],
)
def test_a_stage_given_the_wrong_number_of_settings_files_stops_with_one_line(argv, capsys):
    with pytest.raises(SystemExit):
        job.parse_arguments([*argv, "--role", "DS_ROLE"])
    assert f"the {argv[0]} stage takes" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        submit.parse_arguments(["projects/customer_churn", *argv])
    assert f"the {argv[0]} stage takes" in capsys.readouterr().err
