"""The pull, features and end-to-end runs of the job entry, scripts/job_entry.py, with no Snowflake connection.

CI has no connection (ADR 0005), so the job entry is handed the stand-in
session of ``tests/data/pipeline_snowflake.py``, and the Snowflake module's
own table calls run on it as written: writing a table keeps it, with its
table stamp as its comment, where reading, checking that it exists and
reading its stamp find it. Only running the pull's SQL, which hands back the
demo csv as the demo project's tests do, as many rows as the SQL's closing
limit allows, and logging a record are stood in for. What these tests check is plain: whether a table may be written given
its table stamp and ``overwrite``, and that a stage stops before it reads
when it may not; the order of the stages of an end-to-end run; and the stop
at the first failure.
"""

import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

from at_ds_toolkit.pipeline.job_rules import stamp_text, table_stamp

from data.pipeline_runs import load_script
from data.pipeline_snowflake import StandInSession, stand_in_session_class

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"
DEMO_CSV = REPO_DIR / "data" / "customer_churn.csv"

job = load_script(REPO_DIR / "scripts" / "job_entry.py")
submit = load_script(REPO_DIR / "scripts" / "submit_job.py")

# The project settings the job entry is handed: the database and schema every table is in, the source database a
# pull's SQL may read beside it, the Snowflake experiment an end-to-end run logs to, whose name is the project a
# table stamp names, and keep_rows, which keeps the tables the job writes.
PROJECT = {
    "database": "AT_DS_TOOLKIT",
    "schema": "PIPELINE",
    "source_database": "SOURCE",
    "snowflake_experiment": "CUSTOMER_CHURN",
    "keep_rows": "tables",
}
# The same project with keep_rows: temporary_tables, whose tables Snowflake removes when the job's session ends.
TEMPORARY = PROJECT | {"keep_rows": "temporary_tables"}
# The same project with keep_rows: none, which writes no table and hands the rows on in the job's memory.
NONE = PROJECT | {"keep_rows": "none"}
# The git commit the submit command passes to the job.
GIT_COMMIT = "abc123"


def demo_rows() -> pd.DataFrame:
    """The demo csv, read as the demo project's tests read it, standing in for the rows the pull's SQL returns."""
    return pd.read_csv(DEMO_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])


@pytest.fixture
def schema(monkeypatch):
    """Hand the job entry's Snowflake calls a stand-in session, and return what they keep.

    Returns a dict: ``session``, the stand-in session, whose tables are kept
    by database, schema and name; and ``calls``, each table call that
    succeeded and each SQL run or record logged, in order, as a tuple of its
    name and the table or SQL it was given.
    """
    kept = {"session": StandInSession(), "calls": []}
    read_table, write_table = job.snowflake.read_table, job.snowflake.write_table

    def run_sql(session, sql):
        kept["calls"].append(("run_sql", sql))
        limit = re.search(r"\) limit (\d+)$", sql)
        return demo_rows() if limit is None else demo_rows().head(int(limit.group(1)))

    def recorded_write_table(session, df, database, schema, name, stamp, overwrite, table_type):
        write_table(session, df, database, schema, name, stamp, overwrite, table_type)
        kept["calls"].append(("write_table", name))

    def recorded_read_table(session, database, schema, name):
        df = read_table(session, database, schema, name)
        kept["calls"].append(("read_table", name))
        return df

    def log_record(session, snowflake_experiment, run_name, record_folder, settings, metrics, failed):
        kept["calls"].append(("log_record", "failed" if failed else "finished"))

    monkeypatch.setattr(job.snowflake, "log_record", log_record)
    monkeypatch.setattr(job.snowflake, "run_sql", run_sql)
    monkeypatch.setattr(job.snowflake, "write_table", recorded_write_table)
    monkeypatch.setattr(job.snowflake, "read_table", recorded_read_table)
    return kept


def table(schema: dict, name: str) -> pd.DataFrame:
    """The rows of the table ``name`` in the project's database and schema of the stand-in session."""
    return schema["session"].tables[(PROJECT["database"], PROJECT["schema"], name)]


def put_table(schema: dict, name: str, df: pd.DataFrame, stamp: dict | None = None) -> None:
    """Put the table ``name`` in the project's database and schema, with ``stamp`` as its table stamp, or none."""
    key = (PROJECT["database"], PROJECT["schema"], name)
    schema["session"].tables[key] = df
    schema["session"].comments[key] = None if stamp is None else stamp_text(stamp, datetime(2026, 12, 1, tzinfo=UTC))


def table_type_of(schema: dict, name: str) -> str:
    """The table type the table ``name`` was written as, as ``write_pandas`` was given it, such as ``transient``."""
    return schema["session"].table_types[(PROJECT["database"], PROJECT["schema"], name)]


def stamp_of(schema: dict, name: str) -> dict:
    """The table stamp of the table ``name``, read back as the Snowflake module reads it."""
    return job.snowflake.read_table_stamp(schema["session"], PROJECT["database"], PROJECT["schema"], name)


# The table stamps the demo project's pull and features stage give the tables they write.
PULL_STAMP = table_stamp("CUSTOMER_CHURN", "pull", "pull.yaml", GIT_COMMIT)
FEATURES_STAMP = table_stamp("CUSTOMER_CHURN", "features", "features.yaml", GIT_COMMIT)
# A table the pipeline did not write, and so has no table stamp.
KEPT = pd.DataFrame({"kept": [1]})


def demo_project_with(tmp_path: Path, settings_file: str, changed: dict) -> Path:
    """A copy of the demo project in tmp_path whose settings file ``settings_file`` has the settings ``changed``."""
    folder = tmp_path / "customer_churn"
    shutil.copytree(DEMO_PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__"))
    settings = yaml.safe_load((folder / settings_file).read_text(encoding="utf-8")) | changed
    (folder / settings_file).write_text(yaml.safe_dump(settings), encoding="utf-8")
    return folder


# --- the pull ---------------------------------------------------------------


def test_the_pull_job_runs_its_sql_applies_its_treatment_functions_and_writes_its_table_with_its_stamp(schema):
    pulled = job.run_pull_job(schema["session"], PROJECT, DEMO_PROJECT, "pull.yaml", GIT_COMMIT)

    sql = (DEMO_PROJECT / "pull.sql").read_text(encoding="utf-8")
    # The demo pull's max_rows is 10,000, so its SQL is run with a limit of one row more.
    assert schema["calls"] == [("run_sql", f"select * from (\n{sql}\n) limit 10001"), ("write_table", "CUSTOMER_CHURN")]
    assert len(table(schema, "CUSTOMER_CHURN")) == 4_978
    # It returns the rows it wrote.
    assert pulled.equals(table(schema, "CUSTOMER_CHURN"))
    stamp = stamp_of(schema, "CUSTOMER_CHURN")
    assert {key: stamp[key] for key in PULL_STAMP} == {
        "project": "CUSTOMER_CHURN",
        "stage": "pull",
        "settings_file": "pull.yaml",
        "git_commit": "abc123",
    }


@pytest.mark.parametrize(
    ("stamp", "overwrite", "message"),
    [
        (PULL_STAMP, False, r"^The table CUSTOMER_CHURN already exists: .*overwrite: true"),
        (None, True, r"^The table CUSTOMER_CHURN has no table stamp, so the pipeline did not write it"),
        (
            PULL_STAMP | {"settings_file": "pull_2027.yaml"},
            True,
            r"^The table CUSTOMER_CHURN was written by the pull settings file pull_2027.yaml of the project",
        ),
    ],
)
def test_the_pull_stops_before_running_its_sql_when_its_table_may_not_be_written(
    schema, tmp_path, stamp, overwrite, message
):
    folder = demo_project_with(tmp_path, "pull.yaml", {"overwrite": overwrite})
    put_table(schema, "CUSTOMER_CHURN", KEPT, stamp)

    with pytest.raises(ValueError, match=message):
        job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert schema["calls"] == []
    assert table(schema, "CUSTOMER_CHURN").equals(KEPT)


def test_with_overwrite_true_the_pull_replaces_the_table_its_own_settings_file_wrote(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {"overwrite": True})
    put_table(schema, "CUSTOMER_CHURN", KEPT, PULL_STAMP | {"git_commit": "def456"})

    job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert len(table(schema, "CUSTOMER_CHURN")) == 4_978
    assert stamp_of(schema, "CUSTOMER_CHURN")["git_commit"] == "abc123"


def test_the_pull_runs_the_sql_rule_again_and_stops_before_running_sql_that_breaks_it(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    (folder / "pull.sql").write_text(
        "select * from CUSTOMER_CHURN_RAW; drop table CUSTOMER_CHURN_RAW", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"^The pull's SQL must be one statement with no semicolon, and it has ';'\.$"):
        job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert schema["calls"] == []


def test_the_pull_stops_before_running_sql_that_reads_a_table_outside_the_projects_two_databases(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    (folder / "pull.sql").write_text("select * from PRODUCTION.SALES.CUSTOMERS", encoding="utf-8")

    with pytest.raises(ValueError, match=r"^The pull's SQL must read only tables in the source database, SOURCE, or "):
        job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert schema["calls"] == []


def test_the_pull_reads_a_table_of_the_source_database(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    (folder / "pull.sql").write_text("select * from SOURCE.SALES.CUSTOMERS", encoding="utf-8")

    job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert schema["calls"][0] == ("run_sql", "select * from (\nselect * from SOURCE.SALES.CUSTOMERS\n) limit 10001")


def test_the_pull_prints_its_row_count_against_max_rows(schema, capsys):
    job.run_pull_job(schema["session"], PROJECT, DEMO_PROJECT, "pull.yaml", GIT_COMMIT)

    assert "The pull's SQL returned 5,000 rows, of its max_rows 10,000." in capsys.readouterr().out.splitlines()


def test_a_pull_whose_sql_returns_more_than_max_rows_stops_before_any_treatment_function_and_writes_nothing(
    schema, tmp_path, capsys
):
    folder = demo_project_with(tmp_path, "pull.yaml", {"max_rows": 4_999})

    with pytest.raises(ValueError) as stopped:
        job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert str(stopped.value) == (
        "The pull's SQL returned more than its max_rows, 4,999 rows, so the pull stopped and wrote nothing: "
        "narrow the SQL, or raise max_rows."
    )
    assert [name for name, _ in schema["calls"]] == ["run_sql"]
    assert "Applied" not in capsys.readouterr().out
    assert (PROJECT["database"], PROJECT["schema"], "CUSTOMER_CHURN") not in schema["session"].tables


def test_a_pull_whose_sql_returns_exactly_max_rows_runs(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {"max_rows": 5_000})

    job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert len(table(schema, "CUSTOMER_CHURN")) == 4_978


def test_a_pull_with_limit_rows_takes_that_many_rows_says_they_are_a_subset_and_stamps_its_table_so(
    schema, tmp_path, capsys
):
    folder = demo_project_with(tmp_path, "pull.yaml", {"limit_rows": 100})

    job.run_pull_job(schema["session"], PROJECT, folder, "pull.yaml", GIT_COMMIT)

    assert schema["calls"][0][1].endswith("\n) limit 100")
    assert (
        "The pull's SQL returned 100 rows, of its max_rows 10,000: a subset, by its limit_rows 100, "
        "of whichever rows Snowflake returned first, not a random sample."
    ) in capsys.readouterr().out.splitlines()
    assert len(table(schema, "CUSTOMER_CHURN")) <= 100
    assert stamp_of(schema, "CUSTOMER_CHURN")["limit_rows"] == 100


def test_the_table_of_a_full_pull_has_no_limit_rows_in_its_stamp(schema):
    job.run_pull_job(schema["session"], PROJECT, DEMO_PROJECT, "pull.yaml", GIT_COMMIT)

    assert "limit_rows" not in stamp_of(schema, "CUSTOMER_CHURN")


# --- the features stage -----------------------------------------------------


def test_the_features_job_reads_its_table_applies_its_feature_functions_and_writes_its_table_with_its_stamp(schema):
    put_table(schema, "CUSTOMER_CHURN", demo_rows().head(100), PULL_STAMP)

    returned = job.run_features_job(schema["session"], PROJECT, DEMO_PROJECT, "features.yaml", GIT_COMMIT)

    assert schema["calls"] == [("read_table", "CUSTOMER_CHURN"), ("write_table", "CUSTOMER_CHURN_FEATURES_V1")]
    featured = table(schema, "CUSTOMER_CHURN_FEATURES_V1")
    assert returned.equals(featured)
    assert len(featured) == 100
    assert {"channel_and_offer", "days_to_last_update"} <= set(featured.columns)
    assert stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1")["settings_file"] == "features.yaml"
    assert stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1")["stage"] == "features"


def test_the_features_table_made_from_a_subset_pull_records_the_pulls_limit_rows_in_its_stamp(schema):
    put_table(schema, "CUSTOMER_CHURN", demo_rows().head(100), PULL_STAMP | {"limit_rows": 100})

    job.run_features_job(schema["session"], PROJECT, DEMO_PROJECT, "features.yaml", GIT_COMMIT)

    assert stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1")["limit_rows"] == 100


def test_the_features_table_made_from_a_full_pull_has_no_limit_rows_in_its_stamp(schema):
    put_table(schema, "CUSTOMER_CHURN", demo_rows().head(100), PULL_STAMP)

    job.run_features_job(schema["session"], PROJECT, DEMO_PROJECT, "features.yaml", GIT_COMMIT)

    assert "limit_rows" not in stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1")


@pytest.mark.parametrize(
    ("stamp", "overwrite", "message"),
    [
        (FEATURES_STAMP, False, r"^The table CUSTOMER_CHURN_FEATURES_V1 already exists: "),
        (None, True, r"^The table CUSTOMER_CHURN_FEATURES_V1 has no table stamp"),
        (PULL_STAMP, True, r"^The table CUSTOMER_CHURN_FEATURES_V1 was written by the pull settings file pull.yaml"),
    ],
)
def test_the_features_stage_stops_before_reading_when_its_table_may_not_be_written(
    schema, tmp_path, stamp, overwrite, message
):
    folder = demo_project_with(tmp_path, "features.yaml", {"overwrite": overwrite})
    put_table(schema, "CUSTOMER_CHURN", demo_rows().head(100), PULL_STAMP)
    put_table(schema, "CUSTOMER_CHURN_FEATURES_V1", KEPT, stamp)

    with pytest.raises(ValueError, match=message):
        job.run_features_job(schema["session"], PROJECT, folder, "features.yaml", GIT_COMMIT)

    assert schema["calls"] == []
    assert table(schema, "CUSTOMER_CHURN_FEATURES_V1").equals(KEPT)


# --- the end-to-end run -----------------------------------------------------

# The demo project's three settings files of an end-to-end run.
END_TO_END = ["pull.yaml", "features.yaml", "experiments/base.yaml"]


def test_an_end_to_end_run_runs_the_pull_the_features_stage_and_the_experiment_in_order(schema, tmp_path):
    job.run_end_to_end_job(schema["session"], PROJECT, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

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


def test_under_keep_rows_tables_an_end_to_end_run_writes_both_tables_as_transient_tables_with_their_stamps(
    schema, tmp_path
):
    job.run_end_to_end_job(schema["session"], PROJECT, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    assert table_type_of(schema, "CUSTOMER_CHURN") == "transient"
    assert table_type_of(schema, "CUSTOMER_CHURN_FEATURES_V1") == "transient"
    assert stamp_of(schema, "CUSTOMER_CHURN")["stage"] == "pull"
    assert stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1")["stage"] == "features"


def test_an_end_to_end_run_with_limit_rows_stamps_both_its_tables_as_a_subset(schema, tmp_path):
    folder = demo_project_with(tmp_path, "pull.yaml", {"limit_rows": 1_000})

    job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert stamp_of(schema, "CUSTOMER_CHURN")["limit_rows"] == 1_000
    assert stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1")["limit_rows"] == 1_000


def test_under_keep_rows_temporary_tables_an_end_to_end_run_writes_both_tables_as_temporary_tables_with_no_stamp(
    schema, tmp_path
):
    job.run_end_to_end_job(schema["session"], TEMPORARY, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    assert table_type_of(schema, "CUSTOMER_CHURN") == "temporary"
    assert table_type_of(schema, "CUSTOMER_CHURN_FEATURES_V1") == "temporary"
    assert stamp_of(schema, "CUSTOMER_CHURN") is None
    assert stamp_of(schema, "CUSTOMER_CHURN_FEATURES_V1") is None
    # Each stage still reads the table the stage before wrote, and the experiment finishes.
    assert schema["calls"][1:] == [
        ("write_table", "CUSTOMER_CHURN"),
        ("read_table", "CUSTOMER_CHURN"),
        ("write_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
    ]


def test_under_keep_rows_none_an_end_to_end_run_writes_and_reads_no_table_and_the_experiment_finishes(
    schema, tmp_path, capsys
):
    metrics = job.run_end_to_end_job(schema["session"], NONE, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    assert [call[0] for call in schema["calls"]] == ["run_sql", "log_record"]
    assert schema["calls"][-1] == ("log_record", "finished")
    assert schema["session"].tables == {}
    assert metrics is not None
    # The table name stays in the settings, and is recorded, though no table of that name was read.
    settings = yaml.safe_load((tmp_path / "record" / "settings.yaml").read_text(encoding="utf-8"))
    assert settings["table"] == "CUSTOMER_CHURN_FEATURES_V1"
    out = capsys.readouterr().out.splitlines()
    assert "The pull handed on 4,978 rows and 21 columns to the features stage, writing no table." in out
    assert "The features stage handed on 4,978 rows and 23 columns to the experiments, writing no table." in out


@pytest.mark.parametrize("stamp", [PULL_STAMP, None])
def test_under_keep_rows_temporary_tables_a_name_a_kept_table_has_stops_the_pull_before_its_sql_runs(
    schema, tmp_path, stamp
):
    # The demo pull says overwrite: false; under tables its own table would be refused for that, here for its name.
    put_table(schema, "CUSTOMER_CHURN", KEPT, stamp)

    with pytest.raises(ValueError) as refused:
        job.run_end_to_end_job(schema["session"], TEMPORARY, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    assert str(refused.value) == (
        "The table CUSTOMER_CHURN already exists, and under keep_rows: temporary_tables a temporary table of "
        "that name would hide it for the job's session: give the table a new name."
    )
    assert schema["calls"] == []
    assert table(schema, "CUSTOMER_CHURN").equals(KEPT)


def test_an_end_to_end_run_stops_at_the_first_stage_that_fails(schema, tmp_path):
    put_table(schema, "CUSTOMER_CHURN_FEATURES_V1", KEPT, FEATURES_STAMP)

    with pytest.raises(ValueError, match=r"^The table CUSTOMER_CHURN_FEATURES_V1 already exists: "):
        job.run_end_to_end_job(schema["session"], PROJECT, DEMO_PROJECT, END_TO_END, None, tmp_path / "record")

    # The pull ran and wrote its table; the features stage stopped; the experiment never ran.
    assert schema["calls"][1:] == [("write_table", "CUSTOMER_CHURN")]
    assert not (tmp_path / "record").exists()


def test_a_failed_experiment_in_an_end_to_end_run_is_logged_failed_and_fails_the_run(schema, tmp_path):
    folder = demo_project_with(tmp_path, "experiments/base.yaml", {"features": ["tenure_months", "not_a_column"]})

    with pytest.raises(ValueError, match="not_a_column"):
        job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert schema["calls"][-1] == ("log_record", "failed")


def test_an_end_to_end_run_checks_all_three_settings_files_before_the_pull_runs(schema, tmp_path):
    folder = demo_project_with(tmp_path, "experiments/base.yaml", {"sed": 8})

    with pytest.raises(ValueError) as stopped:
        job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert str(stopped.value) == (
        "The experiment settings file experiments/base.yaml fails its check: Unknown experiment setting 'sed'."
    )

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
        job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END, None, tmp_path / "record")

    assert str(stopped.value) == message
    assert schema["calls"] == []


# --- an end-to-end run of a folder of experiment settings files -------------

# The demo project's end-to-end run, given its folder of experiments in place of one experiment settings file.
END_TO_END_FOLDER = ["pull.yaml", "features.yaml", "experiments"]
# An ablation of base.yaml that names a column the features table lacks, so it resolves but its experiment fails.
MISSING_COLUMN_YAML = (
    "base: base.yaml\nhypothesis: A column that is not there.\nfeatures: [tenure_months, not_a_column]\n"
)


def demo_project_with_experiments(tmp_path: Path, experiments: dict[str, str]) -> Path:
    """A copy of the demo project in tmp_path whose experiments folder holds base.yaml and the files ``experiments``,
    each name mapped to its text, and no other, so that a batch of it runs in seconds."""
    folder = demo_project_with(tmp_path, "pull.yaml", {})
    for path in (folder / "experiments").glob("*.yaml"):
        if path.name != "base.yaml":
            path.unlink()
    for name, text in experiments.items():
        (folder / "experiments" / name).write_text(text, encoding="utf-8")
    return folder


def test_an_end_to_end_run_given_a_folder_runs_its_experiments_after_one_pull_in_name_order(schema, tmp_path, capsys):
    drop_income = (DEMO_PROJECT / "experiments" / "drop_income.yaml").read_text(encoding="utf-8")
    folder = demo_project_with_experiments(tmp_path, {"drop_income.yaml": drop_income, "a_ablation.yaml": drop_income})

    closing = job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END_FOLDER, None, tmp_path / "records")

    assert schema["calls"][1:] == [
        ("write_table", "CUSTOMER_CHURN"),
        ("read_table", "CUSTOMER_CHURN"),
        ("write_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
    ]
    assert [call[0] for call in schema["calls"]].count("run_sql") == 1
    assert closing["settings_file"].tolist() == ["a_ablation.yaml", "base.yaml", "drop_income.yaml"]
    assert closing["status"].tolist() == ["finished", "finished", "finished"]
    out = capsys.readouterr().out
    assert "Experiment 3 of 3: drop_income.yaml" in out
    assert out.endswith(closing.to_string(index=False) + "\n")


def test_a_failed_experiment_of_the_folder_stops_none_after_it_and_fails_the_run_after_the_closing_table(
    schema, tmp_path, capsys
):
    folder = demo_project_with_experiments(tmp_path, {"a_missing_column.yaml": MISSING_COLUMN_YAML})

    with pytest.raises(RuntimeError) as failed:
        job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END_FOLDER, None, tmp_path / "records")

    assert str(failed.value) == "1 of the 2 experiments of the batch failed: see the closing table."
    assert [call for call in schema["calls"] if call[0] == "log_record"] == [
        ("log_record", "failed"),
        ("log_record", "finished"),
    ]
    out = capsys.readouterr().out
    assert "a_missing_column.yaml   failed" in out
    assert "base.yaml finished" in out
    assert (tmp_path / "records" / "a_missing_column" / "traceback.txt").exists()


def test_an_experiment_of_the_folder_that_reads_another_table_stops_the_run_before_the_pull_naming_both(
    schema, tmp_path
):
    old_table = "base: base.yaml\nhypothesis: The old features.\ntable: CUSTOMER_CHURN_FEATURES_V0\n"
    folder = demo_project_with_experiments(tmp_path, {"old_table.yaml": old_table})

    with pytest.raises(ValueError) as stopped:
        job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END_FOLDER, None, tmp_path / "records")

    assert str(stopped.value) == (
        "The experiment experiments/old_table.yaml reads CUSTOMER_CHURN_FEATURES_V0, not CUSTOMER_CHURN_FEATURES_V1, "
        "the table the features stage writes."
    )
    assert schema["calls"] == []
    assert not (tmp_path / "records").exists()


def test_an_experiment_of_the_folder_that_fails_its_check_stops_the_run_before_the_pull_naming_its_file(
    schema, tmp_path
):
    folder = demo_project_with_experiments(tmp_path, {"bad_seed.yaml": 'base: base.yaml\nseed: "7"\n'})

    with pytest.raises(ValueError) as stopped:
        job.run_end_to_end_job(schema["session"], PROJECT, folder, END_TO_END_FOLDER, None, tmp_path / "records")

    assert str(stopped.value).startswith(
        "The experiment settings file experiments/bad_seed.yaml fails its check: Setting 'seed' must be a whole number"
    )
    assert schema["calls"] == []


def test_under_keep_rows_temporary_tables_every_experiment_of_the_folder_reads_the_temporary_features_table(
    schema, tmp_path
):
    drop_income = (DEMO_PROJECT / "experiments" / "drop_income.yaml").read_text(encoding="utf-8")
    folder = demo_project_with_experiments(tmp_path, {"drop_income.yaml": drop_income})

    closing = job.run_end_to_end_job(
        schema["session"], TEMPORARY, folder, END_TO_END_FOLDER, None, tmp_path / "records"
    )

    assert table_type_of(schema, "CUSTOMER_CHURN_FEATURES_V1") == "temporary"
    assert schema["calls"][3:] == [
        ("write_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
        ("read_table", "CUSTOMER_CHURN_FEATURES_V1"),
        ("log_record", "finished"),
    ]
    assert closing["status"].tolist() == ["finished", "finished"]


def test_under_keep_rows_none_every_experiment_of_the_folder_runs_on_the_rows_handed_on_and_no_table_is_written(
    schema, tmp_path
):
    folder = demo_project_with_experiments(tmp_path, {"a_missing_column.yaml": MISSING_COLUMN_YAML})

    with pytest.raises(RuntimeError, match=r"^1 of the 2 experiments of the batch failed"):
        job.run_end_to_end_job(schema["session"], NONE, folder, END_TO_END_FOLDER, None, tmp_path / "records")

    # One pull, no table written or read, and each experiment's record logged as it ended, a failure stopping none.
    assert schema["calls"][1:] == [("log_record", "failed"), ("log_record", "finished")]
    assert [call[0] for call in schema["calls"]].count("run_sql") == 1
    assert schema["session"].tables == {}
    assert (tmp_path / "records" / "base" / "settings.yaml").exists()


def test_every_experiment_of_the_demo_projects_folder_reads_the_table_its_features_stage_writes():
    job.check_end_to_end_settings(DEMO_PROJECT, END_TO_END_FOLDER)


# --- keep_rows: temporary_tables and none allow only an end-to-end run ------


@pytest.mark.parametrize("keep_rows", ["temporary_tables", "none"])
@pytest.mark.parametrize(
    ("stage", "settings"),
    [("pull", "pull.yaml"), ("features", "features.yaml"), ("experiment", "experiments/base.yaml"),
     ("experiment", "experiments")],
)  # fmt: skip
def test_under_keep_rows_temporary_tables_or_none_the_job_refuses_a_stage_alone_before_its_session_starts(
    monkeypatch, tmp_path, stage, settings, keep_rows
):
    folder = demo_project_with(tmp_path, "project.yaml", {"keep_rows": keep_rows})
    directory = tmp_path / "job"
    directory.mkdir()
    submit.job_directory(folder, directory)
    job_in_directory = load_script(directory / "job_entry.py")
    session = StandInSession()
    monkeypatch.setattr(job_in_directory.snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError) as refused:
        job_in_directory.main([stage, settings, "--role", "AT_DS_TOOLKIT_ROLE"])

    assert str(refused.value) == (
        f"Under keep_rows: {keep_rows} no table outlives the job, so the {stage} stage cannot run alone: "
        "submit an end-to-end run."
    )
    assert session.statements == []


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


def test_an_end_to_end_run_given_a_folder_passes_it_through_both_scripts():
    passed = submit.job_arguments("end_to_end", "pull.yaml", "DS_ROLE", None, ["features.yaml", "experiments"])

    assert job.parse_arguments(passed).more_settings == ["features.yaml", "experiments"]


def test_both_scripts_refuse_skip_finished_with_an_end_to_end_run_as_a_try_always_pulls(capsys):
    argv = ["end_to_end", "pull.yaml", "features.yaml", "experiments", "--skip-finished"]
    refused = (
        "--skip-finished is for the experiment stage, given a folder of settings files: "
        "an end-to-end run always pulls, and runs every experiment of its folder"
    )

    with pytest.raises(SystemExit):
        job.parse_arguments([*argv, "--role", "DS_ROLE"])
    assert refused in capsys.readouterr().err

    with pytest.raises(SystemExit):
        submit.parse_arguments(["projects/customer_churn", *argv])
    assert refused in capsys.readouterr().err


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
