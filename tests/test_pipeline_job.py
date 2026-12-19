"""The job entry, scripts/job_entry.py, and the submit command, scripts/submit_job.py, of the training pipeline.

CI has no Snowflake connection (ADR 0005), so these tests run what needs
none: the arguments of each script, the job's directory the submit command
builds, the git commit it reads, and the job entry's experiment with the
Snowflake module's reading and logging replaced by stand-ins that hand over
a table and keep what would be logged. Each script is loaded from its file,
as the job and the owner run it.
"""

import io
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import random_search
from at_ds_toolkit.pipeline.record import settings_hash

from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import load_script
from data.pipeline_settings import EXPERIMENT, EXPERIMENT_RESOLVED, EXPERIMENT_YAML
from data.pipeline_snowflake import StandInSession, StandInTracking, stand_in_session_class

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

job = load_script(REPO_DIR / "scripts" / "job_entry.py")
submit = load_script(REPO_DIR / "scripts" / "submit_job.py")

# The project settings the job entry is handed: the experiment reads its table in the database and schema, and logs to
# the Snowflake experiment.
PROJECT = {"database": "AT_DS_TOOLKIT", "schema": "PIPELINE", "snowflake_experiment": "CHURN"}


# --- the job entry's arguments ------------------------------------------------


def test_job_entry_takes_a_stage_a_settings_path_the_role_and_the_git_commit():
    arguments = job.parse_arguments(["experiment", "experiments/base.yaml", "--role", "DS_ROLE", "--git-commit", "abc"])

    assert (arguments.stage, arguments.settings, arguments.role, arguments.git_commit) == (
        "experiment",
        "experiments/base.yaml",
        "DS_ROLE",
        "abc",
    )


def test_job_entry_runs_with_no_git_commit_when_none_is_passed():
    assert job.parse_arguments(["experiment", "experiments/base.yaml", "--role", "DS_ROLE"]).git_commit is None


def test_job_entry_refuses_to_run_with_no_role_to_check_its_own_against(capsys):
    with pytest.raises(SystemExit):
        job.parse_arguments(["experiment", "experiments/base.yaml"])
    assert "--role" in capsys.readouterr().err


def test_job_entry_refuses_a_stage_it_does_not_run(capsys):
    with pytest.raises(SystemExit):
        job.parse_arguments(["deploy", "deploy.yaml", "--role", "DS_ROLE"])
    assert "invalid choice: 'deploy'" in capsys.readouterr().err


# --- the job entry's experiment, with stand-ins for the Snowflake module ---


@pytest.fixture
def snowflake_calls(monkeypatch):
    """Replace the Snowflake module's read_table and log_record in the job entry, and return what each was called with.

    read_table hands back the shared experiment rows, and fails a test that
    names a database or schema other than the project's. log_record keeps its
    arguments, with the names of the record folder's files as they were
    when it was called.
    """
    calls = {"read_table": [], "log_record": []}

    def read_table(session, database, schema, name):
        assert (database, schema) == (PROJECT["database"], PROJECT["schema"])
        calls["read_table"].append(name)
        return experiment_rows()

    def log_record(session, snowflake_experiment, run_name, record_folder, settings, metrics, failed):
        files = sorted(path.name for path in Path(record_folder).iterdir())
        calls["log_record"].append(
            {
                "snowflake_experiment": snowflake_experiment,
                "run_name": run_name,
                "files": files,
                "record_folder": Path(record_folder),
                "settings": settings,
                "metrics": metrics,
                "failed": failed,
            }
        )

    monkeypatch.setattr(job.snowflake, "read_table", read_table)
    monkeypatch.setattr(job.snowflake, "log_record", log_record)
    return calls


def project_folder(tmp_path: Path, settings_text: str) -> Path:
    """A project folder in tmp_path whose experiments folder holds one settings file, base.yaml, of settings_text."""
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "base.yaml").write_text(settings_text, encoding="utf-8")
    return tmp_path


def test_the_job_entry_reads_the_table_runs_the_experiment_and_logs_its_record_to_a_run(tmp_path, snowflake_calls):
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    metrics = job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", "abc123", tmp_path / "record")

    assert snowflake_calls["read_table"] == ["CHURN_FEATURES_V1"]
    [logged] = snowflake_calls["log_record"]
    assert logged["snowflake_experiment"] == "CHURN"
    assert re.fullmatch(r"BASE_\d{8}_\d{6}", logged["run_name"])
    assert logged["settings"] == EXPERIMENT_RESOLVED
    # The metrics table returned is the one logged, held in memory.
    assert isinstance(metrics, pd.DataFrame)
    assert logged["metrics"] is metrics
    assert logged["failed"] is False
    record_files = {"settings.yaml", "metrics.csv", "metrics_key.csv", "model.pkl", "log.txt", "run_facts.yaml"}
    assert record_files <= set(logged["files"])
    assert "git_commit: abc123" in (logged["record_folder"] / "run_facts.yaml").read_text(encoding="utf-8")


def test_a_failed_experiment_logs_its_record_with_its_traceback_to_a_run_marked_failed_and_fails_the_job(
    tmp_path, snowflake_calls
):
    folder = project_folder(tmp_path, EXPERIMENT_YAML.replace("churned", "no_such_column"))

    with pytest.raises(ValueError, match="no_such_column"):
        job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", None, tmp_path / "record")

    assert snowflake_calls["read_table"] == ["CHURN_FEATURES_V1"]
    [logged] = snowflake_calls["log_record"]
    assert logged["failed"] is True
    assert logged["metrics"] is None
    assert logged["settings"] == EXPERIMENT_RESOLVED | {"target": "no_such_column"}
    assert "traceback.txt" in logged["files"]
    log = (logged["record_folder"] / "log.txt").read_text(encoding="utf-8")
    assert log.splitlines()[-1].startswith("The experiment failed: ValueError:")


def test_a_settings_file_that_fails_its_check_is_logged_failed_with_its_traceback_and_no_settings(
    tmp_path, snowflake_calls
):
    folder = project_folder(tmp_path, EXPERIMENT_YAML + "sed: 8\n")

    with pytest.raises(ValueError, match="Unknown experiment setting 'sed'"):
        job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", None, tmp_path / "record")

    assert snowflake_calls["read_table"] == []
    [logged] = snowflake_calls["log_record"]
    assert (logged["failed"], logged["settings"], logged["metrics"]) == (True, None, None)
    assert "traceback.txt" in logged["files"]
    log = (logged["record_folder"] / "log.txt").read_text(encoding="utf-8")
    assert log.splitlines()[-1] == "The experiment failed: ValueError: Unknown experiment setting 'sed'."


def test_a_settings_file_that_cannot_be_read_is_logged_failed_with_no_settings(tmp_path, snowflake_calls):
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    with pytest.raises(FileNotFoundError):
        job.run_experiment_job(None, PROJECT, folder, "experiments/missing.yaml", None, tmp_path / "record")

    [logged] = snowflake_calls["log_record"]
    assert (logged["failed"], logged["settings"], logged["metrics"]) == (True, None, None)
    assert re.fullmatch(r"MISSING_\d{8}_\d{6}", logged["run_name"])


def fail(*args, **kwargs):
    """Stand in for the metrics table, and raise."""
    raise ValueError("Made to fail.")


def test_an_experiment_whose_metrics_table_failed_is_logged_finished_with_no_metrics(
    tmp_path, snowflake_calls, monkeypatch
):
    monkeypatch.setattr(pipeline.evaluation, "metrics_table", fail)
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", None, tmp_path / "record")

    [logged] = snowflake_calls["log_record"]
    assert (logged["failed"], logged["metrics"]) == (False, None)
    assert "metrics.csv" not in logged["files"]
    assert "metrics_key.csv" not in logged["files"]


def test_a_batch_job_row_of_an_experiment_whose_metrics_table_failed_is_finished_with_the_value_missing(
    tmp_path, snowflake_calls, monkeypatch
):
    monkeypatch.setattr(pipeline.evaluation, "metrics_table", fail)
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=False)

    assert table["status"].tolist() == ["finished"]
    assert table["main_metric"].tolist() == ["auc"]
    assert table[["test_value", "validation_value"]].isna().all().all()


def test_a_batch_job_row_gives_the_main_metric_at_full_precision_while_metrics_csv_holds_it_rounded(
    tmp_path, snowflake_calls
):
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=False)

    [logged] = snowflake_calls["log_record"]
    metrics = logged["metrics"]
    is_auc = (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")
    auc = metrics[is_auc].set_index("row_set")["value"]
    assert table.loc[0, ["test_value", "validation_value"]].tolist() == [auc["test"], auc["validation"]]
    assert auc["test"] != round(auc["test"], 3)
    written = pd.read_csv(tmp_path / "records" / "base" / "metrics.csv")
    written_auc = written[(written["segment"] == "(all rows)") & (written["metric"] == "auc")].set_index("row_set")
    assert written_auc.loc["test", "value"] == round(auc["test"], 3)


def test_the_job_entry_tunes_an_experiment_with_snowflakes_tuner(tmp_path, snowflake_calls, monkeypatch):
    tuned = []

    def tuner(score, ranges, trials, search, seed, higher_is_better):
        tuned.append((ranges, trials, search))
        return random_search(score, ranges, trials, "random", seed, higher_is_better)

    monkeypatch.setattr(job.snowflake, "tuner", tuner)
    tune = "tune:\n  metric: auc\n  trials: 3\n  search: bayes\n  ranges: {num_leaves: [2, 15]}\n"
    folder = project_folder(tmp_path, EXPERIMENT_YAML + tune)

    job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", None, tmp_path / "record")

    assert tuned == [({"num_leaves": [2, 15]}, 3, "bayes")]
    [logged] = snowflake_calls["log_record"]
    assert logged["failed"] is False
    assert "trials.csv" in logged["files"]


# --- the job entry's experiment batch: a folder of settings files, in one job ---


def test_job_entry_takes_skip_finished_and_runs_without_it_by_default():
    assert job.parse_arguments(["experiment", "experiments", "--role", "R"]).skip_finished is False
    assert job.parse_arguments(["experiment", "experiments", "--role", "R", "--skip-finished"]).skip_finished is True


# An ablation of base.yaml that runs, and one that fails the check of settings; its name sorts it first.
FEWER_TREES_YAML = "base: base.yaml\nhypothesis: Ten trees do as well as twenty.\nhyperparameters: {n_estimators: 10}\n"
BAD_SEED_YAML = 'base: base.yaml\nseed: "7"\n'
FEWER_TREES = EXPERIMENT_RESOLVED | {
    "hypothesis": "Ten trees do as well as twenty.",
    "hyperparameters": EXPERIMENT["hyperparameters"] | {"n_estimators": 10},
}


def batch_project(tmp_path: Path) -> Path:
    """A project folder whose experiments folder holds a_bad_seed.yaml, base.yaml and fewer_trees.yaml."""
    folder = project_folder(tmp_path, EXPERIMENT_YAML)
    (folder / "experiments" / "a_bad_seed.yaml").write_text(BAD_SEED_YAML, encoding="utf-8")
    (folder / "experiments" / "fewer_trees.yaml").write_text(FEWER_TREES_YAML, encoding="utf-8")
    return folder


def test_a_batch_job_logs_each_experiment_to_its_own_run_as_it_ends_and_a_failure_stops_none(
    tmp_path, snowflake_calls, monkeypatch
):
    folder = batch_project(tmp_path)
    records = tmp_path / "records"
    folders_when_logged = []
    log_record = job.snowflake.log_record

    def log_record_noting_the_records_written(session, snowflake_experiment, run_name, record_folder, **logged):
        folders_when_logged.append(sorted(path.name for path in records.iterdir()))
        log_record(session, snowflake_experiment, run_name, record_folder, **logged)

    monkeypatch.setattr(job.snowflake, "log_record", log_record_noting_the_records_written)

    job.run_batch_job(None, PROJECT, folder, "experiments", "abc123", records, skip_finished=False)

    logged = snowflake_calls["log_record"]
    assert [call["run_name"][: -len("_20261215_150427")] for call in logged] == ["A_BAD_SEED", "BASE", "FEWER_TREES"]
    assert [call["failed"] for call in logged] == [True, False, False]
    # Each run is logged when its experiment ends, before the next experiment starts.
    assert folders_when_logged == [["a_bad_seed"], ["a_bad_seed", "base"], ["a_bad_seed", "base", "fewer_trees"]]
    assert [call["settings"] for call in logged] == [None, EXPERIMENT_RESOLVED, FEWER_TREES]
    assert snowflake_calls["read_table"] == ["CHURN_FEATURES_V1", "CHURN_FEATURES_V1"]


def test_a_batch_job_ends_with_a_closing_table_of_each_experiment_and_its_run(tmp_path, snowflake_calls, capsys):
    folder = batch_project(tmp_path)

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=False)

    run_names = [call["run_name"] for call in snowflake_calls["log_record"]]
    assert table.columns.tolist() == [
        "settings_file",
        "status",
        "main_metric",
        "test_value",
        "validation_value",
        "run_time_seconds",
        "error",
        "run_name",
    ]
    assert table["settings_file"].tolist() == ["a_bad_seed.yaml", "base.yaml", "fewer_trees.yaml"]
    assert table["status"].tolist() == ["failed", "finished", "finished"]
    assert table["main_metric"].tolist() == [None, "auc", "auc"]
    assert table["error"].tolist() == ["TypeError: Setting 'seed' must be a whole number, not '7'.", None, None]
    assert table["run_name"].tolist() == run_names
    assert capsys.readouterr().out.endswith(table.to_string(index=False) + "\n")
    # The same experiments run as a plain experiment batch, on the rows the stand-in read_table hands over.
    plain = pipeline.run_batch(folder / "experiments", experiment_rows(), tmp_path / "plain_records")
    pd.testing.assert_frame_equal(table[["test_value", "validation_value"]], plain[["test_value", "validation_value"]])
    assert table.loc[0, ["test_value", "validation_value"]].isna().all()


def test_a_log_call_that_raises_ends_its_run_failed_so_the_next_experiment_of_the_batch_still_logs(
    tmp_path, monkeypatch
):
    # The Snowflake module's own log_record runs, against stand-ins: the tracking holds one active run for the whole
    # job, and its first log_metrics raises, while base.yaml is logged.
    monkeypatch.setattr(job.snowflake, "read_table", lambda session, database, schema, name: experiment_rows())
    monkeypatch.setattr(job.snowflake, "ExperimentTracking", StandInTracking)
    session = StandInSession(raise_in="log_metrics")
    folder = batch_project(tmp_path)

    table = job.run_batch_job(session, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=False)

    assert table["status"].tolist() == ["failed", "failed", "finished"]
    assert table["error"].tolist()[1:] == ["RuntimeError: log_metrics failed.", None]
    statuses = {name[: -len("_20261215_150427")]: status for name, status in session.runs["CHURN"].items()}
    assert statuses == {"A_BAD_SEED": "FAILED", "BASE": "FAILED", "FEWER_TREES": "FINISHED"}
    assert session.active is None


def test_a_batch_job_with_a_failed_experiment_fails_the_job_after_its_closing_table():
    table = pd.DataFrame({"settings_file": ["a.yaml", "b.yaml", "c.yaml"], "status": ["failed", "skipped", "finished"]})

    with pytest.raises(RuntimeError, match=r"^1 of the 3 experiments of the batch failed: see the closing table\.$"):
        job.fail_when_any_failed(table)

    job.fail_when_any_failed(table.iloc[1:])


def test_a_batch_job_reads_no_runs_without_skip_finished(tmp_path, snowflake_calls, monkeypatch):
    def read_runs(session, snowflake_experiment):
        raise AssertionError("The runs were read without skip_finished.")

    monkeypatch.setattr(job.snowflake, "read_run_statuses", read_runs)
    monkeypatch.setattr(job.snowflake, "read_run_settings", read_runs)
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=False)

    assert table["status"].tolist() == ["finished"]


def test_with_skip_finished_a_batch_job_skips_a_settings_file_with_a_finished_run_of_the_same_settings(
    tmp_path, snowflake_calls, monkeypatch
):
    # base.yaml finished with the same settings; fewer_trees.yaml finished with settings since changed, and failed
    # with its settings as they are; a_bad_seed.yaml has never run.
    run_names = ["BASE_20261214_090000", "FEWER_TREES_20261214_090500", "FEWER_TREES_20261214_091000"]
    statuses = pd.DataFrame({"run_name": run_names, "status": ["FINISHED", "FINISHED", "FAILED"]})
    settings = pd.DataFrame(
        {
            "run_name": run_names,
            "settings_hash": [settings_hash(EXPERIMENT_RESOLVED), "an earlier hash", settings_hash(FEWER_TREES)],
        }
    )
    read = []

    def read_run_statuses(session, snowflake_experiment):
        read.append(("statuses", snowflake_experiment))
        return statuses

    def read_run_settings(session, snowflake_experiment):
        read.append(("settings", snowflake_experiment))
        return settings

    monkeypatch.setattr(job.snowflake, "read_run_statuses", read_run_statuses)
    monkeypatch.setattr(job.snowflake, "read_run_settings", read_run_settings)
    folder = batch_project(tmp_path)

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=True)

    # The runs are read once, before the first experiment.
    assert read == [("settings", "CHURN"), ("statuses", "CHURN")]
    logged = [call["run_name"][: -len("_20261215_150427")] for call in snowflake_calls["log_record"]]
    assert logged == ["A_BAD_SEED", "FEWER_TREES"]
    assert table["status"].tolist() == ["failed", "skipped", "finished"]
    skipped = table.iloc[1]
    assert (skipped["run_name"], skipped["main_metric"], skipped["error"]) == ("BASE_20261214_090000", None, None)
    assert not (tmp_path / "records" / "base").exists()


def test_with_skip_finished_a_run_hashed_without_the_filled_defaults_does_not_skip_its_settings_file(
    tmp_path, snowflake_calls, monkeypatch
):
    # A run from before the resolved settings held every default: its hash is of the settings file laid over its base
    # alone, so the first batch with skip_finished after the change runs the settings file again.
    statuses = pd.DataFrame({"run_name": ["BASE_20261214_090000"], "status": ["FINISHED"]})
    settings = pd.DataFrame({"run_name": ["BASE_20261214_090000"], "settings_hash": [settings_hash(EXPERIMENT)]})
    monkeypatch.setattr(job.snowflake, "read_run_statuses", lambda session, snowflake_experiment: statuses)
    monkeypatch.setattr(job.snowflake, "read_run_settings", lambda session, snowflake_experiment: settings)
    folder = project_folder(tmp_path, EXPERIMENT_YAML)

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=True)

    assert table["status"].tolist() == ["finished"]
    [logged] = snowflake_calls["log_record"]
    assert logged["settings"] == EXPERIMENT_RESOLVED


def test_a_batch_job_tunes_each_experiment_with_a_tune_section_with_snowflakes_tuner(
    tmp_path, snowflake_calls, monkeypatch
):
    tuned = []

    def tuner(score, ranges, trials, search, seed, higher_is_better):
        tuned.append((ranges, trials, search))
        return random_search(score, ranges, trials, "random", seed, higher_is_better)

    monkeypatch.setattr(job.snowflake, "tuner", tuner)
    folder = project_folder(tmp_path, EXPERIMENT_YAML)
    tuned_yaml = "base: base.yaml\ntune: {metric: auc, trials: 3, search: bayes, ranges: {num_leaves: [2, 15]}}\n"
    (folder / "experiments" / "tuned.yaml").write_text(tuned_yaml, encoding="utf-8")

    table = job.run_batch_job(None, PROJECT, folder, "experiments", None, tmp_path / "records", skip_finished=False)

    assert table["status"].tolist() == ["finished", "finished"]
    assert tuned == [({"num_leaves": [2, 15]}, 3, "bayes")]
    assert "trials.csv" in snowflake_calls["log_record"][1]["files"]


# --- the submit command's arguments -----------------------------------------


def test_submit_takes_a_project_folder_a_stage_and_a_settings_path_and_the_default_connection():
    arguments = submit.parse_arguments(["projects/customer_churn", "experiment", "experiments/base.yaml"])

    assert (arguments.project, arguments.stage, arguments.settings) == (
        "projects/customer_churn",
        "experiment",
        "experiments/base.yaml",
    )
    assert arguments.connection is None
    given = ["projects/customer_churn", "experiment", "experiments/base.yaml", "--connection", "at_ds_toolkit"]
    assert submit.parse_arguments(given).connection == "at_ds_toolkit"


def test_submit_offers_the_stages_the_job_entry_runs(capsys):
    assert submit.STAGES == job.STAGES

    with pytest.raises(SystemExit):
        submit.parse_arguments(["projects/customer_churn", "deploy", "deploy.yaml"])
    assert "invalid choice: 'deploy'" in capsys.readouterr().err


def test_the_job_entry_reads_back_the_arguments_the_submit_command_passes():
    passed = submit.job_arguments("experiment", "experiments/base.yaml", "DS_ROLE", "abc123")
    arguments = job.parse_arguments(passed)

    assert passed == ["experiment", "experiments/base.yaml", "--role", "DS_ROLE", "--git-commit", "abc123"]
    assert (arguments.stage, arguments.settings, arguments.role, arguments.git_commit) == (
        "experiment",
        "experiments/base.yaml",
        "DS_ROLE",
        "abc123",
    )


def test_the_submit_command_takes_skip_finished_and_passes_it_to_the_job_entry():
    given = ["projects/customer_churn", "experiment", "experiments", "--skip-finished"]
    assert submit.parse_arguments(given).skip_finished is True
    assert submit.parse_arguments(given[:-1]).skip_finished is False

    passed = submit.job_arguments("experiment", "experiments", "DS_ROLE", "abc123", skip_finished=True)

    assert passed == ["experiment", "experiments", "--role", "DS_ROLE", "--git-commit", "abc123", "--skip-finished"]
    assert job.parse_arguments(passed).skip_finished is True
    assert "--skip-finished" not in submit.job_arguments("experiment", "experiments", "DS_ROLE", "abc123")


def test_submit_refuses_skip_finished_for_any_stage_but_the_experiment(capsys):
    with pytest.raises(SystemExit):
        submit.parse_arguments(["projects/customer_churn", "pull", "pull.yaml", "--skip-finished"])
    assert "--skip-finished is for the experiment stage" in capsys.readouterr().err


def test_with_no_git_commit_the_submit_command_passes_none():
    passed = submit.job_arguments("experiment", "experiments/base.yaml", "DS_ROLE", None)

    assert passed == ["experiment", "experiments/base.yaml", "--role", "DS_ROLE"]


def test_the_settings_path_is_passed_with_forward_slashes_whatever_the_owners_machine():
    passed = submit.job_arguments("experiment", Path("experiments") / "base.yaml", "DS_ROLE", None)

    assert passed[1] == "experiments/base.yaml"


# --- what the submit command checks and reads on the owner's machine ---------


def test_submit_stops_before_connecting_when_the_settings_file_is_not_in_the_project_folder():
    with pytest.raises(
        ValueError, match=r"^No settings file or folder experiments/nothing\.yaml in the project folder "
    ):
        submit.check_settings_path(DEMO_PROJECT, "experiments/nothing.yaml")

    submit.check_settings_path(DEMO_PROJECT, "experiments/base.yaml")


def test_submit_takes_a_folder_of_settings_files_as_well_as_one_file():
    submit.check_settings_path(DEMO_PROJECT, "experiments")

    with pytest.raises(ValueError, match=r"^No settings file or folder nothing in the project folder "):
        submit.check_settings_path(DEMO_PROJECT, "nothing")


def test_submit_stops_before_connecting_when_skip_finished_is_given_with_one_settings_file():
    with pytest.raises(ValueError, match=r"^--skip-finished skips settings files of a batch: give a folder"):
        submit.check_skip_finished(DEMO_PROJECT, "experiments/base.yaml", True)

    submit.check_skip_finished(DEMO_PROJECT, "experiments", True)
    submit.check_skip_finished(DEMO_PROJECT, "experiments/base.yaml", False)


def test_submit_reads_the_git_commit_of_the_project_folder():
    assert re.fullmatch(r"[0-9a-f]{40}", submit.read_git_commit(DEMO_PROJECT))


def test_submit_reads_no_git_commit_for_a_project_folder_outside_git(tmp_path, capsys):
    assert submit.read_git_commit(tmp_path) is None
    assert "no git commit" in capsys.readouterr().out


# --- the job's directory ------------------------------------------------------


def test_the_jobs_directory_holds_the_job_entry_and_the_project_folder_without_its_caches(tmp_path):
    project = tmp_path / "my_project"
    (project / "experiments").mkdir(parents=True)
    (project / "__pycache__").mkdir()
    for name in ["project.yaml", "functions.py", "pull.sql", "experiments/base.yaml", "__pycache__/functions.pyc"]:
        (project / name).write_text("x", encoding="utf-8")
    directory = tmp_path / "job"
    directory.mkdir()

    submit.job_directory(project, directory)

    files = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())
    assert files == [
        "job_entry.py",
        "project/experiments/base.yaml",
        "project/functions.py",
        "project/project.yaml",
        "project/pull.sql",
    ]
    assert (directory / "job_entry.py").read_bytes() == (REPO_DIR / "scripts" / "job_entry.py").read_bytes()
    assert (submit.ENTRYPOINT, job.PROJECT_DIR) == ("job_entry.py", "project")


def test_the_jobs_directory_holds_only_the_sql_python_and_yaml_files_in_their_folders_and_names_the_rest(
    tmp_path, capsys
):
    project = tmp_path / "my_project"
    (project / "experiments").mkdir(parents=True)
    (project / "data").mkdir()
    for name in [
        "project.yaml",
        "functions.py",
        "pull.sql",
        "experiments/base.yaml",
        "experiments/other.yml",
        "rows.csv",
        "explore.ipynb",
        "data/rows.parquet",
        "notes.txt",
    ]:
        (project / name).write_text("x", encoding="utf-8")
    directory = tmp_path / "job"
    directory.mkdir()

    submit.job_directory(project, directory)

    files = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())
    assert files == [
        "job_entry.py",
        "project/experiments/base.yaml",
        "project/experiments/other.yml",
        "project/functions.py",
        "project/project.yaml",
        "project/pull.sql",
    ]
    assert capsys.readouterr().out.splitlines() == [
        "Left out of the upload, as not a .sql, .py, .yaml or .yml file: data/rows.parquet",
        "Left out of the upload, as not a .sql, .py, .yaml or .yml file: explore.ipynb",
        "Left out of the upload, as not a .sql, .py, .yaml or .yml file: notes.txt",
        "Left out of the upload, as not a .sql, .py, .yaml or .yml file: rows.csv",
    ]


def test_a_project_folder_with_a_csv_and_a_notebook_is_submitted_without_them_and_the_output_names_both(
    monkeypatch, capsys, tmp_path
):
    project = tmp_path / "customer_churn"
    shutil.copytree(DEMO_PROJECT, project, ignore=shutil.ignore_patterns("__pycache__"))
    (project / "rows.csv").write_text("customer_id\n1\n", encoding="utf-8")
    (project / "explore.ipynb").write_text("{}", encoding="utf-8")
    uploaded = []

    def submit_job(session, directory, entrypoint, args, project, name):
        uploaded.extend(path.relative_to(directory).as_posix() for path in Path(directory).rglob("*") if path.is_file())
        return SimpleNamespace(id="JOB_1", wait=lambda: "DONE", get_logs=lambda: "")

    monkeypatch.setattr(submit.snowflake, "submit_job", submit_job)
    session = StandInSession(role="DS_ROLE", database="AT_DS_TOOLKIT", schema="PIPELINE")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))

    submit.main([str(project), "experiment", "experiments/base.yaml"])

    assert "project/pull.sql" in uploaded
    assert "project/experiments/base.yaml" in uploaded
    assert not [path for path in uploaded if path.endswith((".csv", ".ipynb"))]
    out = capsys.readouterr().out
    assert "Left out of the upload, as not a .sql, .py, .yaml or .yml file: rows.csv" in out
    assert "Left out of the upload, as not a .sql, .py, .yaml or .yml file: explore.ipynb" in out


# --- the session check, through the submit command and the job entry --------------


@pytest.fixture
def submitted(monkeypatch):
    """Replace the Snowflake module's submit_job with a stand-in, and return the arguments each job was submitted with.

    The stand-in job ends at once, with the status DONE and an empty log.
    """
    jobs = []

    def submit_job(session, directory, entrypoint, args, project, name):
        jobs.append(args)
        return SimpleNamespace(id="JOB_1", wait=lambda: "DONE", get_logs=lambda: "")

    monkeypatch.setattr(submit.snowflake, "submit_job", submit_job)
    return jobs


class Terminal(io.StringIO):
    """A stand-in for standard input when it is a terminal, holding what the user types."""

    def isatty(self) -> bool:
        return True


def test_the_submit_command_passes_the_role_it_found_to_the_job(monkeypatch, submitted, capsys):
    session = StandInSession(role="DS_ROLE", database="AT_DS_TOOLKIT", schema="PUBLIC")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    [args] = submitted
    assert args[:4] == ["pull", "pull.yaml", "--role", "DS_ROLE"]
    assert capsys.readouterr().out.splitlines()[:4] == [
        "Role: DS_ROLE",
        "Database: AT_DS_TOOLKIT",
        "Schema: PUBLIC",
        "Secondary roles: none",
    ]


def test_the_submit_command_submits_an_end_to_end_run_given_a_folder_of_experiments(monkeypatch, submitted, capsys):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "end_to_end", "pull.yaml", "features.yaml", "experiments"])

    [args] = submitted
    assert args[:4] == ["end_to_end", "pull.yaml", "features.yaml", "experiments"]
    out = capsys.readouterr().out
    # Every experiment of the demo folder reads the features stage's table, so it is named once.
    assert out.count("It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.\n") == 1


@pytest.mark.parametrize(
    ("found", "message"),
    [
        ({"database": "OTHER_DATABASE"}, r"^The connection's database is OTHER_DATABASE, not AT_DS_TOOLKIT, "),
        ({"keeps_secondary_roles": True}, r"^A secondary role is still active, ANALYST: "),
    ],
)
def test_the_submit_command_stops_before_anything_is_uploaded_when_the_session_is_not_the_expected_one(
    monkeypatch, submitted, found, message
):
    session = StandInSession(**({"database": "AT_DS_TOOLKIT"} | found))
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError, match=message):
        submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert submitted == []


@pytest.mark.parametrize(
    ("found", "message"),
    [
        ({"role": "OTHER_ROLE"}, "The job's role is OTHER_ROLE, not DS_ROLE, the role the submit command found."),
        ({"database": "OTHER_DATABASE"}, "The job's database is OTHER_DATABASE, not AT_DS_TOOLKIT, the project's."),
        ({"schema": "OTHER_SCHEMA"}, "The job's schema is OTHER_SCHEMA, not PIPELINE, the project's."),
        ({"keeps_secondary_roles": True}, "A secondary role is still active, ANALYST: "),
    ],
)
def test_the_job_entry_stops_before_reading_or_writing_when_its_session_is_not_the_expected_one(
    monkeypatch, tmp_path, found, message
):
    submit.job_directory(DEMO_PROJECT, tmp_path)
    job_in_directory = load_script(tmp_path / "job_entry.py")
    expected = {"role": "DS_ROLE", "database": "AT_DS_TOOLKIT", "schema": "PIPELINE"}
    session = StandInSession(**(expected | found))
    monkeypatch.setattr(job_in_directory.snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError) as refused:
        job_in_directory.main(["pull", "pull.yaml", "--role", "DS_ROLE"])

    assert str(refused.value).startswith(message)
    # Only the session check was sent: no SQL was run and no table was read or written.
    assert session.statements == ["USE SECONDARY ROLES NONE", job_in_directory.snowflake.SESSION_QUERY]
    assert session.tables == {}


# --- the grant check, through the submit command ------------------------------------------------


def grant(privilege: str, granted_on: str, name: str) -> dict:
    """One row of ``SHOW GRANTS TO ROLE``, as a dict, granted to the stand-in session's role."""
    return {
        "created_on": "2026-12-18 09:30:00.000 -0800",
        "privilege": privilege,
        "granted_on": granted_on,
        "name": name,
        "granted_to": "ROLE",
        "grantee_name": "AT_DS_TOOLKIT_ROLE",
        "grant_option": "false",
        "granted_by": "SECURITYADMIN",
    }


def demo_grants() -> list[dict]:
    """The grants the demo project needs, with the demo csv's table, which the role loaded, so owns."""
    schema_privileges = ["USAGE", "CREATE TABLE", "CREATE STAGE", "CREATE SERVICE", "CREATE EXPERIMENT", "CREATE MODEL"]
    return [
        grant("USAGE", "DATABASE", "AT_DS_TOOLKIT"),
        *[grant(privilege, "SCHEMA", "AT_DS_TOOLKIT.PIPELINE") for privilege in schema_privileges],
        grant("OWNERSHIP", "TABLE", "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW"),
        grant("USAGE", "WAREHOUSE", "AT_DS_TOOLKIT_WH"),
        grant("USAGE", "COMPUTE_POOL", "AT_DS_TOOLKIT_POOL"),
        grant("MONITOR", "COMPUTE_POOL", "AT_DS_TOOLKIT_POOL"),
    ]


def test_a_grant_beyond_the_list_stops_the_submit_command_with_each_line_before_the_upload(
    monkeypatch, submitted, capsys
):
    grants = demo_grants() + [grant("USAGE", "ROLE", "ANALYST"), grant("OWNERSHIP", "SCHEMA", "AT_DS_TOOLKIT.PIPELINE")]
    session = StandInSession(database="AT_DS_TOOLKIT", grants=grants)
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    with pytest.raises(ValueError) as stopped:
        submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert str(stopped.value) == (
        "The role AT_DS_TOOLKIT_ROLE holds 2 grants beyond the list: the job is not submitted.\n"
        "Beyond the list: USAGE on role ANALYST: a role granted to this one, and the role must be given no other "
        "role.\n"
        "Beyond the list: OWNERSHIP on schema AT_DS_TOOLKIT.PIPELINE: the role must own no schema and no database."
    )
    assert submitted == []
    # It stops before the approval prompt, so nothing is asked.
    assert "Type CUSTOMER_CHURN" not in capsys.readouterr().out


def test_a_missing_grant_is_printed_and_the_submit_command_still_submits_the_job(monkeypatch, submitted, capsys):
    grants = [row for row in demo_grants() if row["privilege"] != "CREATE MODEL"]
    session = StandInSession(database="AT_DS_TOOLKIT", grants=grants)
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert len(submitted) == 1
    lines = capsys.readouterr().out.splitlines()
    # The line follows the session check's own lines, before the approval prompt's.
    assert lines[4:6] == [
        "Missing grant: CREATE MODEL on schema AT_DS_TOOLKIT.PIPELINE.",
        "The job runs as the role AT_DS_TOOLKIT_ROLE.",
    ]


def test_the_grant_check_at_submit_sends_one_statement_the_show(monkeypatch, submitted):
    session = StandInSession(database="AT_DS_TOOLKIT", grants=demo_grants())
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    # The session check, then the session query that reads the role and the warehouse, then the grant check's one.
    assert session.statements[:5] == [
        "USE SECONDARY ROLES NONE",
        submit.snowflake.SESSION_QUERY,
        "use schema PIPELINE",
        submit.snowflake.SESSION_QUERY,
        'SHOW GRANTS TO ROLE "AT_DS_TOOLKIT_ROLE"',
    ]


# --- the approval prompt, through the submit command ------------------------------------------


def test_before_a_pull_the_submit_command_prints_what_it_will_do_and_submits_when_the_table_is_typed(
    monkeypatch, submitted, capsys
):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert len(submitted) == 1
    out = capsys.readouterr().out
    assert (
        "The job runs as the role AT_DS_TOOLKIT_ROLE.\n"
        "It runs with keep_rows: tables.\n"
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.\n"
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a new table.\n"
        "The tables that remain after the job: AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a transient table.\n"
        "Type CUSTOMER_CHURN to submit the job, or anything else to stop: "
    ) in out


# The table stamp the demo project's pull left on CUSTOMER_CHURN, as the table's comment holds it.
PULL_STAMP = (
    '{"project": "CUSTOMER_CHURN", "stage": "pull", "settings_file": "pull.yaml", "git_commit": null, '
    '"written": "2026-12-01T09:30:00+00:00"}'
)


def session_with_the_pulls_table(comment: str | None) -> StandInSession:
    """A stand-in session whose schema holds CUSTOMER_CHURN, the demo pull's table, of 4,985 rows, with ``comment``."""
    session = StandInSession(database="AT_DS_TOOLKIT")
    session.tables[("AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")] = pd.DataFrame({"customer_id": range(4985)})
    session.comments[("AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")] = comment
    return session


def test_the_prompt_says_a_table_that_exists_will_be_replaced_with_its_stamps_time_and_its_rows(
    monkeypatch, submitted, capsys, tmp_path
):
    project = tmp_path / "customer_churn"
    shutil.copytree(DEMO_PROJECT, project)
    pull = (project / "pull.yaml").read_text(encoding="utf-8")
    (project / "pull.yaml").write_text(pull.replace("overwrite: false", "overwrite: true"), encoding="utf-8")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session_with_the_pulls_table(PULL_STAMP)))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main([str(project), "pull", "pull.yaml"])

    assert len(submitted) == 1
    assert (
        "It replaces AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a table that exists: "
        "written 2026-12-01T09:30:00+00:00, 4,985 rows.\n"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("comment", "reason"),
    [
        (
            PULL_STAMP,
            "The table CUSTOMER_CHURN already exists: give the table a new name, or set overwrite: true to replace it.",
        ),
        (
            PULL_STAMP.replace('"pull.yaml"', '"pull_2027.yaml"'),
            (
                "The table CUSTOMER_CHURN was written by the pull settings file pull_2027.yaml of the project "
                "CUSTOMER_CHURN: only the settings file its table stamp names may replace it, so give the table a new name."
            ),
        ),
        (
            None,
            (
                "The table CUSTOMER_CHURN has no table stamp, so the pipeline did not write it, and it is never replaced: "
                "give the table a new name."
            ),
        ),
    ],
)
def test_a_table_the_job_may_not_write_stops_the_submit_command_with_the_reason_before_it_prompts(
    monkeypatch, submitted, capsys, comment, reason
):
    # The demo pull says overwrite: false.
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session_with_the_pulls_table(comment)))
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    with pytest.raises(ValueError) as refused:
        submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert str(refused.value) == reason
    assert submitted == []
    out = capsys.readouterr().out
    assert "It replaces" not in out
    assert "Type " not in out


@pytest.mark.parametrize("typed", ["customer_churn", "CUSTOMER_CHURN ", "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN", ""])
def test_any_other_answer_stops_the_submit_command_before_the_upload(monkeypatch, submitted, typed):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr("sys.stdin", Terminal(typed + "\n"))

    with pytest.raises(ValueError, match=r"^The answer was .*, not CUSTOMER_CHURN: the job is not submitted\.$"):
        submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert submitted == []


def test_with_no_terminal_on_standard_input_a_job_that_needs_the_typed_name_is_refused(monkeypatch, submitted):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    # A pipe, not a terminal, holding the right name: it is never read.
    monkeypatch.setattr("sys.stdin", io.StringIO("CUSTOMER_CHURN\n"))

    with pytest.raises(ValueError, match=r"^The job waits for CUSTOMER_CHURN to be typed, and standard input"):
        submit.main(["projects/customer_churn", "pull", "pull.yaml"])

    assert submitted == []


def test_the_register_stage_is_submitted_when_the_models_name_is_typed(monkeypatch, submitted, capsys):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr(submit.snowflake, "ExperimentTracking", StandInTracking)
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "register", "register.yaml"])

    assert len(submitted) == 1
    assert "It registers the model CUSTOMER_CHURN, version V1, from the run TUNED_20261216_185125." in (
        capsys.readouterr().out
    )


def test_the_register_prompt_names_the_run_and_no_table_and_reads_no_run_before_the_job(monkeypatch, submitted, capsys):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    # The register stage reads no table, so the submit command has no run's settings to read for its lines.
    monkeypatch.setattr(submit.snowflake, "ExperimentTracking", None)
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main(["projects/customer_churn", "register", "register.yaml"])

    assert len(submitted) == 1
    assert (
        "It reads the run TUNED_20261216_185125 of the Snowflake experiment CUSTOMER_CHURN, and no table.\n"
    ) in capsys.readouterr().out


@pytest.mark.parametrize("settings", ["experiments/base.yaml", "experiments"])
def test_an_experiment_prints_the_same_lines_and_asks_nothing(monkeypatch, submitted, capsys, settings):
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    # Standard input is pytest's, not a terminal: a job that asked would be refused.

    submit.main(["projects/customer_churn", "experiment", settings])

    assert len(submitted) == 1
    out = capsys.readouterr().out
    assert (
        "The job runs as the role AT_DS_TOOLKIT_ROLE.\n"
        "It runs with keep_rows: tables.\n"
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.\n"
        "It writes no table.\n"
    ) in out
    assert "Type " not in out


# --- keep_rows: temporary_tables and none, through the submit command ----------------------


def project_with_temporary_tables(tmp_path: Path, keep_rows: str = "temporary_tables") -> Path:
    """A copy of the demo project in tmp_path whose project.yaml says keep_rows: temporary_tables, or ``keep_rows``."""
    project = tmp_path / "customer_churn"
    shutil.copytree(DEMO_PROJECT, project)
    text = (project / "project.yaml").read_text(encoding="utf-8")
    (project / "project.yaml").write_text(
        text.replace("keep_rows: tables", f"keep_rows: {keep_rows}"), encoding="utf-8"
    )
    return project


@pytest.mark.parametrize("keep_rows", ["temporary_tables", "none"])
@pytest.mark.parametrize(
    ("stage", "settings"),
    [("pull", "pull.yaml"), ("features", "features.yaml"), ("experiment", "experiments/base.yaml"),
     ("experiment", "experiments")],
)  # fmt: skip
def test_under_keep_rows_temporary_tables_or_none_a_stage_alone_is_refused_before_the_submit_command_connects(
    monkeypatch, submitted, tmp_path, stage, settings, keep_rows
):
    project = project_with_temporary_tables(tmp_path, keep_rows)
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError) as refused:
        submit.main([str(project), stage, settings])

    assert str(refused.value) == (
        f"Under keep_rows: {keep_rows} no table outlives the job, so the {stage} stage cannot run alone: "
        "submit an end-to-end run."
    )
    assert session.statements == []
    assert submitted == []


def test_under_keep_rows_none_an_end_to_end_run_says_it_writes_no_table_and_none_remains_and_asks_nothing(
    monkeypatch, submitted, capsys, tmp_path
):
    project = project_with_temporary_tables(tmp_path, "none")
    # A kept table of the pull's name stops nothing: under none no table is written.
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session_with_the_pulls_table(PULL_STAMP)))
    # Standard input is pytest's, not a terminal: a job that asked would be refused.

    submit.main([str(project), "end_to_end", "pull.yaml", "features.yaml", "experiments"])

    assert len(submitted) == 1
    out = capsys.readouterr().out
    assert (
        "The job runs as the role AT_DS_TOOLKIT_ROLE.\n"
        "It runs with keep_rows: none.\n"
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.\n"
        "It writes no table.\n"
        "No table remains after the job: under keep_rows: none the rows pass from stage to stage in the job's memory.\n"
    ) in out
    assert "Type " not in out


def test_under_keep_rows_temporary_tables_an_end_to_end_run_says_no_table_remains_and_asks_nothing(
    monkeypatch, submitted, capsys, tmp_path
):
    project = project_with_temporary_tables(tmp_path)
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    # Standard input is pytest's, not a terminal: a job that asked would be refused.

    submit.main([str(project), "end_to_end", "pull.yaml", "features.yaml", "experiments/base.yaml"])

    assert len(submitted) == 1
    out = capsys.readouterr().out
    assert (
        "The job runs as the role AT_DS_TOOLKIT_ROLE.\n"
        "It runs with keep_rows: temporary_tables.\n"
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.\n"
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN.\n"
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.\n"
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a temporary table.\n"
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, a temporary table.\n"
        "No table remains after the job: Snowflake removes its temporary tables when the job's session ends.\n"
    ) in out
    assert "Type " not in out


def test_under_keep_rows_temporary_tables_a_name_a_kept_table_has_stops_the_submit_command_before_it_prompts(
    monkeypatch, submitted, tmp_path
):
    project = project_with_temporary_tables(tmp_path)
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session_with_the_pulls_table(PULL_STAMP)))

    with pytest.raises(ValueError, match=r"^The table CUSTOMER_CHURN already exists, and under keep_rows: temporary"):
        submit.main([str(project), "end_to_end", "pull.yaml", "features.yaml", "experiments/base.yaml"])

    assert submitted == []


def test_under_keep_rows_temporary_tables_the_register_stage_is_allowed_and_asks_for_the_models_name(
    monkeypatch, submitted, capsys, tmp_path
):
    project = project_with_temporary_tables(tmp_path)
    session = StandInSession(database="AT_DS_TOOLKIT")
    monkeypatch.setattr(submit.snowflake, "Session", stand_in_session_class(session))
    monkeypatch.setattr(submit.snowflake, "ExperimentTracking", StandInTracking)
    monkeypatch.setattr("sys.stdin", Terminal("CUSTOMER_CHURN\n"))

    submit.main([str(project), "register", "register.yaml"])

    assert len(submitted) == 1
    out = capsys.readouterr().out
    assert "It runs with keep_rows: temporary_tables.\n" in out
    assert "Type CUSTOMER_CHURN to submit the job" in out


def test_the_submit_command_has_no_option_but_the_connection_and_skip_finished(capsys):
    with pytest.raises(SystemExit):
        submit.parse_arguments(["--help"])

    assert set(re.findall(r"--[a-z][a-z-]*", capsys.readouterr().out)) == {"--help", "--connection", "--skip-finished"}
