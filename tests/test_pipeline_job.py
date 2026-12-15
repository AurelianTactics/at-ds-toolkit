"""The job entry, scripts/job_entry.py, and the submit command, scripts/submit_job.py, of the training pipeline.

CI has no Snowflake connection (ADR 0005), so these tests run what needs
none: the arguments of each script, the job's directory the submit command
builds, the git commit it reads, and the job entry's experiment with the
Snowflake module's reading and logging replaced by stand-ins that hand over
a table and keep what would be logged. Each script is loaded from its file,
as the job and the owner run it.
"""

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

from at_ds_toolkit.pipeline import random_search

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT, EXPERIMENT_YAML

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"


def load_script(path):
    """The module of a script, loaded from its file."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


job = load_script(REPO_DIR / "scripts" / "job_entry.py")
submit = load_script(REPO_DIR / "scripts" / "submit_job.py")

# The project settings the job entry is handed: only the Snowflake experiment is read by the experiment.
PROJECT = {"snowflake_experiment": "CHURN"}


# --- the job entry's arguments ------------------------------------------------


def test_job_entry_takes_a_stage_a_settings_path_and_the_git_commit():
    arguments = job.parse_arguments(["experiment", "experiments/base.yaml", "--git-commit", "abc123"])

    assert (arguments.stage, arguments.settings, arguments.git_commit) == (
        "experiment",
        "experiments/base.yaml",
        "abc123",
    )


def test_job_entry_runs_with_no_git_commit_when_none_is_passed():
    assert job.parse_arguments(["experiment", "experiments/base.yaml"]).git_commit is None


def test_job_entry_refuses_a_stage_it_does_not_run(capsys):
    with pytest.raises(SystemExit):
        job.parse_arguments(["register", "register.yaml"])
    assert "invalid choice: 'register'" in capsys.readouterr().err


# --- the job entry's experiment, with stand-ins for the Snowflake module ---


@pytest.fixture
def snowflake_calls(monkeypatch):
    """Replace the Snowflake module's read_table and log_record in the job entry, and return what each was called with.

    read_table hands back the shared experiment rows. log_record keeps its
    arguments, with the names of the record folder's files as they were
    when it was called.
    """
    calls = {"read_table": [], "log_record": []}

    def read_table(session, name):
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

    name = job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", "abc123", tmp_path / "record")

    assert snowflake_calls["read_table"] == ["CHURN_FEATURES_V1"]
    [logged] = snowflake_calls["log_record"]
    assert logged["snowflake_experiment"] == "CHURN"
    assert logged["run_name"] == name
    assert re.fullmatch(r"BASE_\d{8}_\d{6}", name)
    assert logged["settings"] == EXPERIMENT
    assert isinstance(logged["metrics"], pd.DataFrame)
    assert logged["failed"] is False
    assert {"settings.yaml", "metrics.csv", "model.pkl", "log.txt", "run_facts.yaml"} <= set(logged["files"])
    assert "git_commit: abc123" in (logged["record_folder"] / "run_facts.yaml").read_text(encoding="utf-8")


def test_a_failed_experiment_logs_its_record_with_its_traceback_to_a_run_marked_failed_and_fails_the_job(
    tmp_path, snowflake_calls
):
    folder = project_folder(tmp_path, EXPERIMENT_YAML + "sed: 8\n")

    with pytest.raises(ValueError, match="Unknown experiment setting 'sed'"):
        job.run_experiment_job(None, PROJECT, folder, "experiments/base.yaml", None, tmp_path / "record")

    assert snowflake_calls["read_table"] == []
    [logged] = snowflake_calls["log_record"]
    assert logged["failed"] is True
    assert logged["metrics"] is None
    assert logged["settings"] == EXPERIMENT | {"sed": 8}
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
        submit.parse_arguments(["projects/customer_churn", "register", "register.yaml"])
    assert "invalid choice: 'register'" in capsys.readouterr().err


def test_the_job_entry_reads_back_the_arguments_the_submit_command_passes():
    passed = submit.job_arguments("experiment", "experiments/base.yaml", "abc123")
    arguments = job.parse_arguments(passed)

    assert passed == ["experiment", "experiments/base.yaml", "--git-commit", "abc123"]
    assert (arguments.stage, arguments.settings, arguments.git_commit) == (
        "experiment",
        "experiments/base.yaml",
        "abc123",
    )


def test_with_no_git_commit_the_submit_command_passes_none():
    assert submit.job_arguments("experiment", "experiments/base.yaml", None) == ["experiment", "experiments/base.yaml"]


def test_the_settings_path_is_passed_with_forward_slashes_whatever_the_owners_machine():
    assert submit.job_arguments("experiment", Path("experiments") / "base.yaml", None)[1] == "experiments/base.yaml"


# --- what the submit command checks and reads on the owner's machine ---------


def test_submit_stops_before_connecting_when_the_settings_file_is_not_in_the_project_folder():
    with pytest.raises(ValueError, match=r"^No settings file experiments/nothing\.yaml in the project folder "):
        submit.check_settings_path(DEMO_PROJECT, "experiments/nothing.yaml")

    submit.check_settings_path(DEMO_PROJECT, "experiments/base.yaml")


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
