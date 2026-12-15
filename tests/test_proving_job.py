"""The proving job, scripts/proving_job/, and its submit command, scripts/submit_proving_job.py.

The job settles five facts about Snowflake ML Jobs in the owner's account
(docs/pipeline/proving-job.md). CI has no Snowflake connection, so these
tests run only what needs none: printing one line per fact, the stub
project, the record folder that is logged and read back, the function a
trial of the tuner scores, the names the job gives what it creates, and the
arguments of the submit command. Each script is loaded from its file, as
the job and the owner run it.
"""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).parent.parent
JOB_DIR = REPO_DIR / "scripts" / "proving_job"


def load_script(path):
    """The module of a script, loaded from its file."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


job = load_script(JOB_DIR / "proving_job.py")
submit = load_script(REPO_DIR / "scripts" / "submit_proving_job.py")


def passing_check():
    """A check that passes, with a detail."""
    return "all good"


def failing_check():
    """A check that fails with an error over two lines."""
    raise ValueError("first line\nsecond line")


# --- run_facts --------------------------------------------------------------


def test_run_facts_prints_one_line_per_fact_and_carries_on_after_a_failure(capsys):
    passed = job.run_facts([("Fact A", failing_check), ("Fact B", passing_check)])

    fact_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Fact ")]
    assert fact_lines == [
        "Fact A failed: ValueError: first line second line",
        "Fact B passed: all good",
    ]
    assert passed == [False, True]


def test_run_facts_prints_the_traceback_of_a_failed_fact_after_its_line(capsys):
    job.run_facts([("Fact A", failing_check), ("Fact B", passing_check)])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Fact A failed: ValueError: first line second line"
    assert lines[1] == "Traceback (most recent call last):"
    assert "in failing_check" in "\n".join(lines)
    assert lines[-1] == "Fact B passed: all good"


# --- fact 1: the toolkit and the project folder ---------------------------


def test_fact_1_imports_the_toolkit_and_the_stub_project_when_the_job_folder_is_on_the_path(monkeypatch):
    # In a job the submitted folder is on the import path; here it is put there by hand.
    monkeypatch.syspath_prepend(str(JOB_DIR))
    monkeypatch.delitem(sys.modules, "stub_project", raising=False)
    monkeypatch.delitem(sys.modules, "stub_project.functions", raising=False)

    detail = job.fact_1_imports()

    assert "at_ds_toolkit" in detail
    assert "stub_project" in detail
    assert "pull.sql" in detail


# --- facts 3 and 4: the record folder logged and read back ----------------


def test_the_record_folder_holds_a_file_in_a_subfolder_and_its_settings_read_back(tmp_path):
    job.write_record(tmp_path)

    files = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())
    assert files == ["metrics.csv", "plots/note.txt", "settings.json"]
    assert job.read_logged_settings(tmp_path) == job.LOGGED_SETTINGS


def test_reading_the_logged_settings_says_when_they_differ(tmp_path):
    job.write_record(tmp_path)
    (tmp_path / "settings.json").write_text('{"seed": 8}')

    with pytest.raises(ValueError, match="The settings read back are not the settings logged"):
        job.read_logged_settings(tmp_path)


def test_the_files_expected_in_the_run_are_the_record_folder_under_record():
    assert job.EXPECTED_ARTIFACTS == ["record/metrics.csv", "record/plots/note.txt", "record/settings.json"]


# --- fact 5: the function a trial scores ------------------------------------


def test_a_trial_fits_a_model_that_rounds_an_integer_hyperparameter_given_as_a_float():
    model = job.fit_trial_model({"num_leaves": 7.6, "learning_rate": 0.1})

    assert model.get_params()["num_leaves"] == 8
    assert model.get_params()["learning_rate"] == 0.1


def test_a_trial_model_scores_an_auc_on_the_validation_rows_and_the_same_hyperparameters_give_the_same_auc():
    auc = job.validation_auc(job.fit_trial_model({"num_leaves": 7.6, "learning_rate": 0.1}))

    assert 0.5 < auc <= 1.0
    assert auc == job.validation_auc(job.fit_trial_model({"num_leaves": 8, "learning_rate": 0.1}))


# --- names ------------------------------------------------------------------


def test_every_table_run_experiment_and_stage_carries_the_prefix():
    run_name = submit.run_name_now()
    names = [job.TABLE, job.EXPERIMENT, submit.STAGE, run_name]

    assert job.PREFIX == submit.PREFIX == "PROVING_JOB"
    assert all(name.startswith("PROVING_JOB_") for name in names)
    assert re.fullmatch(r"PROVING_JOB_RUN_\d{8}_\d{6}", run_name)


# --- the arguments ----------------------------------------------------------


def test_submit_names_runtime_3_1_unless_the_owner_gives_another():
    given = ["--database", "DB", "--schema", "SCHEMA", "--compute-pool", "POOL"]

    assert submit.parse_arguments(given).runtime == "3.1"
    assert submit.parse_arguments([*given, "--runtime", "3.1.0"]).runtime == "3.1.0"
    assert submit.parse_arguments(given).connection is None


@pytest.mark.parametrize("left_out", ["--database", "--schema", "--compute-pool"])
def test_submit_needs_the_database_schema_and_compute_pool(left_out, capsys):
    given = {"--database": "DB", "--schema": "SCHEMA", "--compute-pool": "POOL"}
    argv = [part for name, value in given.items() if name != left_out for part in (name, value)]

    with pytest.raises(SystemExit):
        submit.parse_arguments(argv)
    assert left_out in capsys.readouterr().err


def test_job_arguments_give_the_part_database_schema_and_run_name():
    arguments = job.parse_arguments(["second", "--database", "DB", "--schema", "S", "--run-name", "PROVING_JOB_RUN_1"])

    assert (arguments.part, arguments.database, arguments.schema, arguments.run_name) == (
        "second",
        "DB",
        "S",
        "PROVING_JOB_RUN_1",
    )


def test_job_arguments_name_each_part_the_submit_command_sends():
    given = ["--database", "DB", "--schema", "S", "--run-name", "R"]

    assert [job.parse_arguments([part, *given]).part for part in submit.PARTS] == ["first", "second"]


# --- the summary of a job's log ---------------------------------------------


def test_fact_lines_keeps_only_the_lines_of_the_facts():
    log = "ML job started\nFact 1 passed: fine\nsome other output\nFact 4 failed: KeyError: 'x'\n"

    assert submit.fact_lines(log) == ["Fact 1 passed: fine", "Fact 4 failed: KeyError: 'x'"]


# --- the steps --------------------------------------------------------------


def test_the_documentation_index_links_the_steps_of_the_proving_job():
    index = (REPO_DIR / "docs" / "index.md").read_text(encoding="utf-8")

    assert "](pipeline/proving-job.md)" in index


def test_the_steps_name_how_to_remove_everything_the_job_creates():
    steps = (REPO_DIR / "docs" / "pipeline" / "proving-job.md").read_text(encoding="utf-8")

    assert f"DROP TABLE {job.TABLE};" in steps
    assert f"DROP EXPERIMENT {job.EXPERIMENT};" in steps
    assert f"DROP STAGE {submit.STAGE};" in steps
    assert f"DROP SERVICE {submit.PREFIX}_FIRST_" in steps


# --- the toolkit never imports the proving job -----------------------------


def test_no_module_of_the_toolkit_names_the_proving_job():
    naming = [
        path.relative_to(REPO_DIR).as_posix()
        for path in sorted((REPO_DIR / "src").rglob("*.py"))
        if "proving_job" in path.read_text(encoding="utf-8")
    ]

    assert naming == []
