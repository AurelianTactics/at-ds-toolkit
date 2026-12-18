"""Every job rule on a project folder, run by the check_project command, the submit command and the job entry.

The rules themselves are tested through the function all three call,
``project_faults`` (tests/pipeline/test_job_rules.py). These check what
check_project prints and how it ends, and that the submit command and the
job entry stop at a fault before the Snowflake module's stand-ins are
called. Each script is loaded from its file, as the user and the job run it.
"""

import shutil
from pathlib import Path

import pytest
import yaml

from data.pipeline_runs import load_script

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

check = load_script(REPO_DIR / "scripts" / "check_project.py")
submit = load_script(REPO_DIR / "scripts" / "submit_job.py")


def test_on_the_demo_project_the_command_prints_that_nothing_was_found(capsys):
    check.main([str(DEMO_PROJECT)])

    assert capsys.readouterr().out == f"No fault found in the project folder {DEMO_PROJECT}.\n"


def test_the_command_prints_each_fault_and_fails(tmp_path, capsys):
    (tmp_path / "project.yaml").write_text("database: DB\n", encoding="utf-8")
    (tmp_path / "pull.yaml").write_text("sql: ../pull.sql\n", encoding="utf-8")

    with pytest.raises(SystemExit) as stopped:
        check.main([str(tmp_path)])

    assert stopped.value.code == 1
    assert capsys.readouterr().out == (
        "project.yaml: Missing project setting 'schema'.\n"
        "pull.yaml: Missing pull setting 'treatment_functions'.\n"
        f"Faults found in the project folder {tmp_path}: 2.\n"
    )


# --- the submit command and the job entry ---------------------------------------


def faulty_project(folder: Path) -> Path:
    """A copy of the demo project in folder whose pull names an SQL file outside the project folder, a fault."""
    shutil.copytree(DEMO_PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__"))
    (folder.parent / "outside.sql").write_text("select 1", encoding="utf-8")
    pull = yaml.safe_load((folder / "pull.yaml").read_text(encoding="utf-8"))
    (folder / "pull.yaml").write_text(yaml.safe_dump(pull | {"sql": "../outside.sql"}), encoding="utf-8")
    return folder


class Connected(Exception):
    """Raised by a stand-in for the Snowflake module, so a test sees that a script got as far as Snowflake."""


def connected(*args, **kwargs):
    """A stand-in for a call to Snowflake: raise Connected."""
    raise Connected


def test_the_submit_command_stops_at_a_fault_before_it_connects(tmp_path, monkeypatch):
    folder = faulty_project(tmp_path / "customer_churn")
    monkeypatch.setattr(submit.snowflake, "connect", connected)

    with pytest.raises(ValueError, match=r"pull.yaml: Setting 'sql' must name a file in the project folder"):
        submit.main([str(folder), "pull", "pull.yaml"])


def test_the_submit_command_connects_for_a_project_with_no_fault(monkeypatch):
    monkeypatch.setattr(submit.snowflake, "connect", connected)

    with pytest.raises(Connected):
        submit.main([str(DEMO_PROJECT), "pull", "pull.yaml"])


def job_entry_beside(project: Path):
    """The job entry, copied beside the project folder as the job's directory holds it, loaded from the copy."""
    shutil.copyfile(REPO_DIR / "scripts" / "job_entry.py", project.parent / "job_entry.py")
    return load_script(project.parent / "job_entry.py")


def test_the_job_entry_stops_at_a_fault_before_it_reads_or_writes(tmp_path, monkeypatch):
    job = job_entry_beside(faulty_project(tmp_path / "project"))
    for call in ["job_session", "run_sql", "table_exists", "read_table", "write_table"]:
        monkeypatch.setattr(job.snowflake, call, connected)

    with pytest.raises(ValueError, match=r"pull.yaml: Setting 'sql' must name a file in the project folder"):
        job.main(["pull", "pull.yaml", "--role", "DS_ROLE"])


def test_the_job_entry_starts_its_session_for_a_project_with_no_fault(tmp_path, monkeypatch):
    project = tmp_path / "project"
    shutil.copytree(DEMO_PROJECT, project, ignore=shutil.ignore_patterns("__pycache__"))
    job = job_entry_beside(project)
    monkeypatch.setattr(job.snowflake, "job_session", connected)

    with pytest.raises(Connected):
        job.main(["pull", "pull.yaml", "--role", "DS_ROLE"])


def test_the_pre_commit_hook_runs_the_command_on_the_demo_project():
    hook = (REPO_DIR / ".githooks" / "pre-commit").read_text(encoding="utf-8")

    commands = [line.split("||")[0].strip() for line in hook.splitlines() if line.startswith("uv run ")]

    assert "uv run python scripts/check_project.py projects/customer_churn" in commands
