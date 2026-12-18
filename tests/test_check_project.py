"""The check_project command, scripts/check_project.py: every job rule on a project folder, with no connection.

The rules themselves are tested through the function the command calls
(tests/pipeline/test_job_rules.py); these check what the command prints and
how it ends. The script is loaded from its file, as the user runs it.
"""

from pathlib import Path

import pytest

from data.pipeline_runs import load_script

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

check = load_script(REPO_DIR / "scripts" / "check_project.py")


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
