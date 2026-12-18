"""The agent's project hook, .claude/hooks/check_project_after_edit.py, run as Claude Code runs it.

Each test edits a file of a project folder, sends the hook the Edit or Write
tool call as JSON on stdin, as Claude Code does once the edit is made, and
reads what it prints: the faults check_project found, shown to the agent, or
nothing when there is none or the file is not one the hook checks.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).parent.parent
SCRIPT = REPO_DIR / ".claude" / "hooks" / "check_project_after_edit.py"
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"


def hook_output(tool, file_path, cwd):
    """What the hook prints after the tool edited the file: the decision as a dict, or None when it prints nothing."""
    tool_input = {"file_path": str(file_path), "content": "edited\n"}
    if tool == "Edit":
        tool_input = {"file_path": str(file_path), "old_string": "a", "new_string": "b"}
    tool_call = {
        "hook_event_name": "PostToolUse",
        "tool_name": tool,
        "tool_input": tool_input,
        "tool_response": {"filePath": str(file_path), "success": True},
        "cwd": str(cwd),
    }
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], input=json.dumps(tool_call), capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def demo_copy(folder: Path) -> Path:
    """A copy of the demo project, which has no fault, in the folder."""
    shutil.copytree(DEMO_PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__"))
    return folder


def without_schema(project: Path) -> Path:
    """The project with its project settings' schema taken out, a fault."""
    settings = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    del settings["schema"]
    (project / "project.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    return project


def test_an_edit_to_a_project_file_with_no_fault_shows_nothing(tmp_path):
    project = demo_copy(tmp_path / "customer_churn")

    assert hook_output("Edit", project / "pull.sql", tmp_path) is None


def test_an_edit_to_a_sql_file_a_settings_file_or_functions_py_of_a_faulty_project_shows_the_fault(tmp_path):
    project = without_schema(demo_copy(tmp_path / "customer_churn"))

    (project / "other_pull.yml").write_text("a: 1\n", encoding="utf-8")

    outputs = [
        hook_output("Write", project / "pull.sql", tmp_path),
        hook_output("Edit", project / "experiments" / "base.yaml", tmp_path),
        hook_output("Edit", project / "functions.py", tmp_path),
        hook_output("Edit", project / "other_pull.yml", tmp_path),
    ]

    assert [output["decision"] for output in outputs] == ["block"] * 4
    assert all("project.yaml: Missing project setting 'schema'." in output["reason"] for output in outputs)


def test_an_edit_to_another_file_of_a_faulty_project_or_to_a_file_outside_a_project_shows_nothing(tmp_path):
    project = without_schema(demo_copy(tmp_path / "customer_churn"))
    (project / "notes.md").write_text("notes\n", encoding="utf-8")
    (project / "helpers.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "loose.yaml").write_text("a: 1\n", encoding="utf-8")

    outputs = [
        hook_output("Edit", project / "notes.md", tmp_path),
        hook_output("Edit", project / "helpers.py", tmp_path),
        hook_output("Write", tmp_path / "loose.yaml", tmp_path),
    ]

    assert outputs == [None, None, None]


def test_when_uv_cannot_be_run_the_hook_tells_the_agent_that_check_project_did_not_run(tmp_path):
    project = demo_copy(tmp_path / "customer_churn")
    tool_call = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {"file_path": str(project / "pull.sql"), "old_string": "a", "new_string": "b"},
        "cwd": str(tmp_path),
    }
    # A PATH with no uv on it: the hook itself runs with this test's own Python, named in full.
    env = dict(os.environ, PATH=str(tmp_path))

    result = subprocess.run(
        [sys.executable, str(SCRIPT)], input=json.dumps(tool_call), capture_output=True, text=True, check=True, env=env
    )

    output = json.loads(result.stdout)
    assert output["decision"] == "block"
    assert "check_project did not run" in output["reason"]
    assert "uv" in output["reason"]
