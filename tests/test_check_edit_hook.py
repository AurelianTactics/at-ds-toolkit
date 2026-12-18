"""The agent's rule-file hook, .claude/hooks/check_edit.py, run as Claude Code runs it.

Each test sends the hook one Edit, Write, MultiEdit or NotebookEdit tool call
as JSON on stdin and reads the decision it prints: a question for the user,
with the reason the agent is shown, or nothing when the edit may go ahead.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / ".claude" / "hooks" / "check_edit.py"

# A file of each kind of rule file: the Snowflake module, the job rules module or a file of a job rules folder, the
# settings checks, the job entry, the submit command, the check_project command, a hook of Claude Code, the settings
# that register those hooks and the local ones beside them, and the pre-commit hook.
RULE_FILES = [
    "src/at_ds_toolkit/pipeline/snowflake.py",
    "src/at_ds_toolkit/pipeline/job_rules.py",
    "src/at_ds_toolkit/pipeline/job_rules/sql_rule.py",
    "src/at_ds_toolkit/pipeline/settings.py",
    "scripts/job_entry.py",
    "scripts/submit_job.py",
    "scripts/check_project.py",
    ".claude/hooks/check_command.py",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".githooks/pre-commit",
]


def hook_decision(tool, tool_input, cwd):
    """The hook's decision on the tool call, and its reason: ("allow", "") when it prints nothing."""
    tool_call = {
        "hook_event_name": "PreToolUse",
        "tool_name": tool,
        "tool_input": tool_input,
        "cwd": str(cwd),
    }
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], input=json.dumps(tool_call), capture_output=True, text=True, check=True
    )
    if not result.stdout.strip():
        return "allow", ""
    output = json.loads(result.stdout)["hookSpecificOutput"]
    return output["permissionDecision"], output["permissionDecisionReason"]


def edit_of(tool, file_path):
    """The tool input Claude Code sends for an edit of the file by the tool."""
    if tool == "Edit":
        return {"file_path": str(file_path), "old_string": "a = 1", "new_string": "a = 2"}
    if tool == "MultiEdit":
        return {"file_path": str(file_path), "edits": [{"old_string": "a = 1", "new_string": "a = 2"}]}
    return {"file_path": str(file_path), "content": "a = 2\n"}


@pytest.mark.parametrize("rule_file", RULE_FILES)
def test_an_edit_to_a_rule_file_asks_the_user_from_each_editing_tool(tmp_path, rule_file):
    decisions = [
        hook_decision(tool, edit_of(tool, tmp_path / rule_file), tmp_path) for tool in ["Edit", "Write", "MultiEdit"]
    ]

    assert [verdict for verdict, _ in decisions] == ["ask"] * 3
    assert all("rule file" in reason for _, reason in decisions)


def test_an_edit_to_a_rule_file_asks_however_its_path_is_written(tmp_path):
    windows_path = str(tmp_path / "src" / "at_ds_toolkit" / "pipeline" / "job_rules.py").replace("/", "\\")
    relative_path = "scripts/submit_job.py"
    other_case = str(tmp_path / ".claude" / "Hooks" / "new_hook.py")

    verdicts = [
        hook_decision("Edit", edit_of("Edit", path), tmp_path)[0] for path in [windows_path, relative_path, other_case]
    ]

    assert verdicts == ["ask"] * 3


def test_an_edit_to_any_other_file_goes_ahead(tmp_path):
    files = [
        "src/at_ds_toolkit/pipeline/pull.py",
        "src/at_ds_toolkit/snowflake_notes.py",
        "src/at_ds_toolkit/pipeline/settings_notes.py",
        "scripts/nb.py",
        "projects/customer_churn/pull.sql",
        "tests/test_check_command_hook.py",
        "docs/guardrails.md",
    ]

    verdicts = [hook_decision("Edit", edit_of("Edit", tmp_path / path), tmp_path)[0] for path in files]
    notebook = hook_decision(
        "NotebookEdit", {"notebook_path": str(tmp_path / "notebooks" / "eda" / "a.ipynb")}, tmp_path
    )

    assert verdicts == ["allow"] * len(files)
    assert notebook[0] == "allow"


def hook_answer_to(stdin: str):
    """The hook's decision and its reason when Claude Code sends it ``stdin``, as text: ("allow", "") when it prints
    nothing."""
    result = subprocess.run([sys.executable, str(SCRIPT)], input=stdin, capture_output=True, text=True, check=True)
    if not result.stdout.strip():
        return "allow", ""
    output = json.loads(result.stdout)["hookSpecificOutput"]
    return output["permissionDecision"], output["permissionDecisionReason"]


@pytest.mark.parametrize(
    "stdin",
    [
        "not json",
        "[]",
        json.dumps({"tool_name": "Edit", "tool_input": "src/at_ds_toolkit/pipeline/job_rules.py", "cwd": "."}),
        json.dumps({"tool_name": "Edit", "tool_input": {"file_path": ["job_rules.py"]}, "cwd": "."}),
    ],
)
def test_a_tool_call_the_hook_cannot_read_asks_the_user_and_does_not_crash(stdin):
    verdict, reason = hook_answer_to(stdin)

    assert verdict == "ask"
    assert "could not read" in reason
