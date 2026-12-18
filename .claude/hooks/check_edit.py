"""Ask the user before an agent edits a rule file.

Claude Code runs this as a PreToolUse hook on Edit, Write, MultiEdit and
NotebookEdit (.claude/settings.json) and sends the tool call as JSON on
stdin. The hook prints nothing when the edit may go ahead, or, when the file
is a rule file, a question for the user with the reason the agent is shown.

The rule files are those that hold or run the job rules, or check what an
agent does: the Snowflake module, the job rules module, the job entry, the
submit command, Claude Code's hooks and the settings that register them, and
the pre-commit hook. An edit to one could weaken a rule unseen.

The rule is described in docs/guardrails.md.
"""

import json
import sys
from pathlib import PureWindowsPath

# The rule files, by their path in the repo.
RULE_FILES = [
    "src/at_ds_toolkit/pipeline/snowflake.py",
    "src/at_ds_toolkit/pipeline/job_rules.py",
    "scripts/job_entry.py",
    "scripts/submit_job.py",
    ".claude/settings.json",
]
# The folders whose every file is a rule file: Claude Code's hooks and the pre-commit hook.
RULE_FOLDERS = [".claude/hooks", ".githooks"]


def repo_path(file_path: str, cwd: str) -> str:
    """The file's full path, from cwd when it is relative, with / between folders and in lower case, as Windows ignores case.

    Read as a Windows path, which takes / and \\ alike, so the same rule holds on Linux.
    """
    return "/" + (PureWindowsPath(cwd) / file_path).as_posix().lower()


def is_a_rule_file(file_path: str, cwd: str) -> bool:
    """Whether the file is a rule file, or a file in a folder of rule files."""
    path = repo_path(file_path, cwd)
    return any(path.endswith("/" + rule_file) for rule_file in RULE_FILES) or any(
        f"/{folder}/" in path for folder in RULE_FOLDERS
    )


def main():
    """Read the tool call from stdin and print a question for the user when it edits a rule file, else nothing."""
    tool_call = json.load(sys.stdin)
    tool_input = tool_call.get("tool_input", {})
    file_path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not file_path or not is_a_rule_file(file_path, tool_call.get("cwd", ".")):
        return
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": (
                f"{file_path} is a rule file: it holds or runs the job rules, or checks what an agent does. "
                "The user says whether an agent edits it."
            ),
        }
    }
    print(json.dumps(output))


if __name__ == "__main__":
    main()
