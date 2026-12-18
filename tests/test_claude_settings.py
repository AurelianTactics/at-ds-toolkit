"""Claude Code's settings for this repo, .claude/settings.json, and the hooks they register.

Each hook is registered for the tools it checks and run with plain
``python``, so each must use only Python's standard library. A permission
rule refuses an agent's read of the user's Snowflake folder, ``~/.snowflake/``.
"""

import ast
import json
import sys
from pathlib import Path

REPO_DIR = Path(__file__).parent.parent
SETTINGS = json.loads((REPO_DIR / ".claude" / "settings.json").read_text(encoding="utf-8"))
HOOKS_DIR = REPO_DIR / ".claude" / "hooks"


def registered(event: str) -> dict[str, str]:
    """The hooks registered for the event, as {matcher: command}."""
    return {entry["matcher"]: hook["command"] for entry in SETTINGS["hooks"].get(event, []) for hook in entry["hooks"]}


def test_each_hook_is_registered_for_the_tools_it_checks_and_run_with_python():
    assert registered("PreToolUse") == {
        "Bash|PowerShell": 'python "$CLAUDE_PROJECT_DIR/.claude/hooks/check_command.py"',
        "Edit|Write|MultiEdit|NotebookEdit": 'python "$CLAUDE_PROJECT_DIR/.claude/hooks/check_edit.py"',
    }
    assert registered("PostToolUse") == {
        "Edit|Write|MultiEdit": 'python "$CLAUDE_PROJECT_DIR/.claude/hooks/check_project_after_edit.py"',
    }


def test_every_hook_file_is_registered():
    commands = " ".join([*registered("PreToolUse").values(), *registered("PostToolUse").values()])

    assert [path.name for path in sorted(HOOKS_DIR.glob("*.py")) if path.name not in commands] == []


def test_each_hook_imports_only_from_the_standard_library():
    outside = {}
    for path in sorted(HOOKS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        names += [node.module or "." for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        packages = {name.split(".")[0] for name in names}
        if packages - sys.stdlib_module_names:
            outside[path.name] = sorted(packages - sys.stdlib_module_names)

    assert outside == {}


def test_a_read_of_the_users_snowflake_folder_is_denied():
    assert "Read(~/.snowflake/**)" in SETTINGS["permissions"]["deny"]
