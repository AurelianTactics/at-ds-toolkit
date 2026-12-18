"""Run check_project after an agent edits a file of a project folder, and show the agent any fault.

Claude Code runs this as a PostToolUse hook on Edit, Write and MultiEdit
(.claude/settings.json) and sends the tool call as JSON on stdin, once the
edit is made. When the file edited is a ``.sql`` file, a settings file
(``.yaml`` or ``.yml``) or a ``functions.py`` of a project folder, the folder nearest
above it that holds ``project.yaml``, the hook runs every job rule on that
folder with the check_project command, scripts/check_project.py, of the repo
the hook sits in. It prints nothing when there is no fault, or when the file
is not one it checks; else it prints the faults, which Claude Code shows the
agent. The edit is made either way.

check_project needs the toolkit's packages, so it is run with ``uv run``;
the hook itself uses only Python's standard library. When ``uv`` cannot be
run, the hook tells the agent that check_project did not run, rather than
print nothing as if there were no fault. The hook is described in
docs/guardrails.md.
"""

import json
import subprocess
import sys
from pathlib import Path

# The repo the hook sits in, at .claude/hooks/: its check_project command is the one run.
REPO_DIR = Path(__file__).resolve().parent.parent.parent
CHECK_PROJECT = "scripts/check_project.py"
PROJECT_SETTINGS_FILE = "project.yaml"


def is_a_project_file_kind(path: Path) -> bool:
    """Whether the file is a kind the hook checks: a ``.sql`` file, a settings file (``.yaml`` or ``.yml``) or a
    ``functions.py``."""
    return path.suffix.lower() in [".sql", ".yaml", ".yml"] or path.name == "functions.py"


def project_folder(path: Path) -> Path | None:
    """The folder nearest above the file that holds ``project.yaml``, or None when there is none."""
    for folder in path.parents:
        if (folder / PROJECT_SETTINGS_FILE).is_file():
            return folder
    return None


def check_project_says(folder: Path) -> str:
    """What the agent is told after check_project runs on the project folder: the lines it prints when the folder has
    a fault, a line saying it did not run when ``uv`` cannot be run, or an empty text when it found no fault."""
    command = ["uv", "run", "python", CHECK_PROJECT, str(folder)]
    try:
        result = subprocess.run(command, cwd=REPO_DIR, capture_output=True, text=True, check=False)
    except OSError as error:
        return (
            f"check_project did not run, as uv could not be run ({error}), so the project folder {folder} is not "
            f"checked: run uv run python {CHECK_PROJECT} {folder} from {REPO_DIR}."
        )
    if result.returncode == 0:
        return ""
    return "the project folder now breaks a job rule (check_project):\n" + (
        result.stdout.strip() or result.stderr.strip()
    )


def main():
    """Read the tool call from stdin and print the project's faults for the agent, or nothing when there is none."""
    tool_call = json.load(sys.stdin)
    file_path = tool_call.get("tool_input", {}).get("file_path", "")
    if not file_path:
        return
    path = Path(tool_call.get("cwd", ".")) / file_path
    folder = project_folder(path) if is_a_project_file_kind(path) else None
    if folder is None:
        return
    said = check_project_says(folder)
    if not said:
        return
    output = {"decision": "block", "reason": f"The edit was made, but {said}"}
    print(json.dumps(output))


if __name__ == "__main__":
    main()
