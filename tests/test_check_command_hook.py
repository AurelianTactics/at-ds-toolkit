"""The agent's command hook, .claude/hooks/check_command.py, run as Claude Code runs it.

Each test sends the hook one Bash or PowerShell tool call as JSON on stdin and
reads the decision it prints: nothing when the call may go ahead, or a refusal
or a question for the owner, with the reason the agent is shown.
"""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / ".claude" / "hooks" / "check_command.py"


def decision(command, cwd, tool="Bash"):
    """The hook's decision on the tool call, and its reason: ("allow", "") when it prints nothing."""
    tool_call = {
        "hook_event_name": "PreToolUse",
        "tool_name": tool,
        "tool_input": {"command": command},
        "cwd": str(cwd),
    }
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps(tool_call),
        capture_output=True,
        text=True,
        check=True,
    )
    if not result.stdout.strip():
        return "allow", ""
    output = json.loads(result.stdout)["hookSpecificOutput"]
    return output["permissionDecision"], output["permissionDecisionReason"]


def test_a_git_command_joined_to_another_command_is_refused(tmp_path):
    verdict, reason = decision("git fetch origin; git merge-base --is-ancestor origin/main HEAD", tmp_path)

    assert verdict == "deny"
    assert "own" in reason


def test_a_git_command_on_its_own_goes_ahead_piped_or_with_a_quoted_message_of_several_lines(tmp_path):
    commands = [
        "git fetch origin",
        "git log --oneline -5 | head -3",
        'git commit -m "Round the CSVs; keep full precision in memory\n\nCo-Authored-By: Claude"',
        "git commit -m \"$(cat <<'EOF'\nRound the CSVs\n\nCo-Authored-By: Claude\nEOF\n)\"",
        "git commit -m @'\nRound the CSVs; keep full precision\n'@",
        "git commit -m @'\nCheck agents' commands; say how\n'@",
        "git commit -m \"$(cat <<'EOF'\nCheck agents' commands; say how\nEOF\n)\"",
    ]

    assert [decision(command, tmp_path)[0] for command in commands] == ["allow"] * len(commands)


def test_a_command_that_edits_a_file_by_script_is_refused(tmp_path):
    commands = [
        "python - <<'EOF'\nfrom pathlib import Path\np = Path('tests/a.py')\np.write_text(p.read_text().replace('a', 'b'))\nEOF",
        "sed -i 's/old/new/' src/at_ds_toolkit/pipeline/record.py",
        "(Get-Content record.py) -replace 'old', 'new' | Set-Content record.py",
        "Add-Content -Path docs/index.md -Value 'one more line'",
    ]

    decisions = [decision(command, tmp_path, tool="PowerShell") for command in commands]

    assert [verdict for verdict, _ in decisions] == ["deny"] * len(commands)
    assert all("Edit" in reason for _, reason in decisions)


def main_checkout_and_worktree(tmp_path):
    """A main checkout, whose .git is a folder, and a worktree, whose .git is a file, each with a src folder."""
    main_checkout = tmp_path / "at-ds-toolkit"
    (main_checkout / ".git").mkdir(parents=True)
    (main_checkout / "src").mkdir()
    worktree = main_checkout / ".claude" / "worktrees" / "agent-1"
    (worktree / "src").mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: ../../../.git/worktrees/agent-1\n")
    return main_checkout, worktree


SWITCHING_COMMANDS = [
    "git checkout -q origin/metrics-192",
    "git switch -c ticket-196-metrics",
    "git reset --hard origin/metrics-192",
]


def test_switching_branches_in_the_main_checkout_asks_the_owner(tmp_path):
    main_checkout, _ = main_checkout_and_worktree(tmp_path)

    decisions = [decision(command, main_checkout / "src") for command in SWITCHING_COMMANDS]

    assert [verdict for verdict, _ in decisions] == ["ask"] * len(SWITCHING_COMMANDS)
    assert all("main checkout" in reason for _, reason in decisions)


def test_switching_branches_in_a_worktree_goes_ahead_named_by_its_folder_or_by_git_c(tmp_path):
    main_checkout, worktree = main_checkout_and_worktree(tmp_path)

    in_the_worktree = [decision(command, worktree / "src")[0] for command in SWITCHING_COMMANDS]
    named_with_git_c = decision(f'git -C "{worktree}" checkout -B merge-196 origin/metrics-192', main_checkout)[0]

    assert in_the_worktree == ["allow"] * len(SWITCHING_COMMANDS)
    assert named_with_git_c == "allow"


def test_a_script_that_only_reads_goes_ahead(tmp_path):
    commands = [
        "uv run python -c \"import pandas as pd; print(pd.read_csv('metrics.csv').head())\"",
        "Get-Content docs/index.md | Select-Object -First 5",
        "sed -n 1,40p src/at_ds_toolkit/pipeline/record.py",
    ]

    assert [decision(command, tmp_path)[0] for command in commands] == ["allow"] * len(commands)
