"""The agent's command hook, .claude/hooks/check_command.py, run as Claude Code runs it.

Each test sends the hook one Bash or PowerShell tool call as JSON on stdin and
reads the decision it prints: nothing when the call may go ahead, or a refusal
or a question for the owner, with the reason the agent is shown.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / ".claude" / "hooks" / "check_command.py"


def hook_decision(command, cwd, tool="Bash", home=None):
    """The hook's decision on the tool call, and its reason: ("allow", "") when it prints nothing.

    ``home``, when given, is the home folder the hook sees, for a path that starts with ``~``.
    """
    tool_call = {
        "hook_event_name": "PreToolUse",
        "tool_name": tool,
        "tool_input": {"command": command},
        "cwd": str(cwd),
    }
    env = dict(os.environ)
    if home is not None:
        env["HOME"] = str(home)
        env["USERPROFILE"] = str(home)
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps(tool_call),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    if not result.stdout.strip():
        return "allow", ""
    output = json.loads(result.stdout)["hookSpecificOutput"]
    return output["permissionDecision"], output["permissionDecisionReason"]


def test_a_git_command_joined_to_another_command_is_refused(tmp_path):
    verdict, reason = hook_decision("git fetch origin; git merge-base --is-ancestor origin/main HEAD", tmp_path)

    assert verdict == "deny"
    assert "own" in reason


def test_two_git_commands_on_separate_lines_are_refused_from_bash_and_from_powershell(tmp_path):
    command = "git fetch origin\ngit status --short"

    verdicts = [hook_decision(command, tmp_path, tool=tool)[0] for tool in ["Bash", "PowerShell"]]

    assert verdicts == ["deny", "deny"]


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

    assert [hook_decision(command, tmp_path)[0] for command in commands] == ["allow"] * len(commands)


def test_a_git_command_continued_on_the_next_line_goes_ahead(tmp_path):
    in_bash = hook_decision("git log --oneline \\\n    --graph -5", tmp_path, tool="Bash")[0]
    in_powershell = hook_decision("git log --oneline `\n    --graph -5", tmp_path, tool="PowerShell")[0]

    assert [in_bash, in_powershell] == ["allow", "allow"]


def main_checkout_and_worktree(tmp_path):
    """A main checkout, whose .git is a folder, and a worktree, whose .git is a file, each with a src folder."""
    main_checkout = tmp_path / "at-ds-toolkit"
    (main_checkout / ".git").mkdir(parents=True)
    (main_checkout / "src").mkdir()
    worktree = main_checkout / ".claude" / "worktrees" / "agent-1"
    (worktree / "src").mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: ../../../.git/worktrees/agent-1\n")
    return main_checkout, worktree


def git_bash_path(folder):
    """The folder as Git Bash writes it, such as /c/Users/james for C:\\Users\\james."""
    drive, rest = os.path.splitdrive(str(folder))
    return f"/{drive[0].lower()}{rest.replace(os.sep, '/')}" if drive else str(folder)


SWITCHING_COMMANDS = [
    "git checkout -q origin/metrics-192",
    "git switch -c ticket-196-metrics",
    "git reset --hard origin/metrics-192",
]


def test_switching_branches_in_the_main_checkout_asks_the_owner_from_bash_and_from_powershell(tmp_path):
    main_checkout, _ = main_checkout_and_worktree(tmp_path)

    decisions = [
        hook_decision(command, main_checkout / "src", tool=tool)
        for tool in ["Bash", "PowerShell"]
        for command in SWITCHING_COMMANDS
    ]

    assert [verdict for verdict, _ in decisions] == ["ask"] * len(decisions)
    assert all("main checkout" in reason for _, reason in decisions)


def test_switching_branches_in_the_main_checkout_asks_however_git_is_given_its_folder_and_options(tmp_path):
    main_checkout, worktree = main_checkout_and_worktree(tmp_path)

    verdicts = [
        hook_decision(f"git -C {git_bash_path(main_checkout)} checkout main", worktree)[0],
        hook_decision("git -C ~/at-ds-toolkit checkout main", worktree, home=tmp_path)[0],
        hook_decision("git -c advice.detachedHead=false checkout origin/metrics-192", main_checkout)[0],
        hook_decision("git --no-pager checkout origin/metrics-192", main_checkout)[0],
    ]

    assert verdicts == ["ask"] * 4


def test_switching_branches_in_a_worktree_goes_ahead_named_by_its_folder_or_by_git_c(tmp_path):
    main_checkout, worktree = main_checkout_and_worktree(tmp_path)

    in_the_worktree = [hook_decision(command, worktree / "src")[0] for command in SWITCHING_COMMANDS]
    named_with_git_c = hook_decision(f'git -C "{worktree}" checkout -B merge-196 origin/metrics-192', main_checkout)[0]
    named_as_git_bash_does = hook_decision(f"git -C {git_bash_path(worktree)} checkout main", main_checkout)[0]

    assert in_the_worktree == ["allow"] * len(SWITCHING_COMMANDS)
    assert [named_with_git_c, named_as_git_bash_does] == ["allow", "allow"]


# --- commands that reach Snowflake ---------------------------------------------

# One command for each of the six names, as an agent would write it, and three more that reach the user's Snowflake
# folder without naming its connection file.
SNOWFLAKE_COMMANDS = [
    "uv run python scripts/submit_job.py pull projects/customer_churn/pull.yaml",
    "uv run python scripts/submit_proving_job.py",
    'snow sql -q "select current_role()"',
    "snowsql -c dev -q 'select 1'",
    "cat ~/.snowflake/connections.toml",
    "ls ~/.snowflake",
    "cat ~/.snowflake/config.toml",
    "Get-Content $HOME\\.snowflake\\keys\\rsa_key.p8",
]


def test_a_command_that_names_a_way_to_snowflake_asks_the_user_from_bash_and_from_powershell(tmp_path):
    decisions = [
        hook_decision(command, tmp_path, tool=tool) for tool in ["Bash", "PowerShell"] for command in SNOWFLAKE_COMMANDS
    ]

    assert [verdict for verdict, _ in decisions] == ["ask"] * len(decisions)
    assert all("Snowflake" in reason for _, reason in decisions)


def test_a_command_that_names_one_inside_quoted_text_or_as_a_program_path_asks_too(tmp_path):
    commands = [
        'uv run python "scripts/submit_job.py" experiment projects/customer_churn/experiments/base.yaml',
        "bash -c 'snow connection test'",
        "C:/tools/snowsql.exe -q 'select 1'",
    ]

    assert [hook_decision(command, tmp_path)[0] for command in commands] == ["ask"] * len(commands)


def test_a_command_whose_words_only_hold_snow_goes_ahead(tmp_path):
    commands = [
        "cat scripts/setup_snowflake.sh",
        "uv run pytest tests/test_pipeline_job.py",
        "echo snowball snowfall",
        "ls src/at_ds_toolkit/pipeline/snowflake.py",
        "uv run python -c 'import at_ds_toolkit.pipeline.snowflake'",
    ]

    assert [hook_decision(command, tmp_path)[0] for command in commands] == ["allow"] * len(commands)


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
        json.dumps({"tool_name": "Bash", "tool_input": "git status", "cwd": "."}),
        json.dumps({"tool_name": "Bash", "tool_input": {"command": ["snow", "sql"]}, "cwd": "."}),
    ],
)
def test_a_tool_call_the_hook_cannot_read_asks_the_user_and_does_not_crash(stdin):
    verdict, reason = hook_answer_to(stdin)

    assert verdict == "ask"
    assert "could not read" in reason
