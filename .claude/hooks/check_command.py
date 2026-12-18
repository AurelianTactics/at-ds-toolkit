"""Check an agent's Bash or PowerShell command before Claude Code runs it.

Claude Code runs this as a PreToolUse hook (.claude/settings.json) and sends
the tool call as JSON on stdin. The hook prints nothing when the command may
run, or a decision for Claude Code with the reason the agent is shown:

- deny: a git command joined to another command with ; && || or a new line.
  Each git command runs as its own call.
- ask: git checkout, git switch or git reset --hard in the main checkout, the
  folder whose .git is a folder. The owner's own work lives there, so the
  owner says yes or no. In a worktree, whose .git is a file, they go ahead.
- ask: a command that names a way to Snowflake, submit_job, submit_proving_job,
  snow, snowsql, connections.toml or .snowflake, the user's Snowflake folder,
  quoted or not. The user says yes or no.
- ask: a tool call the hook cannot read, so it never lets a command through
  by failing.

The rules are described in docs/guardrails.md.
"""

import json
import os
import re
import sys
from pathlib import Path

# Quoted text, such as a commit message, is left out before looking for separators.
# PowerShell here-strings and bash heredocs go first, whole, since their text may hold a lone apostrophe.
POWERSHELL_HERE_STRING = re.compile(r"@'\n.*?\n'@|@\"\n.*?\n\"@", re.DOTALL)
# <<'EOF' ... EOF: the word after << and the line that repeats it, with what lies between.
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?\n\s*\2(?=\s|$)", re.DOTALL)
QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
# A line that ends with \ (bash) or ` (PowerShell) goes on to the next line: one command, not two.
LINE_CONTINUATION = re.compile(r"[\\`]\r?\n")
GIT = re.compile(r"(?:^|[\s;&|(])git(?:\.exe)?\s")
SEPARATOR = re.compile(r";|&&|\|\||\n")
# git and the options it may take before its subcommand, such as -C <folder>, -c <name>=<value> or --no-pager.
GIT_AND_OPTIONS = r"\bgit(?:\.exe)?(?:\s+(?:-[Cc]\s+\S+|--?[\w-]+(?:=\S+)?))*\s+"
# git checkout, git switch and git reset --hard, looked for outside quoted text.
GIT_SWITCH = re.compile(GIT_AND_OPTIONS + r"(?:checkout|switch)\b|" + GIT_AND_OPTIONS + r"reset\b.*--hard")
# The folder git -C names, quoted or not.
GIT_C_FOLDER = re.compile(r"\bgit(?:\.exe)?\s+(?:\S+\s+)*?-C\s+(?:\"([^\"]*)\"|'([^']*)'|(\S+))")
# A Git Bash path on Windows, such as /c/Users/james, which Windows writes C:/Users/james.
GIT_BASH_DRIVE = re.compile(r"^/([a-zA-Z])(?=/|$)")
# The names of a way to Snowflake: the two submit commands, Snowflake's two command-line tools, their connection file
# and the user's Snowflake folder, which holds it and the key. Each is looked for as a whole word, so snowflake.py,
# at_ds_toolkit.pipeline.snowflake, snowball or test_submit_job.py go ahead.
SNOWFLAKE_NAMES = ["submit_job", "submit_proving_job", "snow", "snowsql", "connections.toml", ".snowflake"]
SNOWFLAKE = re.compile("|".join(rf"(?<![\w-]){re.escape(name)}(?![\w-])" for name in SNOWFLAKE_NAMES))


def unquoted(command: str) -> str:
    """The command with its here-strings, heredocs and quoted text taken out."""
    return QUOTED.sub("''", HEREDOC.sub("''", POWERSHELL_HERE_STRING.sub("''", command)))


def git_joined_to_another_command(command: str) -> bool:
    """Whether the command runs git and joins it to another command."""
    bare = LINE_CONTINUATION.sub(" ", unquoted(command)).strip()
    return bool(GIT.search(bare)) and bool(SEPARATOR.search(bare))


def folder_path(named: str, cwd: str) -> Path:
    """The folder a command names: a ~ path from the home folder, a Git Bash /c/ path as C:/ on Windows, a relative one from cwd."""
    named = os.path.expanduser(named)
    if os.name == "nt":
        named = GIT_BASH_DRIVE.sub(r"\1:", named)
    return Path(cwd) / named


def git_folder(command: str, cwd: str) -> Path:
    """The folder the git command runs in: the one git -C names, else the current folder."""
    match = GIT_C_FOLDER.search(command)
    if match is None:
        return Path(cwd)
    named = next(group for group in match.groups() if group is not None)
    return folder_path(named, cwd)


def in_the_main_checkout(folder: Path) -> bool:
    """Whether the folder sits in a main checkout, whose .git is a folder, rather than in a worktree, whose .git is a file."""
    for candidate in [folder, *folder.parents]:
        dot_git = candidate / ".git"
        if dot_git.exists():
            return dot_git.is_dir()
    return False


def switches_branch_in_the_main_checkout(command: str, cwd: str) -> bool:
    """Whether the command runs git checkout, git switch or git reset --hard in the main checkout."""
    return bool(GIT_SWITCH.search(unquoted(command))) and in_the_main_checkout(git_folder(command, cwd))


def names_a_way_to_snowflake(command: str) -> bool:
    """Whether the command names a submit command, snow, snowsql, connections.toml or .snowflake, in quoted text too."""
    return bool(SNOWFLAKE.search(command))


def decision(verdict: str, reason: str) -> dict:
    """The output that gives Claude Code the verdict, deny or ask, and the reason shown."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": verdict,
            "permissionDecisionReason": reason,
        }
    }


def command_decision(text: str) -> dict | None:
    """The decision on the tool call, as the JSON text Claude Code sends, or None when the command may run.

    Raises when the text is not a tool call the hook can read.
    """
    tool_call = json.loads(text)
    command = tool_call.get("tool_input", {}).get("command", "")
    cwd = tool_call.get("cwd", ".")
    if git_joined_to_another_command(command):
        return decision(
            "deny",
            "Run each git command as its own call, not joined to another command with ; && || or a new line. "
            "To run git in another folder, use git -C <folder> instead of cd.",
        )
    if switches_branch_in_the_main_checkout(command, cwd):
        return decision(
            "ask",
            "This changes the branch or files of the main checkout, where the owner works. "
            "An agent works in its own worktree; reading another branch needs no checkout: "
            "git show <branch>:<path> or git diff.",
        )
    if names_a_way_to_snowflake(command):
        return decision(
            "ask",
            "This command names a way to Snowflake (a submit command, snow, snowsql, connections.toml or .snowflake). "
            "The user says whether an agent runs it.",
        )
    return None


def main():
    """Read the tool call from stdin and print the decision, or nothing when the command may run.

    A tool call the hook cannot read is asked about, never let through.
    """
    try:
        output = command_decision(sys.stdin.read())
    # Any error of reading the tool call asks the user: a hook that crashed would let the command run.
    except Exception:  # noqa: BLE001
        output = decision("ask", "The command hook could not read this tool call, so the user says whether it runs.")
    if output is not None:
        print(json.dumps(output))


if __name__ == "__main__":
    main()
