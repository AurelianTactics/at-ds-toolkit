"""Check an agent's Bash or PowerShell command before Claude Code runs it.

Claude Code runs this as a PreToolUse hook (.claude/settings.json) and sends
the tool call as JSON on stdin. The hook prints nothing when the command may
run, or a decision for Claude Code with the reason the agent is shown:

- deny: a git command joined to another command with ; && || or a new line.
  Each git command runs as its own call.
- deny: a command that edits a file by script: sed -i, perl -i, PowerShell's
  Set-Content or Add-Content, or Python that writes a file. Files are created
  and changed with the Write and Edit tools. Writing a command's output to a
  file, such as a test run's with Out-File or >, still goes ahead.
- ask: git checkout, git switch or git reset --hard in the main checkout, the
  folder whose .git is a folder. The owner's own work lives there, so the
  owner says yes or no. In a worktree, whose .git is a file, they go ahead.

The rules are described in docs/guardrails.md.
"""

import json
import re
import sys
from pathlib import Path

# Quoted text, such as a commit message, is left out before looking for separators.
# PowerShell here-strings and bash heredocs go first, whole, since their text may hold a lone apostrophe.
HERE_TEXT = re.compile(r"@'\n.*?\n'@|@\"\n.*?\n\"@|<<-?\s*(['\"]?)(\w+)\1.*?\n\s*\2(?=\s|$)", re.DOTALL)
QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
GIT = re.compile(r"(?:^|[\s;&|(])git(?:\.exe)?\s")
SEPARATOR = re.compile(r";|&&|\|\||\n")
# Commands that edit a file in place, looked for outside quoted text.
EDITING_COMMAND = re.compile(r"\bsed\s+(?:-\w+\s+)*-\w*i|\bperl\s+-\w*i|\bSet-Content\b|\bAdd-Content\b", re.IGNORECASE)
PYTHON = re.compile(r"\bpython\d?(?:\.exe)?\b")
# What Python writes a file with, looked for in the whole command, since the code is often quoted.
PYTHON_WRITE = re.compile(r"\.write_text\(|\.write_bytes\(|\bopen\([^)]*['\"][wa]b?\+?['\"]")
# git checkout, git switch and git reset --hard, looked for outside quoted text.
GIT_SWITCH = re.compile(
    r"\bgit(?:\.exe)?\s+(?:-C\s+\S+\s+)?(?:checkout|switch)\b|\bgit(?:\.exe)?\s+(?:-C\s+\S+\s+)?reset\b.*--hard"
)
# The folder git -C names, quoted or not.
GIT_C_FOLDER = re.compile(r"\bgit(?:\.exe)?\s+-C\s+(?:\"([^\"]*)\"|'([^']*)'|(\S+))")


def unquoted(command: str) -> str:
    """The command with its here-strings, heredocs and quoted text taken out."""
    return QUOTED.sub("''", HERE_TEXT.sub("''", command))


def git_joined_to_another_command(command: str) -> bool:
    """Whether the command runs git and joins it to another command."""
    bare = unquoted(command).strip()
    return bool(GIT.search(bare)) and bool(SEPARATOR.search(bare))


def edits_a_file_by_script(command: str) -> bool:
    """Whether the command edits a file with sed, perl, Set-Content, Add-Content or Python."""
    bare = unquoted(command)
    if EDITING_COMMAND.search(bare):
        return True
    return bool(PYTHON.search(bare)) and bool(PYTHON_WRITE.search(command))


def git_folder(command: str, cwd: str) -> Path:
    """The folder the git command runs in: the one git -C names, else the current folder."""
    match = GIT_C_FOLDER.search(command)
    if match is None:
        return Path(cwd)
    named = next(group for group in match.groups() if group is not None)
    return Path(cwd) / named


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


def decision(verdict: str, reason: str) -> dict:
    """The output that gives Claude Code the verdict, deny or ask, and the reason shown."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": verdict,
            "permissionDecisionReason": reason,
        }
    }


def main():
    """Read the tool call from stdin and print the decision, or nothing when the command may run."""
    tool_call = json.load(sys.stdin)
    command = tool_call.get("tool_input", {}).get("command", "")
    cwd = tool_call.get("cwd", ".")
    if git_joined_to_another_command(command):
        output = decision(
            "deny",
            "Run each git command as its own call, not joined to another command with ; && || or a new line. "
            "To run git in another folder, use git -C <folder> instead of cd.",
        )
    elif edits_a_file_by_script(command):
        output = decision("deny", "Create and change files with the Write and Edit tools, not by a script or command.")
    elif switches_branch_in_the_main_checkout(command, cwd):
        output = decision(
            "ask",
            "This changes the branch or files of the main checkout, where the owner works. "
            "An agent works in its own worktree; reading another branch needs no checkout: "
            "git show <branch>:<path> or git diff.",
        )
    else:
        return
    print(json.dumps(output))


if __name__ == "__main__":
    main()
