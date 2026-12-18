"""The page for the toolkit as a copy in another repo, and the instructions file for GitHub Copilot.

The pipeline index lists the page, and every link of the page leads to a
file. The VS Code settings the page gives for Copilot ask before saving each
rule file Claude Code's rule-file hook asks about, and before each submit
command, snow and snowsql; the page's own list of rule files and the
instructions file name each rule file too.
The page's one command for the job-rule tests names test files that exist.
The page and the files are read as text; no link is opened over the
network, and Copilot is never run.
"""

import importlib.util
import json
import re
from pathlib import Path

REPO_DIR = Path(__file__).parent.parent
PIPELINE_INDEX = REPO_DIR / "docs" / "pipeline" / "index.md"
COPY_PAGE = REPO_DIR / "docs" / "pipeline" / "copy-in-another-repo.md"
COPILOT_INSTRUCTIONS = REPO_DIR / ".github" / "copilot-instructions.md"
EDIT_HOOK = REPO_DIR / ".claude" / "hooks" / "check_edit.py"

MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")
JSON_BLOCK = re.compile(r"^```json\n(.*?)^```", re.DOTALL | re.MULTILINE)

# The commands the page's terminal rule makes Copilot ask before: the two submit commands, snow and snowsql.
SNOWFLAKE_COMMANDS = ["submit_job", "submit_proving_job", "snow", "snowsql"]


def relative_links(page: Path) -> list[str]:
    """The page's links to other files, as written, without any ``#`` part, leaving out links to the web and within the page."""
    links = MARKDOWN_LINK.findall(page.read_text(encoding="utf-8"))
    return [link.split("#")[0] for link in links if not link.startswith(("http:", "https:", "mailto:", "#"))]


def rule_files_of_the_edit_hook() -> list[str]:
    """The rule files and the folders of rule files Claude Code's rule-file hook asks about, by their path in the repo."""
    spec = importlib.util.spec_from_file_location("check_edit", EDIT_HOOK)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    return [*hook.RULE_FILES, *hook.RULE_FOLDERS]


def copilot_settings() -> dict:
    """The VS Code settings the page gives for Copilot: its one json code block, read as JSON."""
    blocks = JSON_BLOCK.findall(COPY_PAGE.read_text(encoding="utf-8"))
    assert len(blocks) == 1, "the page should give Copilot's settings in one json code block"
    return json.loads(blocks[0])


def test_the_pipeline_index_lists_the_page():
    assert "copy-in-another-repo.md" in relative_links(PIPELINE_INDEX), "the pipeline index does not list the page"


def test_the_pages_links_lead_to_files():
    broken = [link for link in relative_links(COPY_PAGE) if not (COPY_PAGE.parent / link).exists()]

    assert broken == [], "the page links to files that do not exist"


def test_copilots_edit_rule_asks_before_saving_each_rule_file_of_the_rule_file_hook():
    edit_rule = copilot_settings()["chat.tools.edits.autoApprove"]
    # Each entry is the rule file's path, or the folder's path and /**, after **/ to match it in any folder.
    patterns = {pattern.removeprefix("**/").removesuffix("/**"): ask for pattern, ask in edit_rule.items()}

    assert patterns == dict.fromkeys(rule_files_of_the_edit_hook(), False), (
        "Copilot's edit rule and Claude Code's rule-file hook name different files, or the rule does not ask"
    )


def test_copilots_terminal_rule_asks_before_each_submit_command_snow_and_snowsql():
    terminal_rule = copilot_settings()["chat.tools.terminal.autoApprove"]

    assert terminal_rule == {f"/\\b{command}\\b/": False for command in SNOWFLAKE_COMMANDS}, (
        "Copilot's terminal rule does not ask before exactly the submit commands, snow and snowsql"
    )


def test_the_pages_list_of_rule_files_names_each_rule_file_of_the_rule_file_hook():
    page = COPY_PAGE.read_text(encoding="utf-8")

    unnamed = [path for path in rule_files_of_the_edit_hook() if f"`{path}" not in page]
    assert unnamed == [], "the page's list of rule files does not name these rule files"


def test_the_copilot_instructions_file_names_each_rule_file():
    instructions = COPILOT_INSTRUCTIONS.read_text(encoding="utf-8")

    unnamed = [path for path in rule_files_of_the_edit_hook() if f"`{path}" not in instructions]
    assert unnamed == [], "the instructions file does not name these rule files"


def test_the_job_rule_tests_command_names_test_files_that_exist():
    commands = [
        line for line in COPY_PAGE.read_text(encoding="utf-8").splitlines() if line.startswith("uv run pytest tests/")
    ]
    assert len(commands) == 1, "the page should give the job-rule tests as one command"

    named = commands[0].removeprefix("uv run pytest ").split()
    missing = [path for path in named if not (REPO_DIR / path).is_file()]
    assert missing == [], "the job-rule tests command names test files that do not exist"
