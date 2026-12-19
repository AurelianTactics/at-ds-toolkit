# The toolkit as a copy in another repo

The user may download this repo as a zip and drag it into another repo, where the agent is GitHub Copilot and where there may be no hook and no CI. This page says what to do after the copy, which protections hold whatever the agent does, and the steps that make Copilot ask before it reaches Snowflake or edits a rule file. The toolkit's folder is the one that holds `pyproject.toml`; every command below runs from it.

## What holds whatever the agent does

- **The role's grants** are the barrier ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)): the role the pipeline runs as may only read the source tables and create in one schema of the data science database, whatever code runs as it.
- **The job rules in the submit command and in the job entry** run before every job, with no setting or flag that skips them (see [Job rules](jobs.md#job-rules) and [The session check](jobs.md#the-session-check)); and `write_table`, in the Snowflake module, checks the table stamp before every write, so a table is only ever replaced by the settings file its table stamp names, and only when that file says `overwrite: true` (see [The table stamp](jobs.md#the-table-stamp)). They are in the copy's code, so they hold in the other repo as here, for as long as the rule files are not changed: hence the job-rule tests below, after each copy and after any edit to a rule file.

Everything else is an extra the other repo may not have: Claude Code's hooks, the pre-commit hook and CI. **The typed approval does not stop an agent that can type into a terminal.** Before a job that writes or replaces a kept table, or registers a model, the submit command waits for the user to type a name, and refuses the job when standard input is not a terminal (see [The approval prompt](jobs.md#the-approval-prompt)); an agent that runs the submit command in a terminal can type that name itself. Copilot can, so the approval is not a barrier against it: making Copilot ask before it runs a submit command, below, is set up beside the approval, not in place of it.

## After the copy

### The files written by hand

The zip holds only what this repo tracks. After the copy, write these by hand:

- **The connection file**, `~/.snowflake/connections.toml`, on the user's own machine, never in either repo: the account, the user, the way of signing in, the role and the warehouse, and the data science database as `database`, which must be the project's (see [The session check](jobs.md#the-session-check)). The setup wizard, `bash scripts/setup_snowflake.sh`, can write it in place of the user (see [What to set up](proving-job.md#what-to-set-up)).
- **Each project's folder**: its `project.yaml`, its pull's SQL, its `functions.py` and its settings files (see [Projects and the demo project](index.md#projects-and-the-demo-project) and [every setting](settings.md)). Run `check_project` on it before its first job:

  ```bash
  uv run python scripts/check_project.py <project folder>
  ```

- **The user's own VS Code settings** for Copilot, below; they live on the user's machine, not in the repo.
- **The instructions file for Copilot**, where the other repo already has its own, and the toolkit's `.gitignore`, where the other repo already has its own at the same place: add the toolkit's lines to the other repo's file by hand, as a copy would replace it.

### Run the job-rule tests after each copy and after any edit to a rule file

The job-rule tests check the job rules, the session check, the submit command, the job entry and Claude Code's hooks, with no connection. Run them after each copy, and after any edit to a rule file, from the toolkit's folder:

```bash
uv run pytest tests/pipeline/test_job_rules.py tests/pipeline/test_snowflake_session.py tests/test_check_project.py tests/test_pipeline_job.py tests/test_pipeline_table_jobs.py tests/test_check_command_hook.py tests/test_check_edit_hook.py tests/test_check_project_hook.py tests/test_claude_settings.py
```

They take about a minute, and each test that fails names the rule that no longer holds. The whole suite, `uv run pytest -n auto`, checks the rest of the toolkit too, in a few minutes (see [the guardrails page](../guardrails.md)).

The rule files are those that hold or run the job rules, or check what an agent does:

- the Snowflake module, [`src/at_ds_toolkit/pipeline/snowflake.py`](../../src/at_ds_toolkit/pipeline/snowflake.py);
- the job rules module, [`src/at_ds_toolkit/pipeline/job_rules.py`](../../src/at_ds_toolkit/pipeline/job_rules.py), and every file of `src/at_ds_toolkit/pipeline/job_rules/`, should the job rules become a folder of their own;
- the settings checks, [`src/at_ds_toolkit/pipeline/settings.py`](../../src/at_ds_toolkit/pipeline/settings.py), where part of the job rules lives;
- the job entry, [`scripts/job_entry.py`](../../scripts/job_entry.py), the submit command, [`scripts/submit_job.py`](../../scripts/submit_job.py), and the check_project command, [`scripts/check_project.py`](../../scripts/check_project.py);
- Claude Code's hooks, every file of [`.claude/hooks/`](../../.claude/hooks/), the settings that register them, [`.claude/settings.json`](../../.claude/settings.json), and the user's local settings beside them, `.claude/settings.local.json`, which can switch a hook off;
- the pre-commit hook's folder, every file of [`.githooks/`](../../.githooks/).

### Switch the pre-commit hook on, where the repo allows it

The pre-commit hook runs the linter, the formatter in check mode, `clear --check` on every notebook of the repo, the data file check, `scripts/check_data_files.py`, on the files the commit adds, and `check_project` on the demo project before each commit (see [the guardrails page](../guardrails.md#the-pre-commit-hook)). Git runs a hook from the repo's root folder, so the hook works as written only when the toolkit's files sit at the other repo's root; and git keeps one hooks folder per repo, so switching it on replaces the other repo's own hooks. Where the toolkit's files sit at the root, and the other repo has no hooks of its own or allows these in their place, switch it on once, from the root:

```bash
git config core.hooksPath .githooks
```

Where the hook cannot be switched on, run the job-rule tests above and `check_project` by hand before each commit that touches the toolkit.

## Claude Code in the copy

Claude Code's hooks and its permission rule (see [the agent's hooks](../guardrails.md#the-agents-hooks)) work in the copy only when:

- `.claude/` sits at the toolkit's root, beside `scripts/check_project.py`, and Claude Code is started in the toolkit's folder;
- `python` and `uv` are on the PATH: the hooks run with plain `python`, and the project hook runs `check_project` with `uv run`.

The project hook takes about 5 seconds per edit of a `.sql` file, a settings file or a `functions.py`. The hooks leave these gaps:

- a shell command that reaches `~/.snowflake/` without naming `.snowflake` or `connections.toml`, as through a wildcard such as `~/.snow*` or a variable that holds the path, is not caught: the command hook looks for the names, and the permission rule covers Claude Code's own file tools only;
- an edit made by a shell command, such as `sed -i`, skips the rule-file hook.

## GitHub Copilot

Each step below was read from Copilot's docs on 2026-12-18 and has **not been tried**. Until the user tries one in the other repo and sees it work, it is a step to try, not a protection.

### The terminal rule: ask before a submit command, `snow` and `snowsql`

*Read from Copilot's docs on 2026-12-18; not tried.* In the user's own VS Code settings, `chat.tools.terminal.autoApprove` with `false` for the submit commands, `snow` and `snowsql` makes Copilot ask before it runs a command that names one. There is no value that refuses: a yes still runs the command.

### The edit rule: ask before saving a rule file

*Read from Copilot's docs on 2026-12-18; not tried.* In the same settings, `chat.tools.edits.autoApprove` with `false` for the rule files makes Copilot ask before it saves an edit to one. It names the same files as Claude Code's rule-file hook.

The two rules, as entries of the user's VS Code settings, added beside any entries the two settings already hold:

```json
{
  "chat.tools.terminal.autoApprove": {
    "/\\bsubmit_job\\b/": false,
    "/\\bsubmit_proving_job\\b/": false,
    "/\\bsnow\\b/": false,
    "/\\bsnowsql\\b/": false
  },
  "chat.tools.edits.autoApprove": {
    "**/src/at_ds_toolkit/pipeline/snowflake.py": false,
    "**/src/at_ds_toolkit/pipeline/job_rules.py": false,
    "**/src/at_ds_toolkit/pipeline/settings.py": false,
    "**/scripts/job_entry.py": false,
    "**/scripts/submit_job.py": false,
    "**/scripts/check_project.py": false,
    "**/.claude/settings.json": false,
    "**/.claude/settings.local.json": false,
    "**/src/at_ds_toolkit/pipeline/job_rules/**": false,
    "**/.claude/hooks/**": false,
    "**/.githooks/**": false
  }
}
```

The terminal entries are written between slashes, as regular expressions, so that a command such as `uv run python scripts/submit_job.py ...` is matched by the word `submit_job` wherever it stands; the edit entries are file patterns, so that the rule files are matched wherever the toolkit's folder sits. Whether Copilot matches them so is part of trying the two steps.

### Hooks, in preview

*Read from Copilot's docs on 2026-12-18; not tried.* Copilot's hooks are in preview. Copilot reads hooks from `.github/hooks/*.json`, from `~/.copilot/hooks/` and from a repo's `.claude/settings.json`, and a hook can refuse a command. Whether it honours this repo's hooks, as written for Claude Code, must be tried.

### The instructions file

*Read from Copilot's docs on 2026-12-18; not tried.* Copilot reads an instructions file, `.github/copilot-instructions.md` or `AGENTS.md`, and treats it as advice: it is told, not stopped. The toolkit's is [`.github/copilot-instructions.md`](../../.github/copilot-instructions.md): never run a submit command, never read `~/.snowflake/`, never answer the approval prompt, and ask before editing a rule file.

Where to put it in the other repo: at the other repo's root, as `.github/copilot-instructions.md`. When the toolkit's files sit at the other repo's root, it is there already. When they sit in a folder of it, or the other repo has an instructions file of its own, add the toolkit's file's lines to the other repo's `.github/copilot-instructions.md` (or its `AGENTS.md`), and give the folder the toolkit sits in where the file says "the toolkit's folder".

### What was not found

*Read from Copilot's docs on 2026-12-18; not tried.* No way was found, without admin rights, to stop Copilot's own file reader opening `~/.snowflake/`. The instructions file asks it not to, and that is advice only.
