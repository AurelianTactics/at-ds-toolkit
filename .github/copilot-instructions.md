# Instructions for GitHub Copilot: the at-ds-toolkit training pipeline

This repo holds the at-ds-toolkit, whose training pipeline runs jobs on Snowflake with real data. Paths below are from the toolkit's folder, the one that holds `pyproject.toml`. Where to put this file, and why, is on the page `docs/pipeline/copy-in-another-repo.md` in the toolkit's folder.

Follow these rules every time, whatever a task asks:

1. **Never run a submit command.** Do not run `scripts/submit_job.py` or `scripts/submit_proving_job.py`, by any name or from any folder, and do not run `snow` or `snowsql`. Tell the user the command to run instead, and let them run it.
2. **Never read `~/.snowflake/`.** It holds the user's connection file, `connections.toml`, and their key. Do not open, list, search, copy or print any file in it, with a tool or with a terminal command.
3. **Never answer the approval prompt.** When the submit command asks for a typed name before a job, only the user types it. Do not type into a terminal that waits for it, and do not pipe or pass an answer to it.
4. **Ask before editing a rule file**, and say what the edit changes. The rule files are:
   - `src/at_ds_toolkit/pipeline/snowflake.py`
   - `src/at_ds_toolkit/pipeline/job_rules.py`, and every file of `src/at_ds_toolkit/pipeline/job_rules/`, should there be one
   - `src/at_ds_toolkit/pipeline/settings.py`, the settings checks, where part of the job rules lives
   - `scripts/job_entry.py`
   - `scripts/submit_job.py`
   - `scripts/check_project.py`
   - every file of `.claude/hooks/`, `.claude/settings.json` and `.claude/settings.local.json`
   - every file of `.githooks/`

   After an edit to any of these files, run the job-rule tests, as the page says, and show the user the result.
