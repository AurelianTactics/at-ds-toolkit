# CLAUDE.md
- Data scientist utility `.py` modules: EDA helpers imported into notebooks, where the results are run and read, and a training pipeline whose code is also run as jobs, from settings files.
- Use the vocabulary in `GLOSSARY.md`
- Decisions with lasting consequences are recorded in `docs/adr/`.
- The documentation starts at `docs/index.md`.
- Create and change files with the Write and Edit tools, and run each `git` command as its own plain command.

## Principles

The owner must be able to read a function, check it, and trust it. That outranks cleverness, brevity and generality.

- **Simple over general.** Write plain pandas or plain polars. No abstraction layers, no class hierarchies, no config objects, no decorators.
- **One function, one job.** Short functions with descriptive names and a docstring that says what is shown and what is returned.

## Agent skills

When a ticket branch already contains the integration branch's tip, fast-forward the integration branch to it directly, with no merger agent and no local re-run of the tests; a merger agent is for a real merge.

### Issue tracker

Issues and specs live as GitHub issues in the repo `AurelianTactics/at-ds-toolkit`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
