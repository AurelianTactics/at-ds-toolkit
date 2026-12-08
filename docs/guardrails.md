# Guardrails

A guardrail is an automated gate that code must pass before it is merged (see [`GLOSSARY.md`](../GLOSSARY.md)). This page lists them and says how to run them.

## The guardrail commands

Run all three from the repo root before you report work done:

```bash
uv run ruff check
uv run ruff format --check
uv run pytest
```

- `uv run ruff check`: the linter, with ruff's default rules.
- `uv run ruff format --check`: the formatter in check mode. It lists the files it would reformat and changes none. To format them, run `uv run ruff format`.
- `uv run pytest`: the full test suite.

`uv run` runs the ruff pinned in the dev group of [`pyproject.toml`](../pyproject.toml), never another ruff installed on the machine. Its settings are there too: a line length of 120, and the notebooks left out of the linter and the formatter, so that a notebook with saved outputs is never rewritten.

## The pre-commit hook

The pre-commit hook, [`.githooks/pre-commit`](../.githooks/pre-commit), runs the linter and the formatter in check mode on the whole repo before each commit. It refuses the commit when either fails. It changes no file and does not run the tests.

Switch it on once after cloning, from the repo root:

```bash
git config core.hooksPath .githooks
```

Worktrees share the setting, so a worktree made from a clone that has it switched on is covered too.
