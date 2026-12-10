# Guardrails

A guardrail is an automated test or tool run that code must pass before it is merged (see [`GLOSSARY.md`](../GLOSSARY.md)). This page lists them and says how to run them.

## The guardrail commands

Run all three from the repo root before you report work done:

```bash
uv run ruff check
uv run ruff format --check
uv run pytest -n auto
```

- `uv run ruff check`: the linter, with ruff's default rules.
- `uv run ruff format --check`: the formatter in check mode. It lists the files it would reformat and changes none. To format them, run `uv run ruff format`.
- `uv run pytest -n auto`: the full test suite, on all cores (pytest-xdist). A warning fails it; a warning that a pinned package makes unavoidable has one commented ignore line in [`pyproject.toml`](../pyproject.toml).

Serial is the default: `uv run pytest tests/pandas_eda/test_overview.py` runs one test file without starting a worker per core, which is faster for one file. The suite passes serially too, with the same number of tests.

Test coverage is not a guardrail. The command that measures it, and its last measurement, are on the [coverage page](coverage.md).

`uv run` runs the ruff pinned in the dev group of [`pyproject.toml`](../pyproject.toml), never another ruff installed on the machine. Its settings are there too: a line length of 120, and the notebooks left out of the linter and the formatter, so that a notebook's cells stay as the owner wrote them.

## Notebooks are committed without outputs

The four EDA notebooks in `notebooks/eda/` are committed with code and notes only: every code cell's outputs are empty and its execution count is unset. A commit that changes a notebook then shows only the code and notes that changed. A test in [`tests/test_notebooks.py`](../tests/test_notebooks.py) fails when any notebook under `notebooks/` holds an output or an execution count, and the pre-commit hook refuses the commit.

After running a notebook by hand, clear it before committing:

```bash
uv run python scripts/nb.py clear                                  # clear the four EDA notebooks
uv run python scripts/nb.py clear notebooks/eda/pandas_demo.ipynb  # clear only the notebooks named
uv run python scripts/nb.py clear --check                          # change nothing, name each notebook that holds an output
```

`clear` empties each code cell's outputs and unsets its execution count, and prints each file it changed; that is the only change git sees. `clear --check` changes no file, prints each notebook that holds an output or an execution count, and fails when there is one.

## The pre-commit hook

The pre-commit hook, [`.githooks/pre-commit`](../.githooks/pre-commit), runs these before each commit: the linter and the formatter in check mode, on the whole repo, and `clear --check`, on the four EDA notebooks.

```bash
uv run ruff check
uv run ruff format --check
uv run python scripts/nb.py clear --check
```

It refuses the commit when any of them fails, and names the command that clears the notebooks. It changes no file and does not run the tests.

Switch it on once after cloning, from the repo root:

```bash
git config core.hooksPath .githooks
```

Worktrees share the setting, so a worktree made from a clone that has it switched on is covered too.

## CI

The CI workflow, [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), runs on every pull request and on every push to `main`. It runs on Linux, with the Python pinned in [`pyproject.toml`](../pyproject.toml) and the dependencies locked in `uv.lock`, and runs the three guardrail commands above. It does not execute notebooks.

`main` requires its `guardrails` check to pass before a pull request can be merged: the Merge button is greyed out while CI is red or still running. No reviewer is required, and the owner can still push to `main` directly; CI runs on that push too.

A docs test fails if this page, the workflow and the pre-commit hook name different commands.

## When notebooks are run

The four EDA notebooks in `notebooks/eda/` are run with the notebook script, [`scripts/nb.py`](../scripts/nb.py), which runs them in the project's own kernel and prints the time each notebook took:

```bash
uv run python scripts/nb.py run           # run the two demo notebooks, save nothing, print the cells that raised
uv run python scripts/nb.py run --html    # the same, and write each demo as HTML into notebooks/eda/html/
uv run python scripts/nb.py run --blank   # run copies of the two blank notebooks on the demo data, save nothing
```

Each command fails when a cell raised. `run --html` writes, for each demo notebook in which no cell raised, `<name>.html`, a page with the notebook's code, notes and outputs, plots included, made with nbconvert, and `<name>.ipynb`, the executed notebook, into `notebooks/eda/html/`, which git ignores; it makes the folder when it is missing. A demo in which a cell raised is written to neither file, and a line says so. The HTML page is how the owner sees the toolkit in use; the executed notebook is how an agent prints a demo's outputs as text:

```bash
uv run python scripts/nb.py show notebooks/eda/html/pandas_demo.ipynb --section "Overview"
```

- **A ticket that adds or changes a function** runs `run` and reports done only when no cell raised.
- **The finishing ticket of a spec** runs `run --html` and reads the demo notes against the outputs beside them.
- **The blank notebooks are run only by a ticket that changes the notebooks' structure**: the settings cell or the skip logic. `run --blank` runs each one twice, with the demo's target and with no target, from a copy whose settings cell reads the demo data as the demo notebook does and names the demo's segment.
- **Nothing is ever saved into a notebook in the repo.** No command of the script saves outputs into one.

There is no faster run, such as one on a sample of rows. The printed times show when one is needed.

The script also shows a notebook as text and adds a cell to notebooks; its docstring lists every command and option:

```bash
uv run python scripts/nb.py show notebooks/eda/pandas_demo.ipynb --section "Overview"
uv run python scripts/nb.py add-cell notebooks/eda/pandas_demo.ipynb notebooks/eda/pandas_blank.ipynb \
    --after cross-table-code --id new-function-code --kind code --source "eda.new_function(no_text_df)"
```

`show` prints each cell's position, id, kind and source, and a code cell's text outputs, with an image as `[image]`; `--section` limits it to the section under that heading. It reads any notebook file, such as a copy taken from another branch. `add-cell` inserts one cell after the named cell id in each notebook named, and the new cell is the only change git sees. Only some cells have the same id in several notebooks, such as `pii-again-code` in the two demos; most cells, some added since the notebooks were first written among them, have a different id in each. Run `show` to find the id in each notebook: where it is the same, one command adds the cell to them all; where it differs, run `add-cell` once per notebook.
