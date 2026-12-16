# Coverage

Coverage is the share of the package's lines and branches that the test suite runs. Here it is a measurement, not a guardrail: no command refuses a commit or a merge over it, and it is in neither CI, the pre-commit hook nor the [guardrail commands](guardrails.md).

## The command

Run it from the repo root:

```bash
uv run pytest -n auto --cov=at_ds_toolkit --cov-branch --cov-report=term-missing
```

It runs the full test suite, as the guardrail command does, and prints one line for each module of the package, `src/at_ds_toolkit/`, and for nothing else: not the tests, the scripts or the notebooks. Each line gives the module's statements and those not run, its branches and those partly taken, its percent, and the lines and branches not run. The last line gives the totals. `--cov-branch` counts branches as well as lines.

The command writes its data to `.coverage` in the repo root, which git ignores. [`pytest-cov`](https://pytest-cov.readthedocs.io/) is pinned in the dev group of [`pyproject.toml`](../pyproject.toml).

## The last measurement

2026-12-16, on the finished training pipeline v1 (spec #133, the package as on the branch `ticket-159`, built on commit 89c8711): 99% (4,296 statements, 57 not run; 1,294 branches, 8 partly taken; 3,062 tests). What is not run:

- **The Snowflake module**, `pipeline/snowflake.py`: 48 statements, at 53%. Its calls need a connection, which CI never has ([ADR 0005](adr/0005-every-snowflake-call-sits-in-one-module.md)); its plain parts run with stand-ins, and the owner proves the rest by running the jobs (see [Running a stage as a Snowflake job](pipeline/jobs.md#what-the-owner-proves-by-running-it)).
- **The register stage's extraction of the toolkit from a zip file**, `pipeline/register.py`, 3 statements: the toolkit is imported from a zip file only inside a job.
- **The line that stops an unknown algorithm or treatment step**, `pipeline/algorithms.py` (2 statements) and `pipeline/treatment.py` (2): the settings check stops an unknown name first, so the stage functions never reach these lines.
- **The statement that makes a numpy value a plain Python value**, `pipeline/treatment.py`, which no learned value of the tests reaches, and one branch of the `one_hot` step's settings check, `pipeline/settings.py`.
- **`_numeric_levels` in the pandas EDA helpers**, `eda/pandas_eda/_helpers.py`, 1 statement: it is no longer called, since the levels of a numeric column are learned and assigned by `_learn_numeric_levels` and `_assign_numeric_levels`, which the pipeline's `woe` step reuses.

The previous measurement, 2026-12-10, on the finished EDA v6 work with its review fixes (the package as at commit c89f28f): 100% (2,749 statements, 0 not run; 812 branches, 0 partly taken; 2,293 tests).
