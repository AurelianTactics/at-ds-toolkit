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

2026-12-10, on the finished EDA v6 work with its review fixes (the package as at commit c89f28f): 100% (2,749 statements, 0 not run; 812 branches, 0 partly taken; 2,293 tests).
