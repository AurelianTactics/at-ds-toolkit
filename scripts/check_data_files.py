"""Refuse a commit that adds a data file, a file that holds rows, anywhere in the repo.

    uv run python scripts/check_data_files.py

The pre-commit hook runs it from the repo root. It reads the files git has
staged, added, copied, renamed or changed, and prints one line for each
``.csv``, ``.parquet``, ``.xlsx``, ``.pkl`` or ``.feather`` file among them,
then fails. The demo csv, ``data/customer_churn.csv``, is excepted by its
path. It changes no file. Rows of real data rest only in tables a settings
file names (ADR 0009); see docs/guardrails.md.
"""

import subprocess
import sys

# The extensions of the files that hold rows, whatever their case.
DATA_EXTENSIONS = (".csv", ".parquet", ".xlsx", ".pkl", ".feather")
# The one data file the repo holds: the demo data, which the EDA notebooks and the tests read.
DEMO_CSV = "data/customer_churn.csv"


def data_files(paths: list[str]) -> list[str]:
    """Return each path of the list that is a data file, in its order, the demo csv left out.

    A path is given as git gives it: from the repo root, with forward
    slashes. A data file is one whose extension, in any case, is one of
    ``DATA_EXTENSIONS``.
    """
    return [path for path in paths if path.lower().endswith(DATA_EXTENSIONS) and path != DEMO_CSV]


def staged_files() -> list[str]:
    """Return the path of each file staged in the git repo of the current folder, but those staged to be deleted."""
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], capture_output=True, text=True, check=True
    )
    return result.stdout.splitlines()


def main() -> None:
    """Print each staged data file and fail when there is one; print nothing when there is none."""
    refused = data_files(staged_files())
    for path in refused:
        print(f"{path} is a data file: data files hold rows and are not committed.")
    if refused:
        sys.exit(1)


if __name__ == "__main__":
    main()
