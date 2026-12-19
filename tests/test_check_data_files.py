"""The pre-commit hook's check of the staged files: a data file, which holds rows, is refused, the demo csv excepted.

The check is a plain function over a list of paths, ``data_files``; the
command runs it on the files git has staged. The script is loaded from its
file, as the hook runs it.
"""

import subprocess
from pathlib import Path

import pytest

from data.pipeline_runs import load_script

REPO_DIR = Path(__file__).parent.parent

check = load_script(REPO_DIR / "scripts" / "check_data_files.py")


@pytest.mark.parametrize(
    "path",
    ["rows.csv", "projects/churn/rows.parquet", "data/sales.xlsx", "model/frame.pkl", "a/b/c.feather", "ROWS.CSV"],
)
def test_a_data_file_anywhere_in_the_repo_is_refused(path):
    assert check.data_files([path]) == [path]


@pytest.mark.parametrize(
    "path",
    [
        "data/customer_churn.csv",
        "projects/customer_churn/pull.sql",
        "src/at_ds_toolkit/pipeline/pull.py",
        "projects/customer_churn/pull.yaml",
        "notebooks/eda/pandas_demo.ipynb",
        "docs/index.md",
        ".claude/settings.json",
    ],
)
def test_the_demo_csv_and_any_file_of_another_extension_is_let_through(path):
    assert check.data_files([path]) == []


def test_the_demo_csv_is_excepted_by_its_path_only():
    assert check.data_files(["projects/customer_churn/customer_churn.csv"]) == [
        "projects/customer_churn/customer_churn.csv"
    ]


def test_each_data_file_of_the_list_is_returned_in_its_order():
    paths = ["pull.sql", "b.parquet", "data/customer_churn.csv", "a.csv"]

    assert check.data_files(paths) == ["b.parquet", "a.csv"]


def git(folder: Path, *arguments: str) -> None:
    """Run one git command in the folder, and fail the test if it fails."""
    subprocess.run(["git", "-C", str(folder), *arguments], check=True, capture_output=True)


def test_the_command_refuses_a_staged_data_file_and_names_it(tmp_path, monkeypatch, capsys):
    git(tmp_path, "init", "--quiet")
    (tmp_path / "data").mkdir()
    for name in ["rows.csv", "data/customer_churn.csv", "pull.sql"]:
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    git(tmp_path, "add", "rows.csv", "data/customer_churn.csv", "pull.sql")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as stopped:
        check.main()

    assert stopped.value.code == 1
    assert capsys.readouterr().out == "rows.csv is a data file: data files hold rows and are not committed.\n"


def test_the_command_lets_a_commit_with_no_data_file_through(tmp_path, monkeypatch, capsys):
    git(tmp_path, "init", "--quiet")
    (tmp_path / "pull.sql").write_text("x\n", encoding="utf-8")
    (tmp_path / "rows.csv").write_text("x\n", encoding="utf-8")
    git(tmp_path, "add", "pull.sql")
    monkeypatch.chdir(tmp_path)

    check.main()

    assert capsys.readouterr().out == ""


def test_the_pre_commit_hook_runs_the_command():
    hook = (REPO_DIR / ".githooks" / "pre-commit").read_text(encoding="utf-8")

    commands = [line.split("||")[0].strip() for line in hook.splitlines() if line.startswith("uv run ")]

    assert "uv run python scripts/check_data_files.py" in commands
