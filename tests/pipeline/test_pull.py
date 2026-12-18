"""The pull stage applies the project's treatment functions, named in its settings file, in order."""

import copy

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_project import PULL, ROWS, write_project
from data.pipeline_settings import NOT_UPPER_CASE_TABLES, UPPER_CASE_TABLES, not_upper_case_table_message


def pull_changed(**settings) -> dict:
    """A deep copy of PULL with the settings given replaced."""
    result = copy.deepcopy(PULL)
    result.update(settings)
    return result


# --- run_pull ----------------------------------------------------------------


def test_run_pull_applies_the_treatment_functions_in_order(tmp_path):
    treated = pipeline.run_pull(PULL, pd.DataFrame(ROWS), write_project(tmp_path))

    expected = pd.DataFrame({"id": [1, 3], "amount": [11.0, 5.0]}, index=[0, 2])
    pd.testing.assert_frame_equal(treated, expected)


def test_run_pull_applies_the_functions_in_the_order_the_settings_list_them(tmp_path):
    settings = pull_changed(treatment_functions=["drop_negative_amounts", "add_one", "double_amount"])

    treated = pipeline.run_pull(settings, pd.DataFrame(ROWS), write_project(tmp_path))

    assert treated["amount"].tolist() == [12.0, 6.0]


def test_run_pull_with_no_treatment_functions_returns_the_rows_as_they_are(tmp_path):
    rows = pd.DataFrame(ROWS)

    treated = pipeline.run_pull(pull_changed(treatment_functions=[]), rows, write_project(tmp_path))

    pd.testing.assert_frame_equal(treated, pd.DataFrame(ROWS))


def test_run_pull_prints_a_line_for_each_function_with_the_rows_and_columns_it_returned(tmp_path, capsys):
    pipeline.run_pull(PULL, pd.DataFrame(ROWS), write_project(tmp_path))

    assert capsys.readouterr().out.splitlines() == [
        "Applied drop_negative_amounts: 3 rows and 2 columns in, 2 and 2 out.",
        "Applied double_amount: 2 rows and 2 columns in, 2 and 2 out.",
        "Applied add_one: 2 rows and 2 columns in, 2 and 2 out.",
    ]


def test_run_pull_names_a_function_that_is_not_in_the_project_file_before_applying_any(tmp_path, capsys):
    settings = pull_changed(treatment_functions=["double_amount", "tripple_amount"])

    with pytest.raises(ValueError, match=r"^Function 'tripple_amount' is not in the project's functions\.py \(.*\)\.$"):
        pipeline.run_pull(settings, pd.DataFrame(ROWS), write_project(tmp_path))
    assert capsys.readouterr().out == ""


def test_run_pull_names_a_name_of_the_project_file_that_is_not_a_function(tmp_path):
    settings = pull_changed(treatment_functions=["LIMIT"])

    with pytest.raises(ValueError, match=r"^Function 'LIMIT' is not in the project's functions\.py"):
        pipeline.run_pull(settings, pd.DataFrame(ROWS), write_project(tmp_path))


def test_run_pull_names_a_function_that_returns_something_other_than_a_dataframe(tmp_path):
    settings = pull_changed(treatment_functions=["double_amount", "returns_a_list"])

    with pytest.raises(TypeError, match=r"^Function 'returns_a_list' must return a DataFrame, not list\.$"):
        pipeline.run_pull(settings, pd.DataFrame(ROWS), write_project(tmp_path))


def test_run_pull_says_the_project_folder_has_no_functions_file(tmp_path):
    with pytest.raises(ValueError, match=r"^The project has no functions\.py: .*functions\.py is not a file\.$"):
        pipeline.run_pull(PULL, pd.DataFrame(ROWS), tmp_path)


def test_run_pull_takes_the_project_folder_as_text_too(tmp_path):
    treated = pipeline.run_pull(PULL, pd.DataFrame(ROWS), str(write_project(tmp_path)))

    assert treated["amount"].tolist() == [11.0, 5.0]


def test_run_pull_checks_its_settings_before_applying_any_function(tmp_path, capsys):
    with pytest.raises(ValueError, match=r"^Unknown pull setting 'overwrit'\.$"):
        pipeline.run_pull(pull_changed(overwrit=True), pd.DataFrame(ROWS), write_project(tmp_path))
    assert capsys.readouterr().out == ""


# --- check_pull_settings -----------------------------------------------------


def test_check_pull_settings_accepts_a_whole_pull():
    pipeline.check_pull_settings(copy.deepcopy(PULL))


def test_check_pull_settings_names_an_unknown_setting():
    with pytest.raises(ValueError, match=r"^Unknown pull setting 'tabel'\.$"):
        pipeline.check_pull_settings(pull_changed(tabel="CHURN"))


@pytest.mark.parametrize("name", ["sql", "treatment_functions", "write_table", "overwrite", "max_rows"])
def test_check_pull_settings_names_a_missing_setting(name):
    settings = copy.deepcopy(PULL)
    del settings[name]

    with pytest.raises(ValueError, match=rf"^Missing pull setting {name!r}\.$"):
        pipeline.check_pull_settings(settings)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("sql", 3, r"^Setting 'sql' must be a file name, not 3\.$"),
        ("sql", "", r"^Setting 'sql' must be a file name, not ''\.$"),
        (
            "treatment_functions",
            "add_one",
            r"^Setting 'treatment_functions' must be a list of function names, not 'add_one'\.$",
        ),
        (
            "treatment_functions",
            ["add_one", 2],
            r"^Setting 'treatment_functions' must be a list of function names, not \['add_one', 2\]\.$",
        ),
        ("write_table", None, r"^Setting 'write_table' must be a table name, not None\.$"),
        ("write_table", "", r"^Setting 'write_table' must be a table name, not ''\.$"),
        ("overwrite", "no", r"^Setting 'overwrite' must be true or false, not 'no'\.$"),
        ("overwrite", 0, r"^Setting 'overwrite' must be true or false, not 0\.$"),
        ("max_rows", 1_000.0, r"^Setting 'max_rows' must be a whole number, not 1000\.0\.$"),
        ("max_rows", "1000", r"^Setting 'max_rows' must be a whole number, not '1000'\.$"),
        ("max_rows", None, r"^Setting 'max_rows' must be a whole number, not None\.$"),
        ("max_rows", True, r"^Setting 'max_rows' must be a whole number, not True\.$"),
        ("limit_rows", 10.5, r"^Setting 'limit_rows' must be a whole number, not 10\.5\.$"),
        ("limit_rows", "10", r"^Setting 'limit_rows' must be a whole number, not '10'\.$"),
    ],
)
def test_check_pull_settings_names_a_setting_of_the_wrong_type(name, value, message):
    with pytest.raises(TypeError, match=message):
        pipeline.check_pull_settings(pull_changed(**{name: value}))


@pytest.mark.parametrize("table", NOT_UPPER_CASE_TABLES)
def test_check_pull_settings_refuses_a_write_table_that_is_not_upper_case_in_one_line_naming_it_and_the_name(table):
    with pytest.raises(ValueError, match=not_upper_case_table_message("write_table", table)):
        pipeline.check_pull_settings(pull_changed(write_table=table))


@pytest.mark.parametrize("table", UPPER_CASE_TABLES)
def test_check_pull_settings_accepts_an_upper_case_write_table(table):
    pipeline.check_pull_settings(pull_changed(write_table=table))


@pytest.mark.parametrize(("name", "value"), [("max_rows", 0), ("max_rows", -5), ("limit_rows", 0), ("limit_rows", -1)])
def test_check_pull_settings_refuses_a_row_limit_below_1(name, value):
    with pytest.raises(ValueError, match=rf"^Setting {name!r} must be 1 or more, not {value}\.$"):
        pipeline.check_pull_settings(pull_changed(**{name: value}))


def test_check_pull_settings_accepts_a_limit_rows_up_to_max_rows():
    pipeline.check_pull_settings(pull_changed(max_rows=1_000, limit_rows=10))
    pipeline.check_pull_settings(pull_changed(max_rows=1_000, limit_rows=1_000))


def test_check_pull_settings_refuses_a_limit_rows_above_max_rows_naming_both():
    with pytest.raises(
        ValueError, match=r"^Setting 'limit_rows' must not be above 'max_rows', 1000, and it is 1001\.$"
    ):
        pipeline.check_pull_settings(pull_changed(max_rows=1_000, limit_rows=1_001))
