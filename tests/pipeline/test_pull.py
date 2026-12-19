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


# --- PII columns ---------------------------------------------------------------


def test_run_pull_drops_each_pii_column_and_keeps_the_others(tmp_path):
    rows = pd.DataFrame({"id": [1, 3], "amount": [5.0, 2.0], "email": ["a@b.org", "c@d.org"], "full_name": ["A", "B"]})
    settings = pull_changed(treatment_functions=[], pii_columns=["email", "full_name"])

    treated = pipeline.run_pull(settings, rows, write_project(tmp_path))

    pd.testing.assert_frame_equal(treated, pd.DataFrame({"id": [1, 3], "amount": [5.0, 2.0]}))


def test_run_pull_drops_the_pii_columns_after_the_treatment_functions_so_one_can_read_them(tmp_path):
    rows = pd.DataFrame({"id": [1, 3], "email": ["a@b.org", "c@d.org"]})
    settings = pull_changed(treatment_functions=["add_email_domain"], pii_columns=["email"], not_pii=["email_domain"])

    treated = pipeline.run_pull(settings, rows, write_project(tmp_path))

    pd.testing.assert_frame_equal(treated, pd.DataFrame({"id": [1, 3], "email_domain": ["b.org", "d.org"]}))


# Rows with two columns that look like PII: contact by its values, emails, and home_phone by its name.
LOOK_LIKE_PII = pd.DataFrame(
    {"id": [1, 3], "contact": ["ember399@example.com", "maple558@example.net"], "home_phone": [0, 1]}
)


def test_run_pull_stops_naming_each_column_that_looks_like_pii_and_is_in_neither_list(tmp_path):
    settings = pull_changed(treatment_functions=[])

    with pytest.raises(ValueError) as raised:
        pipeline.run_pull(settings, LOOK_LIKE_PII, write_project(tmp_path))

    assert str(raised.value) == (
        "These columns look like PII and are in neither pii_columns nor not_pii: "
        "contact (values look like emails), home_phone (name contains 'phone'). "
        "Add each to pii_columns, to drop it, or to not_pii."
    )


def test_run_pull_quotes_no_value_when_it_stops_on_a_column_that_looks_like_pii(tmp_path):
    with pytest.raises(ValueError) as raised:
        pipeline.run_pull(pull_changed(treatment_functions=[]), LOOK_LIKE_PII, write_project(tmp_path))

    assert "ember399" not in str(raised.value)
    assert "example" not in str(raised.value)


def test_run_pull_keeps_a_column_that_looks_like_pii_when_not_pii_names_it(tmp_path):
    settings = pull_changed(treatment_functions=[], pii_columns=["contact"], not_pii=["home_phone"])

    treated = pipeline.run_pull(settings, LOOK_LIKE_PII, write_project(tmp_path))

    assert list(treated.columns) == ["id", "home_phone"]


@pytest.mark.parametrize(
    ("pii_columns", "not_pii", "message"),
    [
        (
            ["contact", "emial"],
            ["home_phone"],
            r"^Setting 'pii_columns' names a column the rows do not have: 'emial'\.$",
        ),
        (["contact"], ["home_phone", "phone"], r"^Setting 'not_pii' names a column the rows do not have: 'phone'\.$"),
    ],
)
def test_run_pull_refuses_a_name_in_either_list_that_the_rows_do_not_have(tmp_path, pii_columns, not_pii, message):
    settings = pull_changed(treatment_functions=[], pii_columns=pii_columns, not_pii=not_pii)

    with pytest.raises(ValueError, match=message):
        pipeline.run_pull(settings, LOOK_LIKE_PII, write_project(tmp_path))


def test_run_pull_names_every_name_of_a_list_that_the_rows_do_not_have(tmp_path):
    settings = pull_changed(treatment_functions=[], pii_columns=["contact", "emial", "nmae"], not_pii=["home_phone"])

    with pytest.raises(
        ValueError, match=r"^Setting 'pii_columns' names columns the rows do not have: 'emial', 'nmae'\.$"
    ):
        pipeline.run_pull(settings, LOOK_LIKE_PII, write_project(tmp_path))


# --- check_pull_settings -----------------------------------------------------


def test_check_pull_settings_accepts_a_whole_pull():
    pipeline.check_pull_settings(copy.deepcopy(PULL))


def test_check_pull_settings_names_an_unknown_setting():
    with pytest.raises(ValueError, match=r"^Unknown pull setting 'tabel'\.$"):
        pipeline.check_pull_settings(pull_changed(tabel="CHURN"))


@pytest.mark.parametrize(
    "name", ["sql", "treatment_functions", "write_table", "overwrite", "max_rows", "pii_columns", "not_pii"]
)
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
        ("pii_columns", "email", r"^Setting 'pii_columns' must be a list of column names, not 'email'\.$"),
        ("pii_columns", None, r"^Setting 'pii_columns' must be a list of column names, not None\.$"),
        ("not_pii", ["contact", 3], r"^Setting 'not_pii' must be a list of column names, not \['contact', 3\]\.$"),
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
