"""The features stage applies the project's feature functions, named in its settings file, in order."""

import copy

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_project import FEATURES, ROWS, write_project
from data.pipeline_settings import NOT_UPPER_CASE_TABLES, UPPER_CASE_TABLES, not_upper_case_table_message


def features_changed(**settings) -> dict:
    """A deep copy of FEATURES with the settings given replaced."""
    result = copy.deepcopy(FEATURES)
    result.update(settings)
    return result


# --- run_features ------------------------------------------------------------


def test_run_features_applies_the_feature_functions_and_returns_the_table_with_its_features(tmp_path):
    featured = pipeline.run_features(FEATURES, pd.DataFrame(ROWS), write_project(tmp_path))

    expected = pd.DataFrame({"id": [1, 2, 3], "amount": [5.0, -1.0, 2.0], "amount_band": ["high", "low", "low"]})
    pd.testing.assert_frame_equal(featured, expected)


def test_run_features_applies_the_functions_in_the_order_the_settings_list_them(tmp_path):
    settings = features_changed(feature_functions=["double_amount", "add_one", "add_amount_band"])

    featured = pipeline.run_features(settings, pd.DataFrame(ROWS), write_project(tmp_path))

    assert featured["amount"].tolist() == [11.0, -1.0, 5.0]
    assert featured["amount_band"].tolist() == ["high", "low", "high"]


def test_run_features_prints_a_line_for_each_function_with_the_rows_and_columns_it_returned(tmp_path, capsys):
    pipeline.run_features(FEATURES, pd.DataFrame(ROWS), write_project(tmp_path))

    assert capsys.readouterr().out.splitlines() == ["Applied add_amount_band: 3 rows and 2 columns in, 3 and 3 out."]


def test_run_features_names_a_function_that_is_not_in_the_project_file(tmp_path):
    settings = features_changed(feature_functions=["add_amount_bands"])

    with pytest.raises(ValueError, match=r"^Function 'add_amount_bands' is not in the project's functions\.py"):
        pipeline.run_features(settings, pd.DataFrame(ROWS), write_project(tmp_path))


def test_run_features_names_a_function_that_returns_something_other_than_a_dataframe(tmp_path):
    settings = features_changed(feature_functions=["returns_a_list"])

    with pytest.raises(TypeError, match=r"^Function 'returns_a_list' must return a DataFrame, not list\.$"):
        pipeline.run_features(settings, pd.DataFrame(ROWS), write_project(tmp_path))


def test_run_features_checks_its_settings_before_applying_any_function(tmp_path, capsys):
    with pytest.raises(ValueError, match=r"^Missing features setting 'read_table'\.$"):
        pipeline.run_features(
            {name: value for name, value in FEATURES.items() if name != "read_table"},
            pd.DataFrame(ROWS),
            write_project(tmp_path),
        )
    assert capsys.readouterr().out == ""


# --- check_features_settings -------------------------------------------------


def test_check_features_settings_accepts_a_whole_features_stage():
    pipeline.check_features_settings(copy.deepcopy(FEATURES))


def test_check_features_settings_accepts_an_empty_list_of_feature_functions():
    pipeline.check_features_settings(features_changed(feature_functions=[]))


def test_check_features_settings_names_an_unknown_setting():
    with pytest.raises(ValueError, match=r"^Unknown features setting 'treatment_functions'\.$"):
        pipeline.check_features_settings(features_changed(treatment_functions=["add_one"]))


@pytest.mark.parametrize("name", ["read_table", "feature_functions", "write_table", "overwrite"])
def test_check_features_settings_names_a_missing_setting(name):
    settings = copy.deepcopy(FEATURES)
    del settings[name]

    with pytest.raises(ValueError, match=rf"^Missing features setting {name!r}\.$"):
        pipeline.check_features_settings(settings)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("read_table", ["CHURN"], r"^Setting 'read_table' must be a table name, not \['CHURN'\]\.$"),
        ("feature_functions", None, r"^Setting 'feature_functions' must be a list of function names, not None\.$"),
        ("write_table", 1, r"^Setting 'write_table' must be a table name, not 1\.$"),
        ("overwrite", "yes please", r"^Setting 'overwrite' must be true or false, not 'yes please'\.$"),
    ],
)
def test_check_features_settings_names_a_setting_of_the_wrong_type(name, value, message):
    with pytest.raises(TypeError, match=message):
        pipeline.check_features_settings(features_changed(**{name: value}))


@pytest.mark.parametrize("name", ["read_table", "write_table"])
@pytest.mark.parametrize("table", NOT_UPPER_CASE_TABLES)
def test_check_features_settings_refuses_a_table_that_is_not_upper_case_in_one_line_naming_the_setting_and_name(
    name, table
):
    with pytest.raises(ValueError, match=not_upper_case_table_message(name, table)):
        pipeline.check_features_settings(features_changed(**{name: table}))


@pytest.mark.parametrize("name", ["read_table", "write_table"])
@pytest.mark.parametrize("table", UPPER_CASE_TABLES)
def test_check_features_settings_accepts_an_upper_case_table(name, table):
    pipeline.check_features_settings(features_changed(**{name: table}))


def test_check_features_settings_refuses_a_stage_that_writes_the_table_it_reads():
    with pytest.raises(ValueError) as refused:
        pipeline.check_features_settings(features_changed(read_table="CHURN", write_table="CHURN"))

    assert str(refused.value) == (
        "Setting 'write_table' must not be CHURN, the table 'read_table' names: "
        "the features stage would replace the table it reads."
    )
