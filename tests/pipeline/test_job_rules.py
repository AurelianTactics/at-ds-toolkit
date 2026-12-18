"""The plain rules of running a stage as a Snowflake job, which the job entry and the submit command share.

The job entry's and the submit command's own tests run these rules through
the scripts (tests/test_pipeline_job.py, tests/test_pipeline_table_jobs.py);
these call them directly, with no connection.
"""

import shutil
from pathlib import Path

import pytest
import yaml

from at_ds_toolkit.pipeline.job_rules import (
    ALLOWED_IMPORTS,
    REFUSED_CALLS,
    check_end_to_end_settings,
    check_overwrite,
    functions_faults,
    project_faults,
    settings_count_fault,
)
from at_ds_toolkit.pipeline.settings import read_settings

DEMO_PROJECT = Path(__file__).parent.parent.parent / "projects" / "customer_churn"


@pytest.mark.parametrize(
    ("exists", "overwrite", "stops"),
    [(False, False, False), (False, True, False), (True, True, False), (True, False, True)],
)
def test_a_stage_stops_only_when_its_table_exists_and_overwrite_is_not_true(exists, overwrite, stops):
    if stops:
        with pytest.raises(ValueError, match=r"^The table T already exists"):
            check_overwrite("T", exists, overwrite)
    else:
        check_overwrite("T", exists, overwrite)


def test_an_end_to_end_run_takes_three_settings_files_and_any_other_stage_one():
    assert settings_count_fault("end_to_end", ["features.yaml", "experiments/base.yaml"]) is None
    assert settings_count_fault("experiment", []) is None
    assert settings_count_fault("end_to_end", ["features.yaml"]) == (
        "the end_to_end stage takes three settings files: the pull's, the features' and the experiment's"
    )
    assert settings_count_fault("pull", ["features.yaml"]) == "the pull stage takes one settings file"


def test_the_demo_projects_three_settings_files_pass_the_end_to_end_check():
    check_end_to_end_settings(DEMO_PROJECT, ["pull.yaml", "features.yaml", "experiments/base.yaml"])


# --- every job rule on a project folder -----------------------------------------


def test_the_demo_project_breaks_no_job_rule():
    assert project_faults(DEMO_PROJECT) == []


def project_copy(tmp_path: Path) -> Path:
    """A copy of the demo project in tmp_path, to give one fault each."""
    folder = tmp_path / "customer_churn"
    shutil.copytree(DEMO_PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__"))
    return folder


def write_settings(path: Path, settings: dict) -> None:
    """Write settings as the yaml settings file at path."""
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")


def test_a_fault_of_the_project_settings_is_one_line_naming_the_file(tmp_path):
    folder = project_copy(tmp_path)
    project = read_settings(folder / "project.yaml")
    write_settings(folder / "project.yaml", {key: value for key, value in project.items() if key != "schema"})

    assert project_faults(folder) == ["project.yaml: Missing project setting 'schema'."]


@pytest.mark.parametrize(
    ("settings_file", "changed", "fault"),
    [
        ("pull.yaml", {"overwrite": "no"}, "pull.yaml: Setting 'overwrite' must be true or false, not 'no'."),
        ("features.yaml", {"read_table": "churn"}, "features.yaml: Setting 'read_table' must be an upper-case"),
        (
            "register.yaml",
            {"version_name": "1"},
            "register.yaml: Setting 'version_name' must be a plain Snowflake name",
        ),
        ("experiments/fewer_leaves.yaml", {"seed": "7"}, "experiments/fewer_leaves.yaml: Setting 'seed' must be"),
    ],
)
def test_a_fault_of_a_pull_features_register_or_experiment_settings_file_is_one_line_naming_the_file(
    tmp_path, settings_file, changed, fault
):
    folder = project_copy(tmp_path)
    write_settings(folder / settings_file, read_settings(folder / settings_file) | changed)

    faults = project_faults(folder)

    assert len(faults) == 1
    assert faults[0].startswith(fault)


def test_an_ablation_is_resolved_over_its_base_so_a_fault_of_the_base_is_a_fault_of_each_ablation(tmp_path):
    folder = project_copy(tmp_path)
    write_settings(
        folder / "experiments" / "base.yaml", read_settings(folder / "experiments" / "base.yaml") | {"seed": "7"}
    )

    faults = project_faults(folder)

    assert "experiments/drop_income.yaml: Setting 'seed' must be a whole number, not '7'." in faults


def test_an_experiment_settings_file_beside_project_yaml_is_resolved_too(tmp_path):
    folder = project_copy(tmp_path)
    write_settings(folder / "tuned_random.yaml", {"base": "experiments/base.yaml", "seed": "7"})

    assert project_faults(folder) == ["tuned_random.yaml: Setting 'seed' must be a whole number, not '7'."]


def test_a_settings_file_that_is_not_a_mapping_is_a_fault(tmp_path):
    folder = project_copy(tmp_path)
    (folder / "features.yaml").write_text("- CUSTOMER_CHURN\n", encoding="utf-8")

    assert project_faults(folder) == [
        f"features.yaml: Settings file {folder / 'features.yaml'} must hold a mapping of settings."
    ]


SNOWFLAKE_NAME_SETTINGS = ["database", "schema", "compute_pool", "snowflake_stage", "snowflake_experiment"]


@pytest.mark.parametrize("name", SNOWFLAKE_NAME_SETTINGS)
@pytest.mark.parametrize("value", ["at_ds_toolkit", "DB; DROP TABLE T", "DB.PIPELINE", '"DB"', "1DB"])
def test_a_project_setting_that_names_a_snowflake_object_must_be_a_plain_upper_case_name(tmp_path, name, value):
    folder = project_copy(tmp_path)
    write_settings(folder / "project.yaml", read_settings(folder / "project.yaml") | {name: value})

    fault = (
        f"project.yaml: Setting {name!r} must be a plain upper-case Snowflake name: capital letters, digits and "
        f"underscores, starting with a letter or an underscore, not {value!r}."
    )
    assert project_faults(folder) == [fault]


def test_the_runtime_keeps_its_own_check_as_text_and_is_not_held_to_a_snowflake_name(tmp_path):
    folder = project_copy(tmp_path)
    write_settings(folder / "project.yaml", read_settings(folder / "project.yaml") | {"runtime": "3.1"})

    assert project_faults(folder) == []


@pytest.mark.parametrize("sql", ["../pull.sql", "sql/../../pull.sql"])
def test_a_pulls_sql_file_outside_the_project_folder_by_dot_dot_is_refused(tmp_path, sql):
    folder = project_copy(tmp_path)
    write_settings(folder / "pull.yaml", read_settings(folder / "pull.yaml") | {"sql": sql})

    assert project_faults(folder) == [
        f"pull.yaml: Setting 'sql' must name a file in the project folder {folder}, not {sql!r}."
    ]


def test_a_pulls_sql_file_named_by_an_absolute_path_outside_the_project_folder_is_refused(tmp_path):
    folder = project_copy(tmp_path)
    sql = (tmp_path / "pull.sql").as_posix()
    write_settings(folder / "pull.yaml", read_settings(folder / "pull.yaml") | {"sql": sql})

    assert project_faults(folder) == [
        f"pull.yaml: Setting 'sql' must name a file in the project folder {folder}, not {sql!r}."
    ]


def test_a_pulls_sql_file_in_a_subfolder_of_the_project_folder_is_allowed(tmp_path):
    folder = project_copy(tmp_path)
    (folder / "sql").mkdir()
    (folder / "pull.sql").rename(folder / "sql" / "pull.sql")
    write_settings(folder / "pull.yaml", read_settings(folder / "pull.yaml") | {"sql": "sql/./pull.sql"})

    assert project_faults(folder) == []


# --- the functions.py rule ------------------------------------------------------


REFUSED_IMPORT = "is refused: a project's functions may import only pandas, numpy, re, math and datetime."


def test_an_import_in_functions_py_outside_the_list_is_one_line_naming_its_line_and_the_package(tmp_path):
    folder = project_copy(tmp_path)
    functions = folder / "functions.py"
    functions.write_text(functions.read_text(encoding="utf-8") + "\nimport os\n", encoding="utf-8")
    line = len(functions.read_text(encoding="utf-8").splitlines())

    assert project_faults(folder) == [f"functions.py: line {line}: import of 'os' {REFUSED_IMPORT}"]


@pytest.mark.parametrize(
    "source",
    [
        "import pandas as pd\n",
        "import numpy as np\n",
        "import re\n",
        "import math\n",
        "import datetime\n",
        "from pandas import DataFrame\n",
        "from numpy import nan\n",
        "from re import sub\n",
        "from math import log\n",
        "from datetime import datetime, timedelta\n",
        "import numpy.linalg\n",
    ],
)
def test_each_allowed_import_passes(source):
    assert functions_faults(source) == []


@pytest.mark.parametrize(
    ("source", "fault"),
    [
        ("import os\n", f"line 1: import of 'os' {REFUSED_IMPORT}"),
        ("\nimport pandas, subprocess\n", f"line 2: import of 'subprocess' {REFUSED_IMPORT}"),
        ("from os import path\n", f"line 1: import of 'os' {REFUSED_IMPORT}"),
        ("from os.path import join\n", f"line 1: import of 'os.path' {REFUSED_IMPORT}"),
        ("import pandasx\n", f"line 1: import of 'pandasx' {REFUSED_IMPORT}"),
        ("from . import helpers\n", f"line 1: import of '.' {REFUSED_IMPORT}"),
        ("from .pandas import DataFrame\n", f"line 1: import of '.pandas' {REFUSED_IMPORT}"),
    ],
)
def test_an_import_outside_the_list_is_refused(source, fault):
    assert functions_faults(source) == [fault]


def test_an_import_inside_a_function_is_refused():
    source = "import pandas as pd\n\n\ndef f(df):\n    from snowflake.snowpark import Session\n    return df\n"

    assert functions_faults(source) == [f"line 5: import of 'snowflake.snowpark' {REFUSED_IMPORT}"]


@pytest.mark.parametrize("name", ["open", "eval", "exec", "__import__", "print"])
def test_each_refused_call_is_one_line_naming_its_line_and_the_name(name):
    source = f"import pandas as pd\n\n\ndef f(df):\n    {name}('x')\n    return df\n"

    refused = "a project's functions may not call open, eval, exec, __import__ or print."
    assert functions_faults(source) == [f"line 5: a call to {name!r} is refused: {refused}"]


def test_a_method_of_the_same_name_as_a_refused_call_is_allowed():
    assert functions_faults("def f(df):\n    return df.eval('a + b')\n") == []


def test_the_allowed_imports_and_the_refused_calls_are_held_as_written():
    assert ALLOWED_IMPORTS == ["pandas", "numpy", "re", "math", "datetime"]
    assert REFUSED_CALLS == ["open", "eval", "exec", "__import__", "print"]


def test_several_faults_are_given_one_line_each_in_line_order():
    source = "def f(df):\n    import os\n    print(df)\n    return df\n\n\nimport sys\n"

    assert [fault.split(":")[0] for fault in functions_faults(source)] == ["line 2", "line 3", "line 7"]


def test_the_demo_projects_functions_py_passes():
    assert functions_faults((DEMO_PROJECT / "functions.py").read_text(encoding="utf-8")) == []


def test_a_functions_py_that_is_not_python_is_one_fault_naming_its_line(tmp_path):
    folder = project_copy(tmp_path)
    (folder / "functions.py").write_text("import pandas as pd\n\ndef f(df)\n    return df\n", encoding="utf-8")

    assert project_faults(folder) == ["functions.py: line 3: expected ':'"]


def test_a_project_folder_with_no_functions_py_breaks_no_job_rule(tmp_path):
    folder = project_copy(tmp_path)
    (folder / "functions.py").unlink()

    assert project_faults(folder) == []
