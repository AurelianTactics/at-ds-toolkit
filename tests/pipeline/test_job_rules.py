"""The plain rules of running a stage as a Snowflake job, which the job entry and the submit command share.

The job entry's and the submit command's own tests run these rules through
the scripts (tests/test_pipeline_job.py, tests/test_pipeline_table_jobs.py);
these call them directly, with no connection.
"""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from at_ds_toolkit.pipeline.job_rules import (
    ALLOWED_IMPORTS,
    JOIN_CONDITIONS,
    REFUSED_JOINS,
    REFUSED_NAMES,
    REFUSED_SQL_TEXTS,
    REFUSED_SQL_WORDS,
    approval_lines,
    approval_name,
    check_end_to_end_settings,
    check_row_count,
    check_sql,
    check_stage_allowed,
    functions_faults,
    limited_sql,
    project_faults,
    read_stamp,
    row_count_line,
    settings_count_fault,
    sql_tables,
    stamp_text,
    table_stamp,
    table_writes,
    write_decision,
)
from at_ds_toolkit.pipeline.settings import read_settings

DEMO_PROJECT = Path(__file__).parent.parent.parent / "projects" / "customer_churn"


# --- the table stamp and whether a table may be written ----------------------------

# The table stamp a pull of the demo project gives the table it writes, and that same stamp as an earlier job left it.
STAMP = {"project": "CUSTOMER_CHURN", "stage": "pull", "settings_file": "pull.yaml", "git_commit": "abc123"}
EARLIER = STAMP | {"git_commit": "def456", "written": "2026-12-01T09:30:00+00:00"}


def test_a_table_stamp_names_the_project_the_stage_the_settings_file_and_the_git_commit():
    assert table_stamp("CUSTOMER_CHURN", "pull", "./pull.yaml", "abc123") == STAMP
    assert table_stamp("CUSTOMER_CHURN", "features", "features\\v2.yaml", None)["settings_file"] == "features/v2.yaml"


def test_a_table_stamp_is_written_as_one_line_of_json_with_the_time_written_and_read_back():
    text = stamp_text(STAMP, datetime(2026, 12, 18, 14, 5, 9, 123, tzinfo=UTC))

    assert "\n" not in text
    assert json.loads(text) == STAMP | {"written": "2026-12-18T14:05:09+00:00"}
    assert read_stamp(text) == STAMP | {"written": "2026-12-18T14:05:09+00:00"}


def test_the_table_stamp_of_a_subset_records_its_limit_rows_and_one_of_a_full_pull_has_none():
    subset = table_stamp("CUSTOMER_CHURN", "pull", "pull.yaml", "abc123", limit_rows=100)

    assert subset == STAMP | {"limit_rows": 100}
    assert read_stamp(stamp_text(subset, datetime(2026, 12, 18, tzinfo=UTC)))["limit_rows"] == 100
    assert "limit_rows" not in table_stamp("CUSTOMER_CHURN", "pull", "pull.yaml", "abc123", limit_rows=None)


@pytest.mark.parametrize(
    "comment", [None, "", "Loaded by hand.", "[1, 2]", json.dumps({"project": "CUSTOMER_CHURN", "stage": "pull"})]
)
def test_a_comment_that_is_not_a_whole_table_stamp_reads_as_no_stamp(comment):
    assert read_stamp(comment) is None


def test_a_table_that_does_not_exist_is_written():
    assert write_decision("CUSTOMER_CHURN", False, None, STAMP, overwrite=False, table_type="transient") == "write"
    assert write_decision("CUSTOMER_CHURN", False, None, STAMP, overwrite=True, table_type="transient") == "write"


def test_a_table_its_own_settings_file_wrote_is_replaced_when_that_file_says_overwrite_true():
    # The git commit and the time written may differ: the project, the stage and the settings file are what count.
    assert write_decision("CUSTOMER_CHURN", True, EARLIER, STAMP, overwrite=True, table_type="transient") == "replace"


def test_a_table_its_own_settings_file_wrote_is_refused_without_overwrite_true():
    with pytest.raises(ValueError) as refused:
        write_decision("CUSTOMER_CHURN", True, EARLIER, STAMP, overwrite=False, table_type="transient")

    assert str(refused.value) == (
        "The table CUSTOMER_CHURN already exists: give the table a new name, or set overwrite: true to replace it."
    )


@pytest.mark.parametrize(
    "other",
    [{"project": "OTHER_PROJECT"}, {"stage": "features"}, {"settings_file": "pull_2027.yaml"}],
)
def test_a_table_another_settings_file_wrote_is_refused_even_with_overwrite_true(other):
    with pytest.raises(ValueError) as refused:
        write_decision("CUSTOMER_CHURN", True, EARLIER | other, STAMP, overwrite=True, table_type="transient")

    message = str(refused.value)
    assert "\n" not in message
    assert message.startswith("The table CUSTOMER_CHURN was written by ")
    assert "only the settings file its table stamp names may replace it" in message


@pytest.mark.parametrize("existing_stamp", [EARLIER, None])
def test_a_temporary_table_is_refused_when_any_table_of_its_name_exists_even_with_overwrite_true(existing_stamp):
    with pytest.raises(ValueError) as refused:
        write_decision("CUSTOMER_CHURN", True, existing_stamp, STAMP, overwrite=True, table_type="temporary")

    assert str(refused.value) == (
        "The table CUSTOMER_CHURN already exists, and under keep_rows: temporary_tables a temporary table of "
        "that name would hide it for the job's session: give the table a new name."
    )
    assert write_decision("CUSTOMER_CHURN", False, None, STAMP, overwrite=False, table_type="temporary") == "write"


def test_a_table_with_no_table_stamp_is_refused_even_with_overwrite_true():
    with pytest.raises(ValueError) as refused:
        write_decision("CUSTOMER_CHURN", True, None, STAMP, overwrite=True, table_type="transient")

    assert str(refused.value) == (
        "The table CUSTOMER_CHURN has no table stamp, so the pipeline did not write it, and it is never replaced: "
        "give the table a new name."
    )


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


@pytest.mark.parametrize("name", ["other_pull.yml", "pulls/other_pull.YML"])
def test_a_yml_settings_file_is_checked_as_a_yaml_one_is(tmp_path, name):
    folder = project_copy(tmp_path)
    (folder / "other.sql").write_text("drop table AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN", encoding="utf-8")
    (folder / name).parent.mkdir(exist_ok=True)
    write_settings(folder / name, read_settings(folder / "pull.yaml") | {"sql": "other.sql"})

    assert project_faults(folder) == [f"{name}: The pull's SQL must start with select or with, not 'drop'."]


def test_a_settings_file_that_is_not_a_mapping_is_a_fault(tmp_path):
    folder = project_copy(tmp_path)
    (folder / "features.yaml").write_text("- CUSTOMER_CHURN\n", encoding="utf-8")

    assert project_faults(folder) == [
        f"features.yaml: Settings file {folder / 'features.yaml'} must hold a mapping of settings."
    ]


SNOWFLAKE_NAME_SETTINGS = [
    "database", "schema", "source_database", "compute_pool", "snowflake_stage", "snowflake_experiment",
]  # fmt: skip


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


# The names a project's functions.py may not use, as the spec and its review give them (#206).
NAMES_REFUSED = [
    "open", "eval", "exec", "__import__", "print",
    "getattr", "setattr", "globals", "locals", "vars", "compile", "__builtins__",
]  # fmt: skip
REFUSED_NAME = (
    "is refused: a project's functions may not use open, eval, exec, __import__, print, getattr, setattr, globals, "
    "locals, vars, compile or __builtins__, nor any name or attribute that starts and ends with __."
)


@pytest.mark.parametrize("name", NAMES_REFUSED)
def test_each_refused_name_called_is_one_line_naming_its_line_and_the_name(name):
    source = f"import pandas as pd\n\n\ndef f(df):\n    {name}('x')\n    return df\n"

    assert functions_faults(source) == [f"line 5: the name {name!r} {REFUSED_NAME}"]


@pytest.mark.parametrize("name", NAMES_REFUSED)
def test_a_refused_name_is_refused_however_it_is_used_not_only_when_called(name):
    source = f"def f(df):\n    g = {name}\n    return g(df)\n"

    assert functions_faults(source) == [f"line 2: the name {name!r} {REFUSED_NAME}"]


def test_a_refused_name_given_another_name_and_then_called_is_refused():
    assert functions_faults("def f(df):\n    write = open\n    write('x', 'w')\n    return df\n") == [
        f"line 2: the name 'open' {REFUSED_NAME}"
    ]


@pytest.mark.parametrize(
    ("source", "fault"),
    [
        ("def f(df):\n    return __name__\n", f"line 2: the name '__name__' {REFUSED_NAME}"),
        ("def f(df):\n    return df.__class__\n", f"line 2: the attribute '__class__' {REFUSED_NAME}"),
        ("def f(df):\n    return ().__class__.__base__\n", f"line 2: the attribute '__base__' {REFUSED_NAME}"),
    ],
)
def test_a_name_or_an_attribute_that_starts_and_ends_with_two_underscores_is_refused(source, fault):
    assert fault in functions_faults(source)


def test_a_method_of_the_same_name_as_a_refused_name_is_allowed():
    assert functions_faults("def f(df):\n    return df.eval('a + b').pipe(df.compile)\n") == []


def test_the_allowed_imports_and_the_refused_names_are_held_as_written():
    assert ALLOWED_IMPORTS == ["pandas", "numpy", "re", "math", "datetime"]
    assert REFUSED_NAMES == NAMES_REFUSED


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


# --- the SQL rule: a pull is one select -------------------------------------------

# The source database and the data science database the SQL rule's tests allow: every table of their SQL is in one.
SOURCE, DATABASE = "A", "D"

# Each SQL text the SQL rule passes.
PASSING_SQL = [
    "select * from A.B.C",
    "SELECT * FROM A.B.C",
    "with t as (select 1 from A.B.C) select * from t",
    "-- a comment first\nselect 1 from A.B.C",
    "/* a block comment */ select 1 from A.B.C",
    "select 1 from A.B.C where x = 'a;b'",
    "select 1 from A.B.C -- a comment;",
]


@pytest.mark.parametrize("sql", PASSING_SQL)
def test_the_sql_rule_passes_one_select(sql):
    check_sql(sql, SOURCE, DATABASE)


def test_a_pulls_sql_that_breaks_the_sql_rule_is_a_fault_of_the_project_naming_the_pulls_settings_file(tmp_path):
    folder = project_copy(tmp_path)
    (folder / "pull.sql").write_text("-- the pull\ndrop table CUSTOMER_CHURN_RAW\n", encoding="utf-8")

    assert project_faults(folder) == ["pull.yaml: The pull's SQL must start with select or with, not 'drop'."]


def test_the_demo_projects_sql_passes_the_sql_rule():
    project = read_settings(DEMO_PROJECT / "project.yaml")

    check_sql((DEMO_PROJECT / "pull.sql").read_text(encoding="utf-8"), project["source_database"], project["database"])


# Each SQL text the SQL rule refuses, with the one line it refuses it with.
REFUSED_SQL = [
    ("", "The pull's SQL is empty: it must be one select."),
    ("-- only a comment\n", "The pull's SQL is empty: it must be one select."),
    ("select 1 from A.B.C;", "The pull's SQL must be one statement with no semicolon, and it has ';'."),
    ("select 1; select 2", "The pull's SQL must be one statement with no semicolon, and it has ';'."),
    ("show tables", "The pull's SQL must start with select or with, not 'show'."),
    ("(select 1)", "The pull's SQL must start with select or with, not '('."),
]


@pytest.mark.parametrize(("sql", "fault"), REFUSED_SQL)
def test_the_sql_rule_refuses_sql_that_is_not_one_select_with_one_line_naming_the_rule_and_the_word(sql, fault):
    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == fault


# The words the SQL rule refuses outside comments and quoted text, as the spec gives them (#206).
REFUSED_WORDS = [
    "insert", "update", "delete", "merge", "drop", "create", "alter", "truncate", "grant", "revoke", "call",
    "execute", "copy", "put", "get", "remove", "use", "set", "begin", "commit", "undrop", "into",
]  # fmt: skip


def test_the_refused_words_are_held_as_written():
    assert REFUSED_SQL_WORDS == REFUSED_WORDS


@pytest.mark.parametrize("word", REFUSED_WORDS)
@pytest.mark.parametrize("case", [str.lower, str.upper, str.title])
def test_the_sql_rule_refuses_each_refused_word_in_any_case(word, case):
    sql = f"select x from A.B.C where {case(word)} = 1"

    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == (
        f"The pull's SQL must not use the word {word!r}, outside comments and single-quoted text: "
        "it could change something."
    )


@pytest.mark.parametrize("word", REFUSED_WORDS)
@pytest.mark.parametrize(
    "sql",
    [
        "select x from A.B.C -- {word} the table\n",
        "/* {word} */ select x from A.B.C",
        "select x from A.B.C where y = '{word}'",
    ],
)
def test_a_refused_word_in_a_comment_or_in_single_quoted_text_passes(word, sql):
    check_sql(sql.format(word=word), SOURCE, DATABASE)


@pytest.mark.parametrize("word", REFUSED_WORDS)
@pytest.mark.parametrize("sql", ['select "{word}" from A.B.C', 'select x from A.B.C where "{upper}" = 1'])
def test_a_refused_word_in_double_quotes_is_refused_as_code(word, sql):
    with pytest.raises(ValueError, match=f"^The pull's SQL must not use the word '{word}', outside comments"):
        check_sql(sql.format(word=word, upper=word.upper()), SOURCE, DATABASE)


@pytest.mark.parametrize(
    "sql",
    [
        "select x from A.B.C # drop table A.B.C\n",
        "select x from A.B.C a # , X.Y.Z x\n",
        "#\nselect x from A.B.C",
        "select a#b from A.B.C",
    ],
)
def test_a_hash_comment_is_refused_as_snowflake_reads_it_as_code(sql):
    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == "The pull's SQL must not use #: Snowflake does not read it as a comment."


def test_a_hash_in_single_quoted_text_or_in_a_comment_passes():
    check_sql("select x from A.B.C where y = '#1' -- a # here\n", SOURCE, DATABASE)


@pytest.mark.parametrize(
    "sql",
    [
        "select x from A.B.C // drop table A.B.C\n",
        "select x from A.B.C a // join X.Y.Z x\n",
        "select x from A.B.C a // , X.Y.Z x\n",
    ],
)
def test_what_follows_a_double_slash_comment_is_checked_as_code(sql):
    with pytest.raises(ValueError):
        check_sql(sql, SOURCE, DATABASE)


def test_the_refused_texts_are_held_as_written():
    assert REFUSED_SQL_TEXTS == ["system$", ".nextval", "$$"]


@pytest.mark.parametrize(
    ("sql", "text"),
    [
        ("select system$whitelist() from A.B.C", "system$"),
        ("select SYSTEM$CLUSTERING_INFORMATION('A.B.C')", "system$"),
        ("select SEQ.NEXTVAL from A.B.C", ".nextval"),
        ("select seq . nextval from A.B.C", ".nextval"),
        ("select $$ hidden code $$ from A.B.C", "$$"),
        ('select "SYSTEM$WHITELIST"() from A.B.C', "system$"),
        ('select seq."NEXTVAL" from A.B.C', ".nextval"),
        ('select "SEQ"."NEXTVAL" from A.B.C', ".nextval"),
    ],
)
def test_the_sql_rule_refuses_a_system_function_a_sequences_next_value_and_dollar_quoted_text(sql, text):
    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == (
        f"The pull's SQL must not use {text!r}, outside comments and single-quoted text: "
        "no system function, no sequence and no $$ text."
    )


@pytest.mark.parametrize(
    "sql",
    [
        "select 'system$whitelist()', 'seq.nextval', '$$' from A.B.C",
        "select x from A.B.C -- system$whitelist() seq.nextval $$\n",
    ],
)
def test_a_refused_text_in_a_comment_or_in_single_quoted_text_passes(sql):
    check_sql(sql, SOURCE, DATABASE)


def test_the_join_lists_are_held_as_written():
    assert REFUSED_JOINS == ["cross join", "natural join"]
    assert JOIN_CONDITIONS == ["on", "using"]


@pytest.mark.parametrize(
    "sql",
    [
        "select * from A.B.C a join D.E.F d on a.id = d.id",
        "select * from A.B.C a LEFT OUTER JOIN D.E.F d ON a.id = d.id",
        "select * from A.B.C a inner join D.E.F d using (id) where a.x = 1",
        "select * from A.B.C a join (select id from D.E.F) d on a.id = d.id",
        "select * from A.B.C a join D.E.F d on a.id = d.id full join D.H.I g using (id)",
        "select * from A.B.C where id in (select id from D.E.F a join D.H.I g on a.id = g.id)",
        "with t as (select * from A.B.C a join D.E.F d on a.id = d.id) select * from t",
        "select a, b from A.B.C",
        # A comma in a later clause, or inside parentheses, puts no table beside another.
        "select * from A.B.C a join D.E.F d on f(a.id, 1) = d.id where a.x in (1, 2) group by a.x, d.y order by d.y",
        "select a from A.B.C qualify row_number() over (partition by a, b order by c) = 1",
        "select a, count(*) from A.B.C group by a having count(*) > 1 order by a, 2 limit 10",
    ],
)
def test_the_sql_rule_passes_every_join_with_on_or_using(sql):
    check_sql(sql, SOURCE, DATABASE)


@pytest.mark.parametrize(
    ("sql", "fault"),
    [
        (
            "select * from A.B.C a cross join D.E.F d",
            "The pull's SQL must not use a cross join or a natural join, and it has 'cross join'.",
        ),
        (
            "select * from A.B.C a NATURAL JOIN D.E.F d",
            "The pull's SQL must not use a cross join or a natural join, and it has 'natural join'.",
        ),
        (
            "select * from A.B.C a, D.E.F d where a.id = d.id",
            "The pull's SQL must not put a comma between tables, as in 'A.B.C a, D.E.F d': join them with on or using.",
        ),
        (
            "select * from A.B.C a join D.E.F d on a.id = d.id, X.Y.Z x",
            (
                "The pull's SQL must not put a comma between tables, as in 'a.id = d.id, X.Y.Z x': "
                "join them with on or using."
            ),
        ),
        (
            "select * from A.B.C a join D.E.F d on a.id = d.id and a.y = 1, X.Y.Z x where a.id = x.id",
            "The pull's SQL must not put a comma between tables, as in 'a.y = 1, X.Y.Z x': join them with on or using.",
        ),
        (
            "select * from A.B.C a join D.E.F d using (id), X.Y.Z x",
            "The pull's SQL must not put a comma between tables, as in ', X.Y.Z x': join them with on or using.",
        ),
        (
            "select * from A.B.C a union all select * from D.E.F d, X.Y.Z x",
            "The pull's SQL must not put a comma between tables, as in 'D.E.F d, X.Y.Z x': join them with on or using.",
        ),
        (
            "select * from A.B.C a join D.E.F d",
            "The pull's SQL must give every join an on or a using, and its 'join D.E.F d' has none.",
        ),
        (
            "select * from A.B.C a left join D.E.F d where a.id = d.id",
            "The pull's SQL must give every join an on or a using, and its 'left join D.E.F d' has none.",
        ),
        (
            "select * from A.B.C a join D.E.F d on a.id = d.id join D.H.I g",
            "The pull's SQL must give every join an on or a using, and its 'join D.H.I g' has none.",
        ),
        (
            "select * from A.B.C where id in (select id from D.E.F d join D.H.I g)",
            "The pull's SQL must give every join an on or a using, and its 'join D.H.I g' has none.",
        ),
        (
            "with t as (select * from A.B.C a join D.E.F d) select * from t",
            "The pull's SQL must give every join an on or a using, and its 'join D.E.F d' has none.",
        ),
        (
            "select * from A.B.C a join",
            "The pull's SQL must give every join an on or a using, and its 'join' has none.",
        ),
    ],
)
def test_the_sql_rule_refuses_a_join_that_could_multiply_rows(sql, fault):
    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == fault


# --- the row limits: max_rows and limit_rows ----------------------------------------

SQL = "select *\nfrom AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW"


def test_without_limit_rows_the_sql_is_wrapped_as_a_subquery_with_a_limit_of_one_row_more_than_max_rows():
    assert limited_sql(SQL, max_rows=10_000, limit_rows=None) == (
        "select * from (\nselect *\nfrom AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW\n) limit 10001"
    )


def test_with_limit_rows_the_sql_is_wrapped_as_a_subquery_with_a_limit_of_limit_rows():
    assert limited_sql(SQL, max_rows=10_000, limit_rows=100) == (
        "select * from (\nselect *\nfrom AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW\n) limit 100"
    )


def test_the_wrapped_sql_ends_the_pulls_sql_on_its_own_line_so_a_closing_comment_does_not_hide_the_limit():
    wrapped = limited_sql(SQL + "  -- every row", max_rows=10, limit_rows=None)

    assert wrapped.endswith("-- every row\n) limit 11")


def test_a_result_of_max_rows_rows_passes():
    check_row_count(10_000, max_rows=10_000)
    check_row_count(0, max_rows=10_000)


def test_a_result_of_one_row_more_than_max_rows_stops_the_pull_with_one_line_giving_the_limit():
    with pytest.raises(ValueError) as stopped:
        check_row_count(10_001, max_rows=10_000)

    assert str(stopped.value) == (
        "The pull's SQL returned more than its max_rows, 10,000 rows, so the pull stopped and wrote nothing: "
        "narrow the SQL, or raise max_rows."
    )


def test_a_pull_prints_its_row_count_against_max_rows():
    assert row_count_line(4_978, max_rows=10_000, limit_rows=None) == (
        "The pull's SQL returned 4,978 rows, of its max_rows 10,000."
    )


def test_a_pull_with_limit_rows_prints_that_its_rows_are_a_subset_and_not_a_random_sample():
    assert row_count_line(100, max_rows=10_000, limit_rows=100) == (
        "The pull's SQL returned 100 rows, of its max_rows 10,000: a subset, by its limit_rows 100, "
        "of whichever rows Snowflake returned first, not a random sample."
    )


# --- the tables a pull's SQL reads ------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "tables"),
    [
        ("select * from A.B.C", ["A.B.C"]),
        ("select * from A.B.C as a where a.x = 1", ["A.B.C"]),
        ("select * from T", ["T"]),
        ("select * from B.C", ["B.C"]),
        ("with t as (select id from A.B.C) select * from t", ["A.B.C"]),
        ("WITH T AS (select id from A.B.C), u as (select * from t) select * from U", ["A.B.C"]),
        ("with t (id) as (select id from A.B.C) select * from t", ["A.B.C"]),
        ("select * from (with t as (select id from A.B.C) select * from t) d", ["A.B.C"]),
        ("select * from (select id from A.B.C) d", ["A.B.C"]),
        ("select * from A.B.C a join D.E.F d on a.id = d.id", ["A.B.C", "D.E.F"]),
        ("select * from A.B.C a join A.B.C b on a.id = b.parent", ["A.B.C"]),
        ("select * from A.B.C where exists (select 1 from D.E.F d where d.id = id)", ["A.B.C", "D.E.F"]),
        ("select extract(year from d), trim(both 'x' from s) from A.B.C", ["A.B.C"]),
        ("with t as (select id from A.B.C) select * from (select * from t) d", ["A.B.C"]),
    ],
)
def test_sql_tables_returns_each_table_read_after_from_and_join_once_leaving_out_the_sqls_own_with_names(sql, tables):
    assert sql_tables(sql) == tables


@pytest.mark.parametrize(
    ("sql", "tables"),
    [
        # Inside its own definition, a with name is not yet defined: T is a table.
        ("with T as (select * from T) select * from T", ["T"]),
        # A with name is defined for the with's later names and its select, not for its earlier names.
        ("with t as (select * from u), u as (select id from A.B.C) select * from t", ["u", "A.B.C"]),
        # A with inside a subquery defines its name for that subquery only.
        ("select * from (with t as (select id from A.B.C) select * from t) d join t on d.id = t.id", ["A.B.C", "t"]),
        (
            "select * from A.B.C where id in (with t as (select id from D.E.F) select id from t) union select * from t",
            [
                "A.B.C",
                "D.E.F",
                "t",
            ],
        ),
    ],
)
def test_sql_tables_keeps_a_with_name_read_where_its_with_does_not_define_it(sql, tables):
    assert sorted(sql_tables(sql)) == sorted(tables)


@pytest.mark.parametrize(
    ("sql", "read"),
    [
        ("select * from table(flatten(input => parse_json('[1]')))", "from table(flatten(input => parse_json('[1]')))"),
        ("select * from identifier('A.B.C')", "from identifier('A.B.C')"),
        ("select * from @A.B.STAGE", "from @"),
        ('select * from "A".B.C', 'from "A".B.C'),
        ("select * from A..C", "from A..C"),
        ("select * from (A.B.C)", "from (A.B.C)"),
        ("select * from", "from"),
    ],
)
def test_sql_tables_refuses_what_it_cannot_tell_is_a_table(sql, read):
    with pytest.raises(ValueError) as raised:
        sql_tables(sql)

    assert str(raised.value) == (
        f"The pull's SQL must name a table or a subquery after every from and join, and the rule cannot tell "
        f"that {read!r} is one."
    )


# --- the SQL rule: every table named in full, in an allowed database ---------------


@pytest.mark.parametrize(
    "sql",
    [
        "select * from A.B.C a join D.E.F d on a.id = d.id",
        "select * from a.b.c",
        "with t as (select id from A.B.C) select * from t",
        "select * from (select id from D.E.F) d",
        "select extract(year from signup_date) from A.B.C",
    ],
)
def test_the_sql_rule_passes_tables_named_in_full_in_the_source_database_or_the_data_science_database(sql):
    check_sql(sql, SOURCE, DATABASE)


@pytest.mark.parametrize(
    ("sql", "table"),
    [
        ("select * from CUSTOMER_CHURN_RAW", "CUSTOMER_CHURN_RAW"),
        ("select * from B.C", "B.C"),
        ("select * from A.B.C.D", "A.B.C.D"),
        ("select * from (select id from T) d", "T"),
        ("with t as (select id from u) select * from t", "u"),
        ("with T as (select * from T) select * from T", "T"),
        ("select * from (with t as (select id from A.B.C) select * from t) d join t on d.id = t.id", "t"),
        ("select * from A.B.C a join E.F d on a.id = d.id", "E.F"),
    ],
)
def test_the_sql_rule_refuses_a_bare_name_or_a_two_part_name_naming_the_table(sql, table):
    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == (
        f"The pull's SQL must name every table in full, as DATABASE.SCHEMA.TABLE, and it reads {table!r}."
    )


@pytest.mark.parametrize(
    ("sql", "table"),
    [
        ("select * from X.B.C", "X.B.C"),
        ("select * from A.B.C a join PRODUCTION.E.F p on a.id = p.id", "PRODUCTION.E.F"),
        ("select * from A.B.C where id in (select id from X.Y.Z)", "X.Y.Z"),
    ],
)
def test_the_sql_rule_refuses_a_table_in_a_third_database_naming_the_table(sql, table):
    with pytest.raises(ValueError) as raised:
        check_sql(sql, SOURCE, DATABASE)

    assert str(raised.value) == (
        "The pull's SQL must read only tables in the source database, A, or the data science database, D, "
        f"and it reads {table!r}."
    )


def test_the_sql_rule_refuses_what_it_cannot_tell_is_a_table():
    with pytest.raises(ValueError, match="^The pull's SQL must name a table or a subquery after every from and join"):
        check_sql("select * from table(flatten(input => parse_json('[1]')))", SOURCE, DATABASE)


@pytest.mark.parametrize(
    ("sql", "fault"),
    [
        (
            "select * from CUSTOMER_CHURN_RAW",
            (
                "pull.yaml: The pull's SQL must name every table in full, as DATABASE.SCHEMA.TABLE, and it reads "
                "'CUSTOMER_CHURN_RAW'."
            ),
        ),
        (
            "select * from PRODUCTION.PIPELINE.CUSTOMER_CHURN_RAW",
            (
                "pull.yaml: The pull's SQL must read only tables in the source database, SOURCE, or the data science "
                "database, AT_DS_TOOLKIT, and it reads 'PRODUCTION.PIPELINE.CUSTOMER_CHURN_RAW'."
            ),
        ),
    ],
)
def test_a_pull_that_reads_a_table_not_allowed_is_a_fault_of_the_project_naming_the_pulls_settings_file(
    tmp_path, sql, fault
):
    folder = project_copy(tmp_path)
    write_settings(folder / "project.yaml", read_settings(folder / "project.yaml") | {"source_database": "SOURCE"})
    (folder / "pull.sql").write_text(sql, encoding="utf-8")

    assert project_faults(folder) == [fault]


def test_a_pull_reading_its_table_from_the_source_database_passes(tmp_path):
    folder = project_copy(tmp_path)
    write_settings(folder / "project.yaml", read_settings(folder / "project.yaml") | {"source_database": "SOURCE"})
    (folder / "pull.sql").write_text("select * from SOURCE.SALES.CUSTOMERS", encoding="utf-8")

    assert project_faults(folder) == []


# --- the approval prompt's lines: what a job reads, writes and registers ------------

# The demo project's settings, and the role the submit command found.
PROJECT = read_settings(DEMO_PROJECT / "project.yaml")
ROLE = "AT_DS_TOOLKIT_ROLE"


def test_the_lines_of_a_pull_name_the_role_the_tables_its_sql_reads_and_the_new_table_it_writes():
    assert approval_lines(DEMO_PROJECT, PROJECT, "pull", ["pull.yaml"], ROLE, {}) == [
        "The job runs as the role AT_DS_TOOLKIT_ROLE.",
        "It runs with keep_rows: tables.",
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.",
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a new table.",
        "The tables that remain after the job: AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a transient table.",
    ]


@pytest.mark.parametrize(
    ("stage", "settings_paths", "lines"),
    [
        (
            "features",
            ["features.yaml"],
            [
                "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN.",
                "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, a new table.",
                (
                    "The tables that remain after the job: AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, "
                    "a transient table."
                ),
            ],
        ),
        (
            "experiment",
            ["experiments/drop_income.yaml"],
            ["It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.", "It writes no table."],
        ),
        (
            "experiment",
            ["experiments"],
            ["It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.", "It writes no table."],
        ),
        (
            "end_to_end",
            ["pull.yaml", "features.yaml", "experiments/base.yaml"],
            [
                "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.",
                "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN.",
                "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.",
                "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a new table.",
                "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, a new table.",
                (
                    "The tables that remain after the job: AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN and "
                    "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, transient tables."
                ),
            ],
        ),
    ],
)
def test_the_lines_of_each_stage_name_the_tables_its_settings_read_and_write(stage, settings_paths, lines):
    assert approval_lines(DEMO_PROJECT, PROJECT, stage, settings_paths, ROLE, {}) == [
        "The job runs as the role AT_DS_TOOLKIT_ROLE.",
        "It runs with keep_rows: tables.",
        *lines,
    ]


def test_under_keep_rows_temporary_tables_the_lines_say_each_table_is_temporary_and_none_remains():
    temporary = PROJECT | {"keep_rows": "temporary_tables"}

    lines = approval_lines(
        DEMO_PROJECT, temporary, "end_to_end", ["pull.yaml", "features.yaml", "experiments/base.yaml"], ROLE, {}
    )

    assert lines[1] == "It runs with keep_rows: temporary_tables."
    assert lines[-3:] == [
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a temporary table.",
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, a temporary table.",
        "No table remains after the job: Snowflake removes its temporary tables when the job's session ends.",
    ]


def test_under_keep_rows_none_the_lines_say_the_job_reads_only_its_source_writes_no_table_and_none_remains():
    in_memory = PROJECT | {"keep_rows": "none"}

    lines = approval_lines(
        DEMO_PROJECT, in_memory, "end_to_end", ["pull.yaml", "features.yaml", "experiments/base.yaml"], ROLE, {}
    )

    assert lines == [
        "The job runs as the role AT_DS_TOOLKIT_ROLE.",
        "It runs with keep_rows: none.",
        "It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.",
        "It writes no table.",
        "No table remains after the job: under keep_rows: none the rows pass from stage to stage in the job's memory.",
    ]


def test_under_keep_rows_none_a_job_writes_no_table_so_no_table_is_decided():
    in_memory = PROJECT | {"keep_rows": "none"}

    assert table_writes(DEMO_PROJECT, in_memory, "end_to_end", ["pull.yaml", "features.yaml", "base.yaml"], None) == []


def test_the_lines_say_which_table_will_be_replaced_with_when_it_was_written_and_its_rows():
    replaced = {
        "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1": {"written": "2026-12-01T09:30:00+00:00", "rows": 4985}
    }

    lines = approval_lines(
        DEMO_PROJECT, PROJECT, "end_to_end", ["pull.yaml", "features.yaml", "experiments/base.yaml"], ROLE, replaced
    )

    assert lines[-3:-1] == [
        "It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a new table.",
        (
            "It replaces AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, a table that exists: "
            "written 2026-12-01T09:30:00+00:00, 4,985 rows."
        ),
    ]


def test_each_table_written_comes_with_its_stamp_and_its_overwrite_for_the_write_decision():
    assert table_writes(DEMO_PROJECT, PROJECT, "end_to_end", ["pull.yaml", "features.yaml", "base.yaml"], "abc123") == [
        {
            "table": "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN",
            "stamp": table_stamp("CUSTOMER_CHURN", "pull", "pull.yaml", "abc123"),
            "overwrite": False,
            "table_type": "transient",
        },
        {
            "table": "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1",
            "stamp": table_stamp("CUSTOMER_CHURN", "features", "features.yaml", "abc123"),
            "overwrite": False,
            "table_type": "transient",
        },
    ]


def test_with_limit_rows_the_stamps_of_an_end_to_end_runs_two_tables_record_it_as_the_job_will(tmp_path):
    folder = project_copy(tmp_path)
    write_settings(folder / "pull.yaml", read_settings(folder / "pull.yaml") | {"limit_rows": 100})

    writes = table_writes(folder, PROJECT, "end_to_end", ["pull.yaml", "features.yaml", "base.yaml"], "abc123")

    assert [write["stamp"] for write in writes] == [
        table_stamp("CUSTOMER_CHURN", "pull", "pull.yaml", "abc123", limit_rows=100),
        table_stamp("CUSTOMER_CHURN", "features", "features.yaml", "abc123", limit_rows=100),
    ]
    assert "limit_rows" not in table_writes(folder, PROJECT, "features", ["features.yaml"], "abc123")[0]["stamp"]


def test_the_lines_of_the_register_stage_name_the_run_it_reads_no_table_and_the_model_it_registers():
    lines = approval_lines(DEMO_PROJECT, PROJECT, "register", ["register.yaml"], ROLE, {})

    assert lines == [
        "The job runs as the role AT_DS_TOOLKIT_ROLE.",
        "It runs with keep_rows: tables.",
        "It reads the run TUNED_20261216_185125 of the Snowflake experiment CUSTOMER_CHURN, and no table.",
        "It writes no table.",
        "It registers the model CUSTOMER_CHURN, version V1, from the run TUNED_20261216_185125.",
    ]


@pytest.mark.parametrize(
    ("stage", "settings_paths", "name"),
    [
        ("pull", ["pull.yaml"], "CUSTOMER_CHURN"),
        ("features", ["features.yaml"], "CUSTOMER_CHURN_FEATURES_V1"),
        ("end_to_end", ["pull.yaml", "features.yaml", "experiments/base.yaml"], "CUSTOMER_CHURN"),
        ("register", ["register.yaml"], "CUSTOMER_CHURN"),
        ("experiment", ["experiments/base.yaml"], None),
        ("experiment", ["experiments"], None),
    ],
)
def test_the_name_to_type_is_the_first_kept_table_written_or_the_models_and_none_for_an_experiment(
    stage, settings_paths, name
):
    assert approval_name(DEMO_PROJECT, PROJECT, stage, settings_paths) == name


@pytest.mark.parametrize(
    ("stage", "settings_paths", "name"),
    [
        ("end_to_end", ["pull.yaml", "features.yaml", "experiments/base.yaml"], None),
        ("register", ["register.yaml"], "CUSTOMER_CHURN"),
    ],
)
@pytest.mark.parametrize("keep_rows", ["temporary_tables", "none"])
def test_under_keep_rows_temporary_tables_or_none_only_the_register_stage_asks_for_a_name(
    stage, settings_paths, name, keep_rows
):
    assert approval_name(DEMO_PROJECT, PROJECT | {"keep_rows": keep_rows}, stage, settings_paths) == name


@pytest.mark.parametrize("keep_rows", ["temporary_tables", "none"])
@pytest.mark.parametrize("stage", ["pull", "features", "experiment"])
def test_under_keep_rows_temporary_tables_or_none_a_stage_alone_is_refused_with_one_line(stage, keep_rows):
    with pytest.raises(ValueError) as refused:
        check_stage_allowed(keep_rows, stage)

    assert str(refused.value) == (
        f"Under keep_rows: {keep_rows} no table outlives the job, so the {stage} stage cannot run alone: "
        "submit an end-to-end run."
    )


@pytest.mark.parametrize(
    ("keep_rows", "stage"),
    [(keep_rows, stage) for keep_rows in ["temporary_tables", "none"] for stage in ["end_to_end", "register"]]
    + [("tables", stage) for stage in ["pull", "features", "experiment", "end_to_end", "register"]],
)
def test_keep_rows_tables_allows_every_stage_and_the_others_an_end_to_end_run_and_the_register_stage(keep_rows, stage):
    check_stage_allowed(keep_rows, stage)


def test_the_name_to_type_for_the_register_stage_is_the_models_not_the_runs(tmp_path):
    folder = project_copy(tmp_path)
    write_settings(
        folder / "register.yaml", {"run": "BASE_20261216_120000", "model_name": "CHURN", "version_name": "V2"}
    )

    assert approval_name(folder, PROJECT, "register", ["register.yaml"]) == "CHURN"
