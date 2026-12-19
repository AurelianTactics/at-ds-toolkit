"""The plain rules of running a stage as a Snowflake job, shared by the job entry and the submit command.

The job entry, scripts/job_entry.py, and the submit command,
scripts/submit_job.py, both take a stage and its settings files, and both
run every job rule on the project folder before anything else
(``check_project``), as the check_project command, scripts/check_project.py,
does by itself. The table stamp is made and read here too, and whether a
table may be written is decided from it (``write_decision``), which the
Snowflake module's ``write_table`` applies before every write. The job
entry also checks an end-to-end run's three settings files before its pull
runs, and holds a pull to its ``max_rows`` and ``limit_rows``
(``limited_sql``, ``check_row_count``, ``row_count_line``). The submit
command's approval prompt is built here too: the lines that say what a job reads and writes (``approval_lines``) and the name the
user types to approve it (``approval_name``). The check_grants command,
scripts/check_grants.py, reads a role's grants against what a project
needs (``project_needs``, ``grant_lines``). Nothing here imports Snowflake, so CI tests it with no connection
(docs/pipeline/jobs.md).
"""

import ast
import json
import re
from datetime import datetime
from pathlib import Path, PurePosixPath

import sqlparse
from sqlparse import tokens
from sqlparse.sql import Comment, Function, Identifier, IdentifierList, Parenthesis, Token, TokenList, Where

from .batch import find_settings_files
from .settings import (
    PROJECT_SETTINGS_FILE,
    check_features_settings,
    check_pull_settings,
    check_register_settings,
    read_project_settings,
    read_settings,
    resolve_experiment_settings,
)

# The stages a job runs. An end-to-end run is the pull, the features stage and an experiment, in one job. The register
# stage is always a job of its own, never part of an end-to-end run or a batch.
STAGES = ["pull", "features", "experiment", "end_to_end", "register"]
# The folder of the job's directory that holds the project folder, beside the job entry.
PROJECT_DIR = "project"
# The project's one Python file, in the project folder, which the pull and the features stage look their functions up in.
FUNCTIONS_FILE = "functions.py"
# The endings of a settings file's name, in any case: every file of the project folder that has one is checked.
SETTINGS_SUFFIXES = [".yaml", ".yml"]
# The only packages a project's functions.py may import, by import or by from, anywhere in the file.
ALLOWED_IMPORTS = ["pandas", "numpy", "re", "math", "datetime"]
# The names a project's functions.py may not use, called or not: they write a file, run hidden code, print a value into
# the log, or reach another name by its text. Any name or attribute that starts and ends with __ is refused too.
REFUSED_NAMES = [
    "open", "eval", "exec", "__import__", "print",
    "getattr", "setattr", "globals", "locals", "vars", "compile", "__builtins__",
]  # fmt: skip

# The SQL rule: a pull's SQL is one statement, with no semicolon, whose first word is one of these.
SQL_FIRST_WORDS = ["select", "with"]
# The SQL rule: words that could change something, refused outside comments and single-quoted text, in any case.
REFUSED_SQL_WORDS = [
    "insert", "update", "delete", "merge", "drop", "create", "alter", "truncate", "grant", "revoke", "call",
    "execute", "copy", "put", "get", "remove", "use", "set", "begin", "commit", "undrop", "into",
]  # fmt: skip
# The SQL rule: a system function, a sequence's next value and $$ text, refused outside comments and single-quoted text.
REFUSED_SQL_TEXTS = ["system$", ".nextval", "$$"]
# The SQL rule: the joins refused, as they pair every row with every row, and the words of which every other join
# must have one.
REFUSED_JOINS = ["cross join", "natural join"]
JOIN_CONDITIONS = ["on", "using"]
# The SQL rule: the words that end a from clause. Between a from and the first of them, or a where, a comma outside
# parentheses is refused: it would put a table beside another with no on or using.
FROM_CLAUSE_ENDS = [
    "where", "group by", "having", "qualify", "order by", "limit", "offset", "fetch",
    "union", "union all", "except", "intersect", "minus",
]  # fmt: skip
# The SQL rule: each part of a table's name in a pull's SQL, between its dots, is a plain name: a letter or an
# underscore, then letters, digits, underscores and dollar signs. A quoted part is refused.
PLAIN_SQL_NAME = r"[A-Za-z_][A-Za-z0-9_$]*"

# The table stamp: the keys of the one line of JSON the pipeline leaves as the comment of each table it writes, and
# the three of them that must match for a table to be replaced.
STAMP_KEYS = ["project", "stage", "settings_file", "git_commit", "written"]
STAMP_OWNER = ["project", "stage", "settings_file"]

# The table type the pull's and the features stage's tables are written as under each value of keep_rows, as
# write_pandas takes it: a kept table is transient, and under temporary_tables a table is temporary, gone when the
# job's session ends (ADR 0009).
TABLE_TYPES = {"tables": "transient", "temporary_tables": "temporary"}
# The stages a job may run when keep_rows is not tables, so that no table outlives the job: an end-to-end run, and the
# register stage, which reads a run and no table.
STAGES_WITHOUT_KEPT_TABLES = ["end_to_end", "register"]
# The approval prompt's last line under keep_rows: none, which writes no table at all.
NO_TABLE_IN_MEMORY = (
    "No table remains after the job: under keep_rows: none the rows pass from stage to stage in the job's memory."
)


def settings_count_fault(stage: str, more_settings: list[str]) -> str | None:
    """Return the one line that says ``stage`` was given the wrong number of settings files, or None when it was not.

    An end-to-end run takes three settings files, the pull's, the features
    stage's and the experiment's: one, then the two ``more_settings``. Any
    other stage takes one, with no ``more_settings``.
    """
    if stage == "end_to_end" and len(more_settings) != 2:
        return "the end_to_end stage takes three settings files: the pull's, the features' and the experiment's"
    if stage != "end_to_end" and more_settings:
        return f"the {stage} stage takes one settings file"
    return None


def skip_finished_fault(stage: str, skip_finished: bool) -> str | None:
    """Return the one line that says ``--skip-finished`` was given to a stage that skips nothing, or None when it was
    not.

    Only the experiment stage, given a folder, skips a settings file. An
    end-to-end run, a try among them, always pulls, and so runs every
    experiment of its folder on the rows it pulled.
    """
    if not skip_finished or stage == "experiment":
        return None
    line = "--skip-finished is for the experiment stage, given a folder of settings files"
    if stage == "end_to_end":
        line += ": an end-to-end run always pulls, and runs every experiment of its folder"
    return line


def table_stamp(
    project: str, stage: str, settings_file: str, git_commit: str | None, limit_rows: int | None = None
) -> dict:
    """Return the table stamp a stage gives the table it writes: its ``project``, ``stage``, ``settings_file`` and
    ``git_commit``, and ``limit_rows`` when the table is a subset.

    ``project`` is the project's Snowflake experiment's name, and
    ``settings_file`` the settings file's path in the project folder,
    written with ``/``, so ``./pull.yaml`` is ``pull.yaml``. ``limit_rows``
    is the pull's setting when it took a subset; a stamp with no
    ``limit_rows`` is not a subset. The time written is added when the
    table is written (``stamp_text``).
    """
    stamp = {
        "project": project,
        "stage": stage,
        "settings_file": PurePosixPath(settings_file.replace("\\", "/")).as_posix(),
        "git_commit": git_commit,
    }
    if limit_rows is not None:
        stamp["limit_rows"] = limit_rows
    return stamp


def stamp_text(stamp: dict, written: datetime) -> str:
    """Return the table stamp as the table's comment holds it: one line of JSON, with ``written``, the time written.

    The time is in ISO 8601, to the second, such as
    ``2026-12-18T14:05:09+00:00``.
    """
    return json.dumps(stamp | {"written": written.isoformat(timespec="seconds")})


def read_stamp(comment: str | None) -> dict | None:
    """Return the table stamp a table's comment holds, as a dict, or None when the comment is not a table stamp.

    A comment is a table stamp when it is JSON with every key of
    ``STAMP_KEYS``. A table with no comment, or another comment, such as
    one written by hand, has no stamp.
    """
    try:
        stamp = json.loads(comment or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(stamp, dict) or any(key not in stamp for key in STAMP_KEYS):
        return None
    return stamp


def table_type_for(keep_rows: str) -> str:
    """Return the table type the pull's and the features stage's tables are written as under ``keep_rows``:
    ``transient`` under ``tables``, ``temporary`` under ``temporary_tables`` (``TABLE_TYPES``)."""
    return TABLE_TYPES[keep_rows]


def writes_tables(keep_rows: str) -> bool:
    """Return whether the pull and the features stage write their tables under ``keep_rows``: true under ``tables``
    and ``temporary_tables`` (``TABLE_TYPES``), false under ``none``, which passes the rows on in the job's memory."""
    return keep_rows in TABLE_TYPES


def keeps_tables(keep_rows: str) -> bool:
    """Return whether the tables the job writes are kept tables, which outlive the job, under ``keep_rows``: true
    only under ``tables``."""
    return keep_rows == "tables"


def check_stage_allowed(keep_rows: str, stage: str) -> None:
    """Raise a ValueError, one line that says to submit an end-to-end run, when ``keep_rows`` does not allow ``stage``.

    Under ``tables`` every stage is allowed. Under any other value no table
    outlives the job, so a pull, a features stage, an experiment or an
    experiment batch alone would write a table no later job can read, or
    look for one that is gone: only an end-to-end run and the register
    stage are allowed (``STAGES_WITHOUT_KEPT_TABLES``). The submit command
    calls it before it connects, and the job entry again.
    """
    if not keeps_tables(keep_rows) and stage not in STAGES_WITHOUT_KEPT_TABLES:
        raise ValueError(
            f"Under keep_rows: {keep_rows} no table outlives the job, so the {stage} stage cannot run alone: "
            "submit an end-to-end run."
        )


def write_decision(
    table: str, exists: bool, existing_stamp: dict | None, stamp: dict, overwrite: bool, table_type: str
) -> str:
    """Decide whether a stage may write the table ``table``: return ``write`` or ``replace``, or raise a ValueError.

    ``exists`` says whether the table exists, ``existing_stamp`` is the
    table stamp it carries, None when it has none (``read_stamp``),
    ``stamp`` the stamp the stage would give it (``table_stamp``),
    ``overwrite`` the stage's setting, and ``table_type`` the type it would
    be written as (``table_type_for``). A temporary table is written only when
    no table of its name exists: one that exists, kept or not, would be
    hidden behind it for the job's session, so it raises, whatever its
    stamp and ``overwrite``. A table that does not exist is
    written. One that exists is replaced only when its stamp names the same
    project, stage and settings file (``STAMP_OWNER``) and ``overwrite`` is
    true, whatever its git commit and time. Otherwise the ValueError is one
    line naming the table and the reason: it has no stamp, so the pipeline
    did not write it; its stamp names another settings file; or
    ``overwrite`` is not true.
    """
    if not exists:
        return "write"
    if table_type == "temporary":
        raise ValueError(
            f"The table {table} already exists, and under keep_rows: temporary_tables a temporary table of "
            "that name would hide it for the job's session: give the table a new name."
        )
    if existing_stamp is None:
        raise ValueError(
            f"The table {table} has no table stamp, so the pipeline did not write it, and it is never replaced: "
            "give the table a new name."
        )
    if any(existing_stamp[key] != stamp[key] for key in STAMP_OWNER):
        stage, settings_file = existing_stamp["stage"], existing_stamp["settings_file"]
        raise ValueError(
            f"The table {table} was written by the {stage} settings file {settings_file} "
            f"of the project {existing_stamp['project']}: only the settings file its table stamp names may replace it, "
            "so give the table a new name."
        )
    if not overwrite:
        raise ValueError(
            f"The table {table} already exists: give the table a new name, or set overwrite: true to replace it."
        )
    return "replace"


def project_faults(project_folder: str | Path) -> list[str]:
    """Run every job rule on the project folder and return the faults found, one line each; an empty list when none.

    The project settings, ``project.yaml``, are checked
    (``read_project_settings``), and so is every other settings file the
    folder holds, in its subfolders too (``check_settings_file``). Hidden
    files and folders and Python's caches are left out, as the submit
    command leaves them out of a job. Each line starts with the file at
    fault, by its path in the project folder, then the first line of the
    fault, such as ``project.yaml: Missing project setting 'schema'.``. A
    settings file with several faults gives only its first. The project's
    ``functions.py``, when it has one, is checked last, and gives every
    fault it has, one line each (``functions_faults``).
    """
    folder = Path(project_folder)
    faults = []
    project = None
    try:
        project = read_project_settings(folder)
    # Any error of a check is a fault of the project, given as its first line.
    except Exception as error:  # noqa: BLE001
        faults.append(fault_line(folder, folder / PROJECT_SETTINGS_FILE, error))
    for path in settings_files(folder):
        try:
            check_settings_file(folder, path, project)
        except Exception as error:  # noqa: BLE001
            faults.append(fault_line(folder, path, error))
    functions = folder / FUNCTIONS_FILE
    if functions.exists():
        faults += [f"{FUNCTIONS_FILE}: {fault}" for fault in functions_faults(functions.read_text(encoding="utf-8"))]
    return faults


def fault_line(project_folder: Path, path: Path, error: Exception) -> str:
    """Return the one line of a fault of a file of the project folder: its path in the folder, then the error's first
    line, or the error's type when it has no text."""
    message = str(error).splitlines()[0] if str(error) else type(error).__name__
    return f"{path.relative_to(project_folder).as_posix()}: {message}"


def check_project(project_folder: str | Path) -> None:
    """Raise a ValueError listing every fault of the project folder (``project_faults``), one per line, when there is one.

    The submit command calls it before it connects, and the job entry
    before it reads or writes, always: no setting or flag skips it.
    """
    faults = project_faults(project_folder)
    if faults:
        raise ValueError(f"The project folder {project_folder} breaks a job rule:\n" + "\n".join(faults))


def settings_files(project_folder: Path) -> list[Path]:
    """Return every settings file of the project folder and its subfolders but ``project.yaml``, in name order.

    A settings file is one whose name ends with a suffix of
    ``SETTINGS_SUFFIXES``, ``.yaml`` or ``.yml``, in any case. Hidden files
    and folders, such as ``.git``, and Python's caches are left out.
    """
    found = []
    for path in sorted(project_folder.rglob("*")):
        parts = path.relative_to(project_folder).parts
        if any(part.startswith(".") or part == "__pycache__" for part in parts):
            continue
        if path.is_file() and path.suffix.lower() in SETTINGS_SUFFIXES and parts != (PROJECT_SETTINGS_FILE,):
            found.append(path)
    return found


def check_settings_file(project_folder: Path, path: Path, project: dict | None) -> None:
    """Check one settings file of the project folder, but ``project.yaml``, as its stage checks it; raise an error at
    its first fault.

    A settings file is told by the one setting only its stage has: a
    pull's has ``sql``, the features stage's ``feature_functions`` and the
    register stage's ``model_name``. Any other is an experiment's, and is
    resolved over its base file (``resolve_experiment_settings``). A pull's
    ``sql`` must also name a file in the project folder
    (``check_sql_in_project``), whose SQL passes the SQL rule
    (``check_sql``) with the project's ``source_database`` and
    ``database``. ``project`` is the project settings, or None when
    ``project.yaml`` has a fault of its own: then the pull's SQL is not
    checked, as the SQL rule needs the project's two databases.
    """
    settings = read_settings(path)
    if "sql" in settings:
        check_pull_settings(settings)
        check_sql_in_project(project_folder, settings["sql"])
        if project is not None:
            sql = (project_folder / settings["sql"]).read_text(encoding="utf-8")
            check_sql(sql, project["source_database"], project["database"])
    elif "feature_functions" in settings:
        check_features_settings(settings)
    elif "model_name" in settings:
        check_register_settings(settings)
    else:
        resolve_experiment_settings(path)


def functions_faults(source: str) -> list[str]:
    """Return the faults of a project's ``functions.py``, given as its text, one line each, in line order; [] when none.

    The file is read with Python's ``ast`` and never imported, and checked
    twice: its imports (``import_faults``) and the names it uses
    (``name_faults``). Each line starts with the line number of the fault,
    such as ``line 3: import of 'os' is refused: ...``. A file that is not
    Python gives one line, where it stops being Python.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"line {error.lineno}: {error.msg}"]
    faults = import_faults(tree) + name_faults(tree)
    return [f"line {line}: {message}" for line, message in sorted(faults)]


def import_faults(tree: ast.Module) -> list[tuple[int, str]]:
    """Return each import of a project's ``functions.py`` that names no package of ``ALLOWED_IMPORTS``, as its line
    number and the fault, in any order.

    Every ``import`` and ``from`` is checked, wherever it is written,
    inside a function too.
    """
    allowed = ", ".join(ALLOWED_IMPORTS[:-1]) + " and " + ALLOWED_IMPORTS[-1]
    faults = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        # A relative import, from . or from .name, names no package of the list, so it is refused.
        elif isinstance(node, ast.ImportFrom):
            names = ["." * node.level + (node.module or "")]
        else:
            names = []
        for name in names:
            if name.split(".")[0] not in ALLOWED_IMPORTS:
                message = f"import of {name!r} is refused: a project's functions may import only {allowed}."
                faults.append((node.lineno, message))
    return faults


def name_faults(tree: ast.Module) -> list[tuple[int, str]]:
    """Return each use of a refused name in a project's ``functions.py``, as its line number and the fault, in any
    order.

    A name of ``REFUSED_NAMES`` is refused wherever it is used, not only
    called, so ``write = open`` is refused too; so is any name or attribute
    that starts and ends with ``__``, such as ``__builtins__`` or
    ``df.__class__``. A method of the same name as a refused name, such as
    ``df.eval`` or ``df.compile``, is not refused.
    """
    refused = ", ".join(REFUSED_NAMES[:-1]) + " or " + REFUSED_NAMES[-1]
    rule = f"a project's functions may not use {refused}, nor any name or attribute that starts and ends with __."
    faults = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.id in REFUSED_NAMES or is_dunder(node.id)):
            faults.append((node.lineno, f"the name {node.id!r} is refused: {rule}"))
        if isinstance(node, ast.Attribute) and is_dunder(node.attr):
            faults.append((node.lineno, f"the attribute {node.attr!r} is refused: {rule}"))
    return faults


def is_dunder(name: str) -> bool:
    """Return whether the name starts and ends with ``__``, as ``__class__`` does."""
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def check_sql_in_project(project_folder: Path, sql: str) -> None:
    """Raise a ValueError naming the ``sql`` setting when the file it names is outside the project folder.

    ``sql`` is resolved against the project folder, so a name that leaves
    it by ``..``, or an absolute path elsewhere, is refused: a pull runs
    only SQL that belongs to its project.
    """
    if not (project_folder / sql).resolve().is_relative_to(project_folder.resolve()):
        raise ValueError(f"Setting 'sql' must name a file in the project folder {project_folder}, not {sql!r}.")


def limited_sql(sql: str, max_rows: int, limit_rows: int | None) -> str:
    """Return the pull's SQL wrapped as a subquery with a limit, the SQL the job runs.

    The limit is ``max_rows + 1`` when ``limit_rows`` is None, so that a
    result of more than ``max_rows`` rows shows by its extra row
    (``check_row_count``), and ``limit_rows`` when it is given. ``sql``
    ends on its own line, so a ``--`` comment on its last line does not
    hide the limit. The SQL rule is applied to ``sql`` as written, before
    it is wrapped (``check_sql``).
    """
    limit = max_rows + 1 if limit_rows is None else limit_rows
    return f"select * from (\n{sql}\n) limit {limit}"


def check_row_count(rows: int, max_rows: int) -> None:
    """Raise a ValueError, one line giving the limit, when the pull's SQL returned more than ``max_rows`` rows.

    ``rows`` is the number of rows the wrapped SQL returned
    (``limited_sql``), so at most ``max_rows + 1``. The pull stops, and
    does not cut the rows: it is never trained on an arbitrary part of what
    the SQL returns.
    """
    if rows > max_rows:
        raise ValueError(
            f"The pull's SQL returned more than its max_rows, {max_rows:,} rows, so the pull stopped and wrote "
            "nothing: narrow the SQL, or raise max_rows."
        )


def row_count_line(rows: int, max_rows: int, limit_rows: int | None) -> str:
    """Return the line every pull prints: the rows its SQL returned against ``max_rows``, and, when ``limit_rows``
    is given, that the rows are a subset of whichever rows Snowflake returned first, not a random sample."""
    line = f"The pull's SQL returned {rows:,} rows, of its max_rows {max_rows:,}"
    if limit_rows is None:
        return line + "."
    return (
        line + f": a subset, by its limit_rows {limit_rows:,}, of whichever rows Snowflake returned first, "
        "not a random sample."
    )


def check_sql(sql: str, source_database: str, database: str) -> None:
    """Raise a ValueError when the pull's SQL breaks the SQL rule, one line naming the rule and the word at fault.

    The SQL rule is a list of what is allowed, read with sqlparse, and
    each part is a function of its own, run in this order:

    - no ``#``, which sqlparse may read as a comment and Snowflake does not
      (``check_no_hash``);
    - one statement, with no semicolon, whose first word is ``select`` or
      ``with`` (``check_one_select``);
    - none of the refused texts, ``system$``, ``.nextval`` and ``$$``
      (``check_refused_texts``), and none of the refused words
      (``check_refused_words``), in any case, each looked for outside
      comments and single-quoted text: a double-quoted name is code;
    - no comma between tables (``check_no_comma_between_tables``), and
      every join with an ``on`` or a ``using`` (``check_from_or_join``);
    - every table it reads named in full, in the project's
      ``source_database`` or its ``database``, the data science database
      (``check_tables``).

    It is a job rule, not the barrier: it refuses some harmless SQL, such
    as a column named ``set``, and it cannot see a side effect inside a
    function a select calls (ADR 0008).
    """
    check_no_hash(sql)
    code = sql_code_tokens(sql)
    check_one_select(code)
    check_refused_texts(code)
    check_refused_words(code)
    check_no_comma_between_tables(sql)
    for keyword, *after in from_and_join_clauses(sql):
        check_from_or_join(keyword, after)
    check_tables(sql, source_database, database)


def check_one_select(code: list[Token]) -> None:
    """Raise a ValueError, one line, unless the SQL's code tokens (``sql_code_tokens``) are one statement, with no
    semicolon, whose first word is ``select`` or ``with`` (``SQL_FIRST_WORDS``)."""
    if not code:
        raise ValueError("The pull's SQL is empty: it must be one select.")
    if any(token.match(tokens.Punctuation, ";") for token in code):
        raise ValueError("The pull's SQL must be one statement with no semicolon, and it has ';'.")
    first_word = code[0].value.lower()
    if first_word not in SQL_FIRST_WORDS:
        raise ValueError(f"The pull's SQL must start with select or with, not {first_word!r}.")


def check_no_hash(sql: str) -> None:
    """Raise a ValueError, one line, when the SQL holds a ``#`` outside single-quoted text and ``--`` and ``/* */``
    comments.

    sqlparse reads ``#`` to the end of the line as a comment, so it would
    look for no word there; Snowflake reads it as code. Snowflake's own
    ``//`` comment is read by sqlparse as code, so the words after it are
    checked, which refuses more, never less.
    """
    for statement in sqlparse.parse(sql):
        for token in statement.flatten():
            other_comment = token.ttype in tokens.Comment and not token.value.startswith("#")
            if "#" in token.value and not (token.ttype in tokens.String.Single or other_comment):
                raise ValueError("The pull's SQL must not use #: Snowflake does not read it as a comment.")


def code_outside_single_quotes(code: list[Token]) -> list[Token]:
    """Return the SQL's code tokens but single-quoted text, the only text that may hold a refused word or text.

    A double-quoted name, as ``"SYSTEM$X"`` or ``seq."NEXTVAL"``, is kept,
    as Snowflake reads it as a name, so as code.
    """
    return [token for token in code if token.ttype not in tokens.String.Single]


def check_refused_texts(code: list[Token]) -> None:
    """Raise a ValueError, one line, when the SQL's code holds a text of ``REFUSED_SQL_TEXTS``, in any case.

    The code outside single-quoted text (``code_outside_single_quotes``)
    is joined with no space and no double quote, so ``seq . nextval`` and
    ``seq."NEXTVAL"`` are both ``seq.nextval``.
    """
    text = "".join(token.value.lower() for token in code_outside_single_quotes(code)).replace('"', "")
    for refused in REFUSED_SQL_TEXTS:
        if refused in text:
            raise ValueError(
                f"The pull's SQL must not use {refused!r}, outside comments and single-quoted text: "
                "no system function, no sequence and no $$ text."
            )


def check_refused_words(code: list[Token]) -> None:
    """Raise a ValueError, one line, naming the first word of ``REFUSED_SQL_WORDS`` the SQL's code holds, in any
    case, outside single-quoted text (``code_outside_single_quotes``); a double-quoted name's words are code too."""
    for token in code_outside_single_quotes(code):
        for word in token.value.lower().replace('"', " ").split():
            if word in REFUSED_SQL_WORDS:
                raise ValueError(
                    f"The pull's SQL must not use the word {word!r}, outside comments and single-quoted text: "
                    "it could change something."
                )


def check_tables(sql: str, source_database: str, database: str) -> None:
    """Raise a ValueError, one line naming the table, unless every table the SQL reads (``sql_tables``) is named in
    full, as ``DATABASE.SCHEMA.TABLE``, in ``source_database`` or ``database``."""
    for table in sql_tables(sql):
        parts = table.split(".")
        if len(parts) != 3:
            raise ValueError(
                f"The pull's SQL must name every table in full, as DATABASE.SCHEMA.TABLE, and it reads {table!r}."
            )
        # An unquoted name is read by Snowflake in upper case, as the project settings write a database.
        if parts[0].upper() not in [source_database, database]:
            raise ValueError(
                f"The pull's SQL must read only tables in the source database, {source_database}, or the data science "
                f"database, {database}, and it reads {table!r}."
            )


def sql_words(token: Token) -> str:
    """Return the token's text in lower case, with one space between its words: ``LEFT  OUTER JOIN`` is
    ``left outer join``."""
    return " ".join(token.value.lower().split())


def check_from_or_join(keyword: Token, after: list[Token]) -> None:
    """Raise a ValueError, one line, when a from or a join of the pull's SQL could multiply its rows.

    ``keyword`` is the from or join keyword, and ``after`` the one or two
    tokens after it (``from_and_join_clauses``). Refused: a cross join or a
    natural join (``REFUSED_JOINS``), and a join with no ``on`` or
    ``using`` (``JOIN_CONDITIONS``) after what it joins.
    """
    words = sql_words(keyword)
    if words in REFUSED_JOINS:
        raise ValueError(f"The pull's SQL must not use a cross join or a natural join, and it has {words!r}.")
    if words != "from" and not (len(after) == 2 and after[1].match(tokens.Keyword, JOIN_CONDITIONS)):
        join = " ".join([words, *(str(token) for token in after[:1])])
        raise ValueError(f"The pull's SQL must give every join an on or a using, and its {join!r} has none.")


def check_no_comma_between_tables(sql: str) -> None:
    """Raise a ValueError, one line, when a from clause of the pull's SQL holds a comma outside parentheses.

    A from clause runs from its from to its where, or to the first word of
    ``FROM_CLAUSE_ENDS``, with its joins and their ``on`` or ``using``
    (``from_clause_tokens``). A comma there, after the from, after an
    ``on``'s condition or after a ``using``, puts a table beside another
    with no ``on`` or ``using``. A comma inside parentheses, as in
    ``f(a, b)`` or ``using (a, b)``, does not. The line quotes the clause
    from the part that holds the comma.
    """
    for clause in from_clause_tokens(sql):
        for index, token in enumerate(clause):
            if holds_a_bare_comma(token):
                shown = "".join(str(part) for part in clause[index:]).strip()
                raise ValueError(
                    f"The pull's SQL must not put a comma between tables, as in {shown!r}: join them with on or using."
                )


def from_clause_tokens(sql: str) -> list[list[Token]]:
    """Return each from clause of the SQL, in a subquery too, as the tokens after its from, up to its end.

    It ends at a where, at a word of ``FROM_CLAUSE_ENDS`` or at the end of
    its group, the statement or a subquery's parentheses.
    """
    clauses = []
    for statement in sqlparse.parse(sql):
        for group in token_groups(statement):
            clause = None
            for token in group.tokens:
                words = sql_words(token)
                if token.is_keyword and words == "from":
                    clause = []
                    clauses.append(clause)
                elif isinstance(token, Where) or (token.is_keyword and words in FROM_CLAUSE_ENDS):
                    clause = None
                elif clause is not None:
                    clause.append(token)
    return clauses


def holds_a_bare_comma(token: Token) -> bool:
    """Return whether the token is a comma, or holds one outside parentheses, at any depth."""
    if isinstance(token, Parenthesis):
        return False
    if token.match(tokens.Punctuation, ","):
        return True
    return token.is_group and any(holds_a_bare_comma(part) for part in token.tokens)


def sql_tables(sql: str) -> list[str]:
    """Return each table the SQL reads, as its name is written after a from or a join, once each, in the order of the SQL.

    The approval prompt lists them, and the SQL rule checks that each is
    named in full in an allowed database (``check_sql``). A subquery after
    a from or a join is not a table: the tables it reads are found inside
    it. A name the SQL's own ``with`` defines is left out where that
    ``with`` defines it (``with_names_defined_at``), in any case, as
    Snowflake reads it: in the ``with``'s later names and its select, not
    in its own definition and not outside the subquery that holds the
    ``with``. A bare name or a two-part name is returned as written. A from
    inside a function, as in ``extract(year from d)``, reads no table
    (``from_and_join_clauses``).

    Raise a ValueError, one line naming the from or the join, when what
    follows it is not a subquery or a name of plain parts, letters, digits,
    underscores and dollar signs between dots (``PLAIN_SQL_NAME``): a table
    function, a stage, a quoted name or nothing. A pull the rule cannot read
    is a fault, not a pass.
    """
    tables = []
    for keyword, *after in from_and_join_clauses(sql):
        if after and is_subquery(after[0]):
            continue
        name = table_name(after[0]) if after else None
        if name is None:
            read = " ".join([sql_words(keyword), *(str(token) for token in after[:1])])
            raise ValueError(
                "The pull's SQL must name a table or a subquery after every from and join, and the rule cannot tell "
                f"that {read!r} is one."
            )
        if name.upper() not in with_names_defined_at(keyword) and name not in tables:
            tables.append(name)
    return tables


def table_name(token: Token) -> str | None:
    """Return the table name a from or a join reads, as written, such as ``A.B.C`` of ``A.B.C as a``; None when the
    token is not a name of plain parts between dots (``PLAIN_SQL_NAME``), with or without an alias."""
    if not isinstance(token, Identifier):
        return None
    name, rest = "", list(token.tokens)
    while rest and (rest[0].ttype in tokens.Name or rest[0].match(tokens.Punctuation, ".")):
        name += rest.pop(0).value
    for part in rest:
        if not (part.is_whitespace or part.match(tokens.Keyword, "as") or isinstance(part, Identifier)):
            return None
    if not all(re.fullmatch(PLAIN_SQL_NAME, part) for part in name.split(".")):
        return None
    return name


def is_subquery(token: Token) -> bool:
    """Return whether the token a from or a join reads is a subquery: a parenthesis whose first word is select or
    with, alone or with an alias."""
    if isinstance(token, Identifier):
        token = token.token_first()
    if not isinstance(token, Parenthesis):
        return False
    first = token.token_next(0)[1]
    return first is not None and first.ttype in (tokens.DML, tokens.CTE) and first.value.lower() in SQL_FIRST_WORDS


def with_names_defined_at(token: Token) -> list[str]:
    """Return each name a ``with`` of the SQL defines where ``token`` stands, in upper case, as Snowflake reads it.

    A ``with`` defines its names in the group that holds it, the statement
    or a subquery's parentheses, and in the groups inside that one
    (``with_names_before``). So a name is not defined outside the subquery
    whose ``with`` defines it, nor inside its own definition. A shape
    sqlparse does not group as a name and its definition defines no name:
    a bare name read there is then refused, not passed.
    """
    names = []
    group = token.parent
    while group is not None:
        names += with_names_before(group, token)
        group = group.parent
    return names


def with_names_before(group: TokenList, token: Token) -> list[str]:
    """Return the names, in upper case, that the ``with`` of ``group``, if it has one, defines for ``token``, which
    stands inside ``group``: every name, when ``token`` is in the select after them, and only the names before its
    own definition, when ``token`` is inside one; [] when ``group`` has no ``with``."""
    for index, part in enumerate(group.tokens):
        if part.ttype is not tokens.CTE:
            continue
        defined = group.token_next(index)[1]
        identifiers = defined.get_identifiers() if isinstance(defined, IdentifierList) else [defined]
        names = []
        for identifier in identifiers:
            if token.has_ancestor(identifier):
                break
            if isinstance(identifier, Identifier):
                first = identifier.token_first()
                # A name with its columns, as in t (a, b), is grouped as a function.
                if isinstance(first, Function):
                    first = first.token_first()
                names.append(first.value.upper())
        return names
    return []


def from_and_join_clauses(sql: str) -> list[list[Token]]:
    """Return each from and each join of the SQL, as its keyword and the tokens after it, up to two, in a list.

    The first token after the keyword is what is read: a table, a subquery,
    or a list of tables with a comma between them, as sqlparse groups it.
    The second, in a join that has one, is its ``on`` or ``using``. A
    token missing at the end of the SQL, or at the end of a subquery, is
    left out. Every from and join is found, in a subquery or a ``with``
    too, in the order of the SQL; comments and white space are left out.
    A from inside a function's parentheses with no select before it there,
    as in ``extract(year from d)`` or ``trim(both 'x' from s)``, reads no
    table, so is left out; the from of a subquery a function holds, as in
    ``exists (select 1 from A.B.C)``, is kept.
    """
    clauses = []
    for statement in sqlparse.parse(sql):
        for group in token_groups(statement):
            parts = [
                token
                for token in group.tokens
                if not (token.is_whitespace or isinstance(token, Comment) or token.ttype in tokens.Comment)
            ]
            in_function = isinstance(group, Parenthesis) and isinstance(group.parent, Function)
            for index, token in enumerate(parts):
                words = sql_words(token)
                selected = any(part.match(tokens.DML, "select") for part in parts[:index])
                if words == "from" and in_function and not selected:
                    continue
                if token.is_keyword and (words == "from" or words.endswith("join")):
                    clauses.append(parts[index : index + 3])
    return clauses


def token_groups(group: TokenList) -> list[TokenList]:
    """Return the group sqlparse made of a statement, and every group inside it, at any depth: a subquery, a
    ``with``'s query and a where are groups of their own."""
    found = [group]
    for inner in group.get_sublists():
        found.extend(token_groups(inner))
    return found


def sql_code_tokens(sql: str) -> list[Token]:
    """Return the SQL's tokens as sqlparse reads them, each word, name, quoted text or sign, leaving out comments and
    white space, in order, across every statement."""
    return [
        token
        for statement in sqlparse.parse(sql)
        for token in statement.flatten()
        if not token.is_whitespace and token.ttype not in tokens.Comment
    ]


def check_end_to_end_settings(project_folder: str | Path, settings_paths: list[str]) -> None:
    """Check the settings files of an end-to-end run, and that each stage reads the table the one before writes.

    ``settings_paths`` is the pull's, the features stage's and the
    experiment's settings file, in that order, each a path in
    ``project_folder``; the experiment's may be a folder of experiment
    settings files, run as an experiment batch, and then each of its
    ``.yaml`` files is checked (``find_settings_files``). Each is read and
    checked as its stage checks it: an experiment's by resolving it
    (``resolved_naming_file``), so one that fails its check stops the run
    before the pull, naming the file. A features stage that reads another table than
    the pull writes, or an experiment that reads another table than the
    features stage writes, raises a ValueError naming both tables, and the
    settings file too when the experiments are a folder, so a refresh never
    trains on an old table. Returns nothing.
    """
    pull_path, features_path, experiment_path = settings_paths
    pull = read_settings(Path(project_folder) / pull_path)
    check_pull_settings(pull)
    features = read_settings(Path(project_folder) / features_path)
    check_features_settings(features)
    experiment_files = find_settings_files(Path(project_folder) / experiment_path)
    experiments = {path: resolved_naming_file(Path(project_folder), path) for path in experiment_files}
    if features["read_table"] != pull["write_table"]:
        raise ValueError(
            f"The features stage reads {features['read_table']}, not {pull['write_table']}, the table the pull writes."
        )
    is_folder = (Path(project_folder) / experiment_path).is_dir()
    for path, experiment in experiments.items():
        if experiment["table"] != features["write_table"]:
            named = f" {path.relative_to(Path(project_folder)).as_posix()}" if is_folder else ""
            raise ValueError(
                f"The experiment{named} reads {experiment['table']}, not {features['write_table']}, "
                "the table the features stage writes."
            )


def resolved_naming_file(project_folder: Path, path: Path) -> dict:
    """Return the resolved settings of the experiment settings file at ``path`` (``resolve_experiment_settings``).

    When the file fails its check, raise a ValueError that names it, by its
    path in ``project_folder``, then gives the error of the check, so an
    end-to-end run given a folder says which of its files is at fault.
    """
    try:
        return resolve_experiment_settings(path)
    # Any error of the check is a fault of this file: it is raised again, naming the file.
    except Exception as error:
        name = path.relative_to(project_folder).as_posix()
        raise ValueError(f"The experiment settings file {name} fails its check: {error}") from error


def approval_lines(
    project_folder: str | Path,
    project: dict,
    stage: str,
    settings_paths: list[str],
    role: str,
    replaced: dict,
) -> list[str]:
    """Return the lines the submit command prints before every job: the role, the value of ``keep_rows``, each table
    read, each table written and the tables that remain after the job.

    ``project`` is the project settings, ``stage`` the stage, and
    ``settings_paths`` its settings files, each a path in
    ``project_folder``. ``role`` is the role the submit command found.
    The tables are named in full (``tables_read``, ``tables_written``).
    ``replaced`` maps each table written that the job replaces, as
    ``write_decision`` decided it, named in full, to its ``written``, the
    time its table stamp gives, and its ``rows``; a table written that is
    not in it is new. A table the job may not write never reaches these
    lines: the submit command stops first. Under ``temporary_tables`` each
    table written is said to be temporary (``written_line``). A job that
    writes a table ends with the line of the tables that remain after it
    (``remaining_line``). Under ``none`` the job reads only the tables of
    its pull's SQL and writes none, and its last line says that no table
    remains (``NO_TABLE_IN_MEMORY``). The register stage's lines are its own
    (``register_lines``).
    """
    lines = [f"The job runs as the role {role}.", f"It runs with keep_rows: {project['keep_rows']}."]
    if stage == "register":
        return lines + register_lines(Path(project_folder), project, settings_paths[0])
    read = tables_read(project_folder, project, stage, settings_paths)
    lines += [f"It reads {table}." for table in read] or ["It reads no table."]
    if not writes_tables(project["keep_rows"]):
        return lines + ["It writes no table.", NO_TABLE_IN_MEMORY]
    table_type = table_type_for(project["keep_rows"])
    written = tables_written(project_folder, project, stage, settings_paths)
    lines += [written_line(table, replaced.get(table), table_type) for table in written] or ["It writes no table."]
    if written:
        lines.append(remaining_line(written, table_type))
    return lines


def remaining_line(written: list[str], table_type: str) -> str:
    """Return the line of the tables that remain after a job that writes the tables ``written``, of ``table_type``.

    A transient table remains, until it is dropped; a temporary table is
    removed by Snowflake when the job's session ends, so none remains.
    """
    if table_type == "temporary":
        return "No table remains after the job: Snowflake removes its temporary tables when the job's session ends."
    if len(written) == 1:
        return f"The tables that remain after the job: {written[0]}, a transient table."
    return f"The tables that remain after the job: {', '.join(written[:-1])} and {written[-1]}, transient tables."


def register_lines(project_folder: Path, project: dict, settings_path: str) -> list[str]:
    """Return the register stage's lines but the role's: the run it reads, no table, and the model it registers.

    The register stage reads the run's files back and no table: the
    model's signature is built from the run's run facts (ADR 0009).
    """
    settings = read_settings(project_folder / settings_path)
    run, model, version = settings["run"], settings["model_name"], settings["version_name"]
    return [
        f"It reads the run {run} of the Snowflake experiment {project['snowflake_experiment']}, and no table.",
        "It writes no table.",
        f"It registers the model {model}, version {version}, from the run {run}.",
    ]


def written_line(table: str, replaced: dict | None, table_type: str) -> str:
    """Return the line of a table the job writes: a temporary table, when ``table_type`` is ``temporary``; else a new
    table, or, when ``replaced`` is given, one it replaces, with the time its table stamp says it was written and its
    rows."""
    if table_type == "temporary":
        return f"It writes {table}, a temporary table."
    if replaced is None:
        return f"It writes {table}, a new table."
    return f"It replaces {table}, a table that exists: written {replaced['written']}, {replaced['rows']:,} rows."


def job_stages(stage: str, settings_paths: list[str]) -> list[tuple[str, str]]:
    """Return each stage the job runs with its settings path: an end-to-end run's three, in order, or the one stage."""
    if stage == "end_to_end":
        return list(zip(["pull", "features", "experiment"], settings_paths, strict=True))
    return [(stage, settings_paths[0])]


def tables_read(project_folder: str | Path, project: dict, stage: str, settings_paths: list[str]) -> list[str]:
    """Return each table the job reads, named in full, in upper case, once each, in the order the job reads them.

    A pull reads the tables of its SQL (``sql_tables``), the features
    stage its ``read_table``, and an experiment its ``table``, or each
    experiment of a batch its own. The register stage reads no table.
    Under ``keep_rows: none`` the features stage and the experiments are
    handed the rows in the job's memory, so only the pull reads a table.
    """
    found = []
    for one_stage, settings_path in job_stages(stage, settings_paths):
        for table in tables_a_stage_reads(Path(project_folder), project, one_stage, settings_path):
            if table not in found:
                found.append(table)
    return found


def tables_a_stage_reads(project_folder: Path, project: dict, stage: str, settings_path: str) -> list[str]:
    """Return the tables one stage of a job reads, named in full, in upper case, as ``tables_read`` says."""
    in_schema = f"{project['database']}.{project['schema']}."
    if stage == "pull":
        settings = read_settings(project_folder / settings_path)
        sql = (project_folder / settings["sql"]).read_text(encoding="utf-8")
        return [table.upper() for table in sql_tables(sql)]
    if not writes_tables(project["keep_rows"]):
        return []
    if stage == "features":
        return [in_schema + read_settings(project_folder / settings_path)["read_table"]]
    if stage == "experiment":
        path = project_folder / settings_path
        paths = sorted(path.glob("*.yaml")) if path.is_dir() else [path]
        return [in_schema + resolve_experiment_settings(one)["table"] for one in paths]
    return []


def tables_written(project_folder: str | Path, project: dict, stage: str, settings_paths: list[str]) -> list[str]:
    """Return each table the job writes, named in full, in the order the job writes them: a pull's and the features
    stage's ``write_table``. An experiment and the register stage write no table."""
    written = []
    for one_stage, settings_path in job_stages(stage, settings_paths):
        if one_stage in ["pull", "features"]:
            settings = read_settings(Path(project_folder) / settings_path)
            written.append(f"{project['database']}.{project['schema']}.{settings['write_table']}")
    return written


def table_writes(
    project_folder: str | Path, project: dict, stage: str, settings_paths: list[str], git_commit: str | None
) -> list[dict]:
    """Return each table the job writes, in the order it writes them, with what decides whether it may write it.

    Each is a dict of the ``table``, named in full, as ``tables_written``
    names it; the ``stamp`` its stage gives it (``table_stamp``), with the
    project's Snowflake experiment and ``git_commit``; the stage's
    ``overwrite``; and the ``table_type`` ``keep_rows`` gives it
    (``table_type_for``). The submit command decides each, as ``write_table``
    will (``write_decision``), before it prompts. Under ``keep_rows: none``
    the job writes no table, so the list is empty.

    A stamp records ``limit_rows`` as the job's will: the pull's from its
    settings, and the features stage's of an end-to-end run from the
    pull's settings too. A features stage alone takes ``limit_rows`` from
    the table stamp of the table it reads, which only the job reads, so its
    stamp here has none; the decision does not depend on it, only on the
    project, stage and settings file (``STAMP_OWNER``).
    """
    if not writes_tables(project["keep_rows"]):
        return []
    writes = []
    limit_rows = None
    for one_stage, settings_path in job_stages(stage, settings_paths):
        if one_stage in ["pull", "features"]:
            settings = read_settings(Path(project_folder) / settings_path)
            if one_stage == "pull":
                limit_rows = settings.get("limit_rows")
            stamp = table_stamp(project["snowflake_experiment"], one_stage, settings_path, git_commit, limit_rows)
            writes.append(
                {
                    "table": f"{project['database']}.{project['schema']}.{settings['write_table']}",
                    "stamp": stamp,
                    "overwrite": settings["overwrite"],
                    "table_type": table_type_for(project["keep_rows"]),
                }
            )
    return writes


def approval_name(project_folder: str | Path, project: dict, stage: str, settings_paths: list[str]) -> str | None:
    """Return the name the user types to approve the job, or None when the job needs no approval.

    It is the model's name, ``model_name``, for the register stage, and
    otherwise the first kept table the job writes, by its name in its
    settings file, as ``CUSTOMER_CHURN``. A table is kept only under
    ``keep_rows: tables``, so under ``temporary_tables`` and ``none`` only
    the register stage asks. A job that writes no kept table and registers nothing, an
    experiment alone among them, needs none.
    """
    if stage == "register":
        return read_settings(Path(project_folder) / settings_paths[0])["model_name"]
    if not keeps_tables(project["keep_rows"]):
        return None
    written = tables_written(project_folder, project, stage, settings_paths)
    return written[0].split(".")[-1] if written else None


# The privileges the role holds on the data science schema: USAGE, and the five it makes a job's objects with
# (scripts/snowflake_role_grants.sql).
SCHEMA_PRIVILEGES = ["USAGE", "CREATE TABLE", "CREATE STAGE", "CREATE SERVICE", "CREATE EXPERIMENT", "CREATE MODEL"]
# The kinds of object the role makes in the data science schema, so owns: a table, a Snowflake stage, a job (a
# service), a Snowflake experiment and a model. OWNERSHIP of one of them there is not beyond the list.
OWNED_KINDS = ["TABLE", "STAGE", "SERVICE", "EXPERIMENT", "MODEL"]
# The privileges the role holds on the source database and anything in it, and on what a pull's SQL reads.
READ_PRIVILEGES = ["USAGE", "SELECT"]
# The privileges the role holds on the compute pool.
POOL_PRIVILEGES = ["USAGE", "MONITOR"]


def project_needs(project_folder: str | Path, warehouse: str | None) -> dict:
    """Return what the project needs of its role, from its settings, the session's warehouse and its pull's SQL.

    A dict of the project settings' ``source_database`` and ``database``,
    its ``schema`` named in full, as ``DATABASE.SCHEMA``, its
    ``compute_pool``, the session's ``warehouse``, and the ``tables`` the SQL
    of every pull of the project reads (``sql_tables``), named as written,
    once each. Every name is in upper case, as ``grant_key`` reads a
    grant's: the warehouse and the tables are put in upper case here, and
    the project settings' names are already, as ``read_project_settings``
    checks. ``grant_lines`` reads a role's grants against it. Raise a
    ValueError when the session has no warehouse, as a pull's SQL runs on
    the session's warehouse.
    """
    if not warehouse:
        raise ValueError("The session has no warehouse: the connection file must name the warehouse a pull runs on.")
    folder = Path(project_folder)
    project = read_project_settings(folder)
    tables = []
    for path in settings_files(folder):
        settings = read_settings(path)
        if "sql" in settings:
            for table in sql_tables((folder / settings["sql"]).read_text(encoding="utf-8")):
                if table.upper() not in tables:
                    tables.append(table.upper())
    return {
        "source_database": project["source_database"],
        "database": project["database"],
        "schema": f"{project['database']}.{project['schema']}",
        "warehouse": warehouse.upper(),
        "compute_pool": project["compute_pool"],
        "tables": tables,
    }


def grant_lines(grants: list[dict], needs: dict) -> tuple[list[str], list[str]]:
    """Return the grants the role lacks and the grants it holds beyond the list, one line each, as two lists.

    ``grants`` is the rows of ``SHOW GRANTS TO ROLE``, as dicts, and
    ``needs`` what the project needs (``project_needs``). A grant is read as
    its privilege, the kind of object it is on and the object's name, each in
    upper case, a name with no double quotes (``grant_key``). The first list
    has a line for each grant of ``needed_grants`` the role lacks, in that
    order; the second a line for each row not on the list (``on_the_list``),
    with why it is beyond it (``beyond_reason``), in the order of the rows.
    Both are empty when the role holds what the project needs and nothing
    more.
    """
    held = [grant_key(row) for row in grants]
    missing = []
    for privilege, kind, name in needed_grants(needs):
        if kind == "TABLE OR VIEW":
            # A table or view the pull reads is read with SELECT, or as the role's own when it made it.
            found = any(p in ["SELECT", "OWNERSHIP"] and n == name for p, _, n in held)
        else:
            found = (privilege, kind, name) in held
        if not found:
            missing.append(f"Missing grant: {privilege} on {kind.lower()} {name}.")
    beyond = []
    for privilege, kind, name in held:
        if not on_the_list(privilege, kind, name, needs):
            reason = beyond_reason(privilege, kind, name, needs)
            beyond.append(f"Beyond the list: {privilege} on {kind.lower()} {name}: {reason}.")
    return missing, beyond


def grant_count(count: int) -> str:
    """Return the count of grants in words, as ``1 grant`` or ``2 grants``, for the lines of the grant check."""
    return f"{count} grant" if count == 1 else f"{count} grants"


def grant_key(row: dict) -> tuple[str, str, str]:
    """Return a row of ``SHOW GRANTS TO ROLE`` as its privilege, the kind of object and its name, in upper case.

    The kind is written with spaces, as ``COMPUTE POOL`` for Snowflake's
    ``COMPUTE_POOL``, and the name with no double quotes, as the setup
    wizard, scripts/setup_snowflake.sh, reads them when it checks the role
    it made.
    """
    kind = str(row["granted_on"]).replace("_", " ").upper()
    return str(row["privilege"]).upper(), kind, str(row["name"]).replace('"', "").upper()


def needed_grants(needs: dict) -> list[tuple[str, str, str]]:
    """Return each grant the project needs, as its privilege, the kind of object and its name, once each, in order.

    USAGE on the source database; for each table the pull reads, USAGE on
    its database and its schema and SELECT on it, as a ``TABLE OR VIEW``;
    USAGE on the data science database, and each of ``SCHEMA_PRIVILEGES`` on
    its schema; USAGE on the warehouse, and each of ``POOL_PRIVILEGES`` on
    the compute pool. These are the grants of
    scripts/snowflake_role_grants.sql.
    """
    needed = [("USAGE", "DATABASE", needs["source_database"])]
    for table in needs["tables"]:
        table_database, table_schema = table.split(".")[:2]
        needed.append(("USAGE", "DATABASE", table_database))
        needed.append(("USAGE", "SCHEMA", f"{table_database}.{table_schema}"))
        needed.append(("SELECT", "TABLE OR VIEW", table))
    needed.append(("USAGE", "DATABASE", needs["database"]))
    needed += [(privilege, "SCHEMA", needs["schema"]) for privilege in SCHEMA_PRIVILEGES]
    needed.append(("USAGE", "WAREHOUSE", needs["warehouse"]))
    needed += [(privilege, "COMPUTE POOL", needs["compute_pool"]) for privilege in POOL_PRIVILEGES]
    return list(dict.fromkeys(needed))


def is_or_in(kind: str, name: str, outer_kind: str, outer_name: str) -> bool:
    """Return whether the object, by its kind and name, is the ``outer_kind`` named ``outer_name``, or anything in it.

    As ``is_or_in(kind, name, "DATABASE", "DEVELOP")`` for the database
    DEVELOP, its schemas and their tables.
    """
    return (kind == outer_kind and name == outer_name) or name.startswith(outer_name + ".")


def read_by_pull(kind: str, name: str, needs: dict) -> bool:
    """Return whether the object, by its kind and name, is a table or view a pull reads, or its database or schema."""
    for table in needs["tables"]:
        database, schema = table.split(".")[:2]
        if (kind, name) in [("DATABASE", database), ("SCHEMA", f"{database}.{schema}")]:
            return True
        if kind in ["TABLE", "VIEW"] and name == table:
            return True
    return False


def on_the_list(privilege: str, kind: str, name: str, needs: dict) -> bool:
    """Return whether a grant the role holds is on the agreed list, by its privilege, kind of object and name.

    On the list: USAGE and SELECT on the source database and anything in
    it, and on what the pull reads with its schema and database
    (``read_by_pull``); USAGE on the data science database; each of
    ``SCHEMA_PRIVILEGES`` on its schema; OWNERSHIP of an object of
    ``OWNED_KINDS`` in that schema, which the role has made; USAGE on the
    warehouse; and each of ``POOL_PRIVILEGES`` on the compute pool. Each is
    matched on the kind of object as well as its name.
    """
    schema = needs["schema"]
    return any(
        [
            privilege in READ_PRIVILEGES
            and (is_or_in(kind, name, "DATABASE", needs["source_database"]) or read_by_pull(kind, name, needs)),
            (privilege, kind, name) == ("USAGE", "DATABASE", needs["database"]),
            kind == "SCHEMA" and name == schema and privilege in SCHEMA_PRIVILEGES,
            privilege == "OWNERSHIP" and kind in OWNED_KINDS and is_or_in(kind, name, "SCHEMA", schema),
            (privilege, kind, name) == ("USAGE", "WAREHOUSE", needs["warehouse"]),
            kind == "COMPUTE POOL" and name == needs["compute_pool"] and privilege in POOL_PRIVILEGES,
        ]
    )


def beyond_reason(privilege: str, kind: str, name: str, needs: dict) -> str:
    """Return why a grant the role holds, one not on the list (``on_the_list``), is beyond it.

    The reason names the first that fits: a role granted to this one;
    OWNERSHIP of a schema or a database; on the data science schema; on the
    source database; in the data science database; on the warehouse or the
    compute pool; or on an object outside all four.
    """
    schema = needs["schema"]
    if kind == "ROLE":
        return "a role granted to this one, and the role must be given no other role"
    if privilege == "OWNERSHIP" and kind in ["SCHEMA", "DATABASE"]:
        return "the role must own no schema and no database"
    if is_or_in(kind, name, "SCHEMA", schema):
        return (
            "on the data science schema the role holds only " + ", ".join(SCHEMA_PRIVILEGES) + ", and owns only "
            "the tables, Snowflake stages, jobs, Snowflake experiments and models it makes"
        )
    if is_or_in(kind, name, "DATABASE", needs["source_database"]):
        return "on the source database and anything in it the role holds only USAGE and SELECT"
    if is_or_in(kind, name, "DATABASE", needs["database"]):
        return f"in the data science database the role holds only USAGE on it and the agreed grants on {schema}"
    if kind == "WAREHOUSE" and name == needs["warehouse"]:
        return "on the warehouse the role holds only USAGE"
    if kind == "COMPUTE POOL" and name == needs["compute_pool"]:
        return "on the compute pool the role holds only USAGE and MONITOR"
    return "an object outside the source database, the data science database, the warehouse and the compute pool"
