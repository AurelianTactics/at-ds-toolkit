"""The plain rules of running a stage as a Snowflake job, shared by the job entry and the submit command.

The job entry, scripts/job_entry.py, and the submit command,
scripts/submit_job.py, both take a stage and its settings files, and both
run every job rule on the project folder before anything else
(``check_project``), as the check_project command, scripts/check_project.py,
does by itself. The table stamp is made and read here too, and whether a
table may be written is decided from it (``write_decision``), which the
Snowflake module's ``write_table`` applies before every write. The job
entry also checks an end-to-end run's three settings files before its pull
runs. Nothing here imports Snowflake, so CI tests it with no connection
(docs/pipeline/jobs.md).
"""

import ast
import json
from datetime import datetime
from pathlib import Path, PurePosixPath

import sqlparse
from sqlparse import tokens
from sqlparse.sql import Comment, IdentifierList, Token, TokenList

from .settings import (
    PROJECT_SETTINGS_FILE,
    check_features_settings,
    check_project_settings,
    check_pull_settings,
    check_register_settings,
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
# The only packages a project's functions.py may import, by import or by from, anywhere in the file.
ALLOWED_IMPORTS = ["pandas", "numpy", "re", "math", "datetime"]
# The names a project's functions.py may not call: they write a file, run hidden code, or print a value into the log.
REFUSED_CALLS = ["open", "eval", "exec", "__import__", "print"]

# The SQL rule: a pull's SQL is one statement, with no semicolon, whose first word is one of these.
SQL_FIRST_WORDS = ["select", "with"]
# The SQL rule: words that could change something, refused anywhere outside comments and quoted text, in any case.
REFUSED_SQL_WORDS = [
    "insert", "update", "delete", "merge", "drop", "create", "alter", "truncate", "grant", "revoke", "call",
    "execute", "copy", "put", "get", "remove", "use", "set", "begin", "commit", "undrop", "into",
]  # fmt: skip
# The SQL rule: a system function, a sequence's next value and $$ text, refused outside comments and quoted text.
REFUSED_SQL_TEXTS = ["system$", ".nextval", "$$"]
# The SQL rule: the joins refused, as they pair every row with every row, and the words of which every other join
# must have one.
REFUSED_JOINS = ["cross join", "natural join"]
JOIN_CONDITIONS = ["on", "using"]

# The table stamp: the keys of the one line of JSON the pipeline leaves as the comment of each table it writes, and
# the three of them that must match for a table to be replaced.
STAMP_KEYS = ["project", "stage", "settings_file", "git_commit", "written"]
STAMP_OWNER = ["project", "stage", "settings_file"]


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


def table_stamp(project: str, stage: str, settings_file: str, git_commit: str | None) -> dict:
    """Return the table stamp a stage gives the table it writes: its ``project``, ``stage``, ``settings_file`` and
    ``git_commit``.

    ``project`` is the project's Snowflake experiment's name, and
    ``settings_file`` the settings file's path in the project folder,
    written with ``/``, so ``./pull.yaml`` is ``pull.yaml``. The time
    written is added when the table is written (``stamp_text``).
    """
    return {
        "project": project,
        "stage": stage,
        "settings_file": PurePosixPath(settings_file.replace("\\", "/")).as_posix(),
        "git_commit": git_commit,
    }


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


def write_decision(table: str, exists: bool, existing: dict | None, stamp: dict, overwrite: bool) -> str:
    """Decide whether a stage may write the table ``table``: return ``write`` or ``replace``, or raise a ValueError.

    ``exists`` says whether the table exists, ``existing`` is its table
    stamp, None when it has none (``read_stamp``), ``stamp`` the stamp the
    stage would give it (``table_stamp``), and ``overwrite`` the stage's
    setting. A table that does not exist is written. One that exists is
    replaced only when its stamp names the same project, stage and settings
    file (``STAMP_OWNER``) and ``overwrite`` is true, whatever its git
    commit and time. Otherwise the ValueError is one line naming the table
    and the reason: it has no stamp, so the pipeline did not write it; its
    stamp names another settings file; or ``overwrite`` is not true.
    """
    if not exists:
        return "write"
    if existing is None:
        raise ValueError(
            f"The table {table} has no table stamp, so the pipeline did not write it, and it is never replaced: "
            "give the table a new name."
        )
    if any(existing[key] != stamp[key] for key in STAMP_OWNER):
        raise ValueError(
            f"The table {table} was written by the {existing['stage']} settings file {existing['settings_file']} "
            f"of the project {existing['project']}: only the settings file its table stamp names may replace it, "
            "so give the table a new name."
        )
    if not overwrite:
        raise ValueError(
            f"The table {table} already exists: give the table a new name, or set overwrite: true to replace it."
        )
    return "replace"


def project_faults(project_folder: str | Path) -> list[str]:
    """Run every job rule on the project folder and return the faults found, one line each; an empty list when none.

    The project settings, ``project.yaml``, are checked, and so is every
    other settings file the folder holds, in its subfolders too
    (``check_settings_file``). Hidden files and folders and Python's caches
    are left out, as the submit command leaves them out of a job. Each line
    starts with the file at fault, by its path in the project folder, then
    the first line of the fault, such as
    ``project.yaml: Missing project setting 'schema'.``. A settings file
    with several faults gives only its first. The project's ``functions.py``,
    when it has one, is checked last, and gives every fault it has, one line
    each (``functions_faults``).
    """
    folder = Path(project_folder)
    faults = []
    for path in [folder / PROJECT_SETTINGS_FILE, *settings_files(folder)]:
        try:
            check_settings_file(folder, path)
        # Any error of a check is a fault of the project, given as its first line.
        except Exception as error:  # noqa: BLE001
            message = str(error).splitlines()[0] if str(error) else type(error).__name__
            faults.append(f"{path.relative_to(folder).as_posix()}: {message}")
    functions = folder / FUNCTIONS_FILE
    if functions.exists():
        faults += [f"{FUNCTIONS_FILE}: {fault}" for fault in functions_faults(functions.read_text(encoding="utf-8"))]
    return faults


def check_project(project_folder: str | Path) -> None:
    """Raise a ValueError listing every fault of the project folder (``project_faults``), one per line, when there is one.

    The submit command calls it before it connects, and the job entry
    before it reads or writes, always: no setting or flag skips it.
    """
    faults = project_faults(project_folder)
    if faults:
        raise ValueError(f"The project folder {project_folder} breaks a job rule:\n" + "\n".join(faults))


def settings_files(project_folder: Path) -> list[Path]:
    """Return every ``.yaml`` file of the project folder and its subfolders but ``project.yaml``, in name order.

    Hidden files and folders, such as ``.git``, and Python's caches are
    left out.
    """
    found = []
    for path in sorted(project_folder.rglob("*.yaml")):
        parts = path.relative_to(project_folder).parts
        if any(part.startswith(".") or part == "__pycache__" for part in parts):
            continue
        if parts != (PROJECT_SETTINGS_FILE,):
            found.append(path)
    return found


def check_settings_file(project_folder: Path, path: Path) -> None:
    """Check one settings file of the project folder as its stage checks it; raise an error at its first fault.

    ``project.yaml`` in the project folder is the project settings. Any
    other settings file is told by the one setting only its stage has: a
    pull's has ``sql``, the features stage's ``feature_functions`` and the
    register stage's ``model_name``. Any other is an experiment's, and is
    resolved over its base file (``resolve_experiment_settings``). A pull's
    ``sql`` must also name a file in the project folder
    (``check_sql_in_project``), whose SQL passes the SQL rule
    (``check_sql``).
    """
    if path == project_folder / PROJECT_SETTINGS_FILE:
        check_project_settings(read_settings(path))
        return
    settings = read_settings(path)
    if "sql" in settings:
        check_pull_settings(settings)
        check_sql_in_project(project_folder, settings["sql"])
        check_sql((project_folder / settings["sql"]).read_text(encoding="utf-8"))
    elif "feature_functions" in settings:
        check_features_settings(settings)
    elif "model_name" in settings:
        check_register_settings(settings)
    else:
        resolve_experiment_settings(path)


def functions_faults(source: str) -> list[str]:
    """Return the faults of a project's ``functions.py``, given as its text, one line each, in line order; [] when none.

    The file is read with Python's ``ast`` and never imported. Every
    ``import`` and ``from``, wherever it is written, inside a function too,
    must name a package of ``ALLOWED_IMPORTS``, and no call may be to a name
    of ``REFUSED_CALLS``. A method of the same name, such as ``df.eval``,
    is not refused. Each line starts with the line number of the fault, such
    as ``line 3: import of 'os' is refused: ...``. A file that is not Python
    gives one line, where it stops being Python.
    """
    allowed = ", ".join(ALLOWED_IMPORTS[:-1]) + " and " + ALLOWED_IMPORTS[-1]
    refused = ", ".join(REFUSED_CALLS[:-1]) + " or " + REFUSED_CALLS[-1]
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"line {error.lineno}: {error.msg}"]
    faults = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in REFUSED_CALLS:
            message = f"a call to {node.func.id!r} is refused: a project's functions may not call {refused}."
            faults.append((node.lineno, message))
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
    return [f"line {line}: {message}" for line, message in sorted(faults)]


def check_sql_in_project(project_folder: Path, sql: str) -> None:
    """Raise a ValueError naming the ``sql`` setting when the file it names is outside the project folder.

    ``sql`` is resolved against the project folder, so a name that leaves
    it by ``..``, or an absolute path elsewhere, is refused: a pull runs
    only SQL that belongs to its project.
    """
    if not (project_folder / sql).resolve().is_relative_to(project_folder.resolve()):
        raise ValueError(f"Setting 'sql' must name a file in the project folder {project_folder}, not {sql!r}.")


def check_sql(sql: str) -> None:
    """Raise a ValueError when the pull's SQL breaks the SQL rule, one line naming the rule and the word at fault.

    The SQL rule is a list of what is allowed, read with sqlparse: one
    statement, with no semicolon, whose first word is ``select`` or
    ``with`` (``SQL_FIRST_WORDS``); none of the refused words
    (``REFUSED_SQL_WORDS``), in any case, and none of the refused texts,
    ``system$``, ``.nextval`` and ``$$`` (``REFUSED_SQL_TEXTS``), each
    looked for outside comments and quoted text; and every join with an
    ``on`` or a ``using`` (``check_from_or_join``). It is a job rule, not
    the barrier: it refuses some harmless SQL, such as a column named
    ``set``, and it cannot see a side effect inside a function a select
    calls (ADR 0008).
    """
    code = sql_code_tokens(sql)
    if not code:
        raise ValueError("The pull's SQL is empty: it must be one select.")
    if any(token.match(tokens.Punctuation, ";") for token in code):
        raise ValueError("The pull's SQL must be one statement with no semicolon, and it has ';'.")
    first_word = code[0].value.lower()
    if first_word not in SQL_FIRST_WORDS:
        raise ValueError(f"The pull's SQL must start with select or with, not {first_word!r}.")
    unquoted = [token for token in code if token.ttype not in tokens.String]
    unquoted_text = "".join(token.value.lower() for token in unquoted)
    for text in REFUSED_SQL_TEXTS:
        if text in unquoted_text:
            raise ValueError(
                f"The pull's SQL must not use {text!r}, outside comments and quoted text: "
                "no system function, no sequence and no $$ text."
            )
    for token in unquoted:
        for word in token.value.lower().split():
            if word in REFUSED_SQL_WORDS:
                raise ValueError(
                    f"The pull's SQL must not use the word {word!r}, outside comments and quoted text: "
                    "it could change something."
                )
    for keyword, *after in from_and_join_clauses(sql):
        check_from_or_join(keyword, after)


def check_from_or_join(keyword: Token, after: list[Token]) -> None:
    """Raise a ValueError, one line, when a from or a join of the pull's SQL could multiply its rows.

    ``keyword`` is the from or join keyword, and ``after`` the one or two
    tokens after it (``from_and_join_clauses``). Refused: a cross join or a
    natural join (``REFUSED_JOINS``), a comma between tables, and a join
    with no ``on`` or ``using`` (``JOIN_CONDITIONS``) after what it joins.
    """
    words = " ".join(keyword.value.lower().split())
    if words in REFUSED_JOINS:
        raise ValueError(f"The pull's SQL must not use a cross join or a natural join, and it has {words!r}.")
    if after and isinstance(after[0], IdentifierList):
        raise ValueError(
            f"The pull's SQL must not put a comma between tables, as in {str(after[0])!r}: join them with on or using."
        )
    if words != "from" and not (len(after) == 2 and after[1].match(tokens.Keyword, JOIN_CONDITIONS)):
        join = " ".join([words, *(str(token) for token in after[:1])])
        raise ValueError(f"The pull's SQL must give every join an on or a using, and its {join!r} has none.")


def from_and_join_clauses(sql: str) -> list[list[Token]]:
    """Return each from and each join of the SQL, as its keyword and the tokens after it, up to two, in a list.

    The first token after the keyword is what is read: a table, a subquery,
    or a list of tables with a comma between them, as sqlparse groups it.
    The second, in a join that has one, is its ``on`` or ``using``. A
    token missing at the end of the SQL, or at the end of a subquery, is
    left out. Every from and join is found, in a subquery or a ``with``
    too, in the order of the SQL; comments and white space are left out.
    """
    clauses = []
    for statement in sqlparse.parse(sql):
        for group in token_groups(statement):
            parts = [
                token
                for token in group.tokens
                if not (token.is_whitespace or isinstance(token, Comment) or token.ttype in tokens.Comment)
            ]
            for index, token in enumerate(parts):
                words = " ".join(token.value.lower().split())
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
    """Check the three settings files of an end-to-end run, and that each stage reads the table the one before writes.

    ``settings_paths`` is the pull's, the features stage's and the
    experiment's settings file, in that order, each a path in
    ``project_folder``. Each is read and checked as its stage checks it:
    the experiment's by resolving it (``resolve_experiment_settings``).
    A features stage that reads another table than the pull writes, or an
    experiment that reads another table than the features stage writes,
    raises a ValueError naming both tables, so a refresh never trains on an
    old table. Returns nothing.
    """
    pull_path, features_path, experiment_path = settings_paths
    pull = read_settings(Path(project_folder) / pull_path)
    check_pull_settings(pull)
    features = read_settings(Path(project_folder) / features_path)
    check_features_settings(features)
    experiment = resolve_experiment_settings(Path(project_folder) / experiment_path)
    if features["read_table"] != pull["write_table"]:
        raise ValueError(
            f"The features stage reads {features['read_table']}, not {pull['write_table']}, the table the pull writes."
        )
    if experiment["table"] != features["write_table"]:
        raise ValueError(
            f"The experiment reads {experiment['table']}, not {features['write_table']}, "
            "the table the features stage writes."
        )
