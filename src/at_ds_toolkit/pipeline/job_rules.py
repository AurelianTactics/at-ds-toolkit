"""The plain rules of running a stage as a Snowflake job, shared by the job entry and the submit command.

The job entry, scripts/job_entry.py, and the submit command,
scripts/submit_job.py, both take a stage and its settings files, and both
run every job rule on the project folder before anything else
(``check_project``), as the check_project command, scripts/check_project.py,
does by itself. The job entry also keeps a table from being replaced by
mistake and checks an end-to-end run's three settings files before its pull
runs. Nothing here imports Snowflake, so CI tests it with no connection
(docs/pipeline/jobs.md).
"""

import ast
from pathlib import Path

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


def check_overwrite(table: str, exists: bool, overwrite: bool) -> None:
    """Raise a ValueError, one line naming the table, when it already exists and ``overwrite`` is not true.

    The overwrite rule of the pull and the features stage: a table other
    experiments ran on is never silently replaced (ADR 0005).
    """
    if exists and not overwrite:
        raise ValueError(
            f"The table {table} already exists: give the table a new name, or set overwrite: true to replace it."
        )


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
    (``check_sql_in_project``).
    """
    if path == project_folder / PROJECT_SETTINGS_FILE:
        check_project_settings(read_settings(path))
        return
    settings = read_settings(path)
    if "sql" in settings:
        check_pull_settings(settings)
        check_sql_in_project(project_folder, settings["sql"])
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
