"""The record: the folder an experiment writes everything about itself into."""

import hashlib
import importlib.metadata
import json
import pickle
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from matplotlib.figure import Figure

from ..eda.pandas_eda._helpers import ALL_ROWS
from .plots import PLOT_DPI

# The files of a record folder.
SETTINGS_FILE = "settings.yaml"
METRICS_FILE = "metrics.csv"
METRICS_KEY_FILE = "metrics_key.csv"
MODEL_FILE = "model.pkl"
MODEL_TABLES_FILE = "model.json"
TREATMENT_FILE = "treatment.json"
LOG_FILE = "log.txt"
COEFFICIENTS_FILE = "coefficients.csv"
POINTS_FILE = "points.csv"
RUN_FACTS_FILE = "run_facts.yaml"
TRIALS_FILE = "trials.csv"
TRACEBACK_FILE = "traceback.txt"
FAILED_OUTPUTS_FILE = "failed_outputs.txt"
LIFT_FILE = "lift_by_decile.csv"
TOP_SHARES_FILE = "top_shares.csv"
CONFUSION_MATRIX_FILE = "confusion_matrix.csv"
CALIBRATION_TABLE_FILE = "calibration_by_decile.csv"
IMPORTANCE_FILE = "importance.csv"
ROC_PLOT_FILE = "roc.png"
PRECISION_RECALL_PLOT_FILE = "precision_recall.png"
CALIBRATION_PLOT_FILE = "calibration_by_decile.png"
CLASS_PREDICTIONS_PLOT_FILE = "class_predictions.png"
LIFT_PLOT_FILE = "lift_by_decile.png"
CUMULATIVE_GAINS_PLOT_FILE = "cumulative_gains.png"
IMPORTANCE_PLOT_FILE = "importance.png"
LIGHTGBM_IMPORTANCE_FILE = "lightgbm_importance.csv"
LIGHTGBM_IMPORTANCE_PLOT_FILE = "lightgbm_importance.png"
# The evaluation tables rounded as they are written, so they read at a glance, and the decimals they are rounded to.
# Every other table is written as it is: the importance, coefficients, points and trials, where small values matter.
ROUNDED_FILES = [
    METRICS_FILE,
    METRICS_KEY_FILE,
    LIFT_FILE,
    TOP_SHARES_FILE,
    CONFUSION_MATRIX_FILE,
    CALIBRATION_TABLE_FILE,
]
ROUNDED_DECIMALS = 3
# The columns that name a row by a setting's value, a top share or a threshold: they keep the value the settings give.
NAMING_COLUMNS = ["top_share", "cut_value"]
# The name the hash of the resolved settings is logged under in a run, beside the settings.
SETTINGS_HASH_NAME = "settings_hash"
# The status of a run that ended as finished, and of one that ended as failed, as Snowflake writes them.
FINISHED_STATUS = "FINISHED"
FAILED_STATUS = "FAILED"

# The runtime packages pyproject.toml pins, named as it names them. A job has the toolkit as an import zip, with no
# pyproject.toml beside it, so the list is kept here; a test holds it to the pins.
RUNTIME_PACKAGES = [
    "ipython",
    "lightgbm",
    "matplotlib",
    "numpy",
    "pandas",
    "polars",
    "pyyaml",
    "scikit-learn",
    "scipy",
    "seaborn",
    "snowflake-ml-python",
    "snowflake-snowpark-python",
]


def start_record(folder: str | Path, settings: dict) -> Path:
    """Make the record folder, write the resolved settings into it as ``settings.yaml``, and return its path.

    The folder may exist already, but only empty: a folder that already
    holds files raises a ValueError, so one record never mixes with another.
    """
    folder = Path(folder)
    make_new_or_empty_folder(folder, f"Record folder {folder} already holds files.")
    text = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
    (folder / SETTINGS_FILE).write_text(text, encoding="utf-8")
    return folder


def make_new_or_empty_folder(folder: Path, error: str) -> None:
    """Make ``folder``, which may exist already, but only empty; one that holds files raises a ValueError of ``error``.

    So files written into the folder never mix with earlier ones.
    """
    if folder.is_dir() and any(folder.iterdir()):
        raise ValueError(error)
    folder.mkdir(parents=True, exist_ok=True)


def log_line(folder: Path, line: str) -> None:
    """Print one line of the experiment's log and add it to the record's ``log.txt``."""
    print(line)
    with open(folder / LOG_FILE, "a", encoding="utf-8") as file:
        file.write(line + "\n")


def first_line(error: Exception) -> str:
    """Return the first line of an error, after the name of its type, as ``"ValueError: Missing experiment setting 'seed'."``.

    It is how a failed experiment's last log line and its row of a closing table name the error.
    """
    return f"{type(error).__name__}: {error}".splitlines()[0]


def write_treatment(folder: Path, learned_steps: list[dict]) -> None:
    """Write the learned values of the treatment steps, in order, as the record's readable ``treatment.json``."""
    text = json.dumps(learned_steps, indent=2, ensure_ascii=False)
    (folder / TREATMENT_FILE).write_text(text + "\n", encoding="utf-8")


def write_model(folder: Path, model) -> None:
    """Write the experiment's model as the record's one model file.

    With ``calibrate`` on, the model is the calibrated model. A model that
    is a plain dict of learned tables, as the WoE model and the IV model
    are, is written as readable JSON, ``model.json``; any other model with
    Python's pickle, as ``model.pkl``.
    """
    if isinstance(model, dict):
        text = json.dumps(model, indent=2, ensure_ascii=False)
        (folder / MODEL_TABLES_FILE).write_text(text + "\n", encoding="utf-8")
        return
    with open(folder / MODEL_FILE, "wb") as file:
        pickle.dump(model, file)


def write_metrics(folder: Path, metrics: pd.DataFrame) -> None:
    """Write the long metrics table as the record's ``metrics.csv``, without the index, its values rounded to 3
    decimals (``write_table``)."""
    write_table(folder, METRICS_FILE, metrics)


def write_coefficients(folder: Path, coefficients: pd.DataFrame) -> None:
    """Write a fitted model's table of coefficients as the record's ``coefficients.csv``, without the index."""
    coefficients.to_csv(folder / COEFFICIENTS_FILE, index=False)


def write_points(folder: Path, points: pd.DataFrame) -> None:
    """Write the scorecard's points table, the points of each level of each feature, as the record's ``points.csv``."""
    points.to_csv(folder / POINTS_FILE, index=False)


def write_table(folder: Path, file_name: str, table: pd.DataFrame) -> None:
    """Write one of the evaluation tables, such as the lift table, into the record as ``file_name``, without the index.

    A file of ``ROUNDED_FILES`` is written rounded to 3 decimals
    (``rounded``); any other, such as ``importance.csv``, as it is. The
    table itself is not changed.
    """
    if file_name in ROUNDED_FILES:
        table = rounded(table)
    table.to_csv(folder / file_name, index=False)


def rounded(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``table`` with each decimal column rounded to ``ROUNDED_DECIMALS`` decimals.

    The columns of ``NAMING_COLUMNS``, ``top_share`` and ``cut_value``,
    name a row by a setting's value, and keep it as the settings give it.
    """
    columns = [name for name in table.select_dtypes("float").columns if name not in NAMING_COLUMNS]
    return table.round(dict.fromkeys(columns, ROUNDED_DECIMALS))


def write_plot(folder: Path, file_name: str, figure: Figure) -> None:
    """Write one of the plots into the record as the PNG ``file_name``, at ``PLOT_DPI`` dots per inch."""
    figure.savefig(folder / file_name, dpi=PLOT_DPI)


def package_versions() -> dict:
    """Return the installed version of each runtime package pyproject.toml pins, by its name there."""
    return {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}


def write_run_facts(folder: Path, facts: dict) -> None:
    """Write the run facts, what is needed to repeat the experiment, as the record's readable ``run_facts.yaml``."""
    text = yaml.safe_dump(facts, sort_keys=False, allow_unicode=True)
    (folder / RUN_FACTS_FILE).write_text(text, encoding="utf-8")


def write_trials(folder: Path, trials: pd.DataFrame) -> None:
    """Write the table of trials, each trial's hyperparameters and score, as the record's ``trials.csv``, without the index."""
    trials.to_csv(folder / TRIALS_FILE, index=False)


def write_traceback(folder: Path, text: str) -> None:
    """Write the traceback of a failed experiment as the record's ``traceback.txt``, making the folder if need be."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TRACEBACK_FILE).write_text(text, encoding="utf-8")


def write_failed_outputs(folder: Path, failures: list[dict]) -> None:
    """Write the full traceback of each output of the evaluation that failed as the record's ``failed_outputs.txt``.

    ``failures`` is the list ``try_output`` filled, in the order the outputs
    failed: each traceback follows a line naming its output. The file is
    not ``traceback.txt``, which only a failed experiment has.
    """
    text = "".join(f"{failure['name']}:\n{failure['traceback']}\n" for failure in failures)
    (folder / FAILED_OUTPUTS_FILE).write_text(text, encoding="utf-8")


def flatten_settings(settings: dict, prefix: str = "") -> dict:
    """Return the settings with each setting of a section named by its section and its name, as in ``split.seed``.

    A section inside a section is named by both, as in
    ``treatment_settings.woe.n_buckets``. A list is kept whole as one value,
    and so is an empty section, under its own name. This is how the
    settings are logged to a run of the project's Snowflake experiment.
    """
    flat = {}
    for name, value in settings.items():
        if isinstance(value, dict) and value:
            flat |= flatten_settings(value, f"{prefix}{name}.")
        else:
            flat[prefix + name] = value
    return flat


def settings_hash(settings: dict) -> str:
    """Return the hash of the resolved settings: the SHA-256, in hex, of the settings as JSON with their names sorted.

    The names are sorted at every depth, so the order the settings file
    gives them in does not change the hash, and a date, as a split by dates
    gives, is taken as its text, such as ``2023-01-01``. The hash does not
    depend on the machine or the Python session, so two runs with the same
    resolved settings have the same hash.
    """
    text = json.dumps(settings, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_name(settings_path: str | Path, started: datetime) -> str:
    """Return the name of an experiment's run: its settings file's name, upper-cased, then its start time.

    The start time is written ``YYYYMMDD_HHMMSS``, as in
    ``DROP_INCOME_20261215_150427`` for ``experiments/drop_income.yaml``,
    so running the same settings file again never takes the name of an
    earlier run. The part before the start time is ``run_name_stem``.
    """
    return f"{run_name_stem(settings_path)}_{started.strftime('%Y%m%d_%H%M%S')}"


def run_name_stem(settings_path: str | Path) -> str:
    """Return the part of the name of a settings file's runs before their start time, as ``DROP_INCOME``.

    It is the settings file's name without ``.yaml``, upper-cased, as a
    plain Snowflake name: any character but a letter, a digit or an
    underscore becomes an underscore, and a name that would start with a
    digit starts with an underscore.
    """
    stem = re.sub(r"[^A-Z0-9_]", "_", Path(settings_path).stem.upper())
    return f"_{stem}" if stem[:1].isdigit() else stem


def logged_metric_name(metric: str, row_set: str) -> str:
    """Return the name a metric of a row set is logged under, ``<metric>_<row_set>``, such as ``auc_validation``.

    The record's all-rows metrics and the comparison table's columns are
    named by it.
    """
    return f"{metric}_{row_set}"


def all_rows_metrics(metrics: pd.DataFrame) -> dict:
    """Return the metrics of all the rows of each row set, the segment ``(all rows)``, named by metric and row set.

    ``metrics`` is the metrics table. A metric is named by
    ``logged_metric_name``, as in ``auc_validation``; with ``calibrate`` on,
    the metrics are the calibrated model's, under the same names. A missing
    metric, such as precision at a threshold no row reaches, is left out.
    These are the metrics logged to a run of the project's Snowflake
    experiment.
    """
    all_rows = metrics[(metrics["segment"] == ALL_ROWS) & metrics["value"].notna()]
    return {logged_metric_name(row.metric, row.row_set): float(row.value) for row in all_rows.itertuples()}
