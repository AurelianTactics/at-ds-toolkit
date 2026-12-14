"""Training pipeline: the stages that turn a table into a fitted, evaluated model and its record.

Pandas only (ADR 0001), and no module here but the Snowflake one imports
Snowflake (ADR 0005): the stage functions take resolved settings and
DataFrames, and write a record to a local folder. Uses the pandas EDA
package's rules for targets and levels, so every area agrees.
"""

from .settings import check_experiment_settings, read_settings

__all__ = [
    "check_experiment_settings",
    "read_settings",
]
