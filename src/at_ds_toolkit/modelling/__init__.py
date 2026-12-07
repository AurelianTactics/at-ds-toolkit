"""Quick models for pandas DataFrames: small models fitted to describe the data, then thrown away.

Pandas only, with no polars mirror (ADR 0001): the polars EDA notebooks
pass these functions a pandas sample. Uses the pandas EDA package's rules
for targets, levels and display form, so both areas agree.
"""

from .quick_models import best_single_splits, quick_importance, top_feature_pairs

__all__ = [
    "best_single_splits",
    "quick_importance",
    "top_feature_pairs",
]
