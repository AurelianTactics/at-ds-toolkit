"""EDA functions for polars DataFrames, one topic module per kind of output.

Mirrors the pandas_eda package: same topic modules, same function names, same
arguments (see ADR 0001). Where polars and pandas differ, these functions follow
pandas, and summaries are returned as pandas DataFrames.
"""

from .correlations import plot_association_heatmap, plot_correlation_heatmap, top_associations, top_correlations
from .dates import plot_counts_over_time, plot_target_rate_over_time
from .distributions import plot_categorical_distributions, plot_numeric_distributions
from .findings import findings
from .missing import missing_summary, top_missing_together
from .overview import downcast, duplicate_keys, guess_column_kinds, overview
from .pii import screen_pii
from .summaries import categorical_summary, cross_table, level_counts, numeric_summary, similar_levels
from .target import (
    plot_numeric_by_target,
    plot_target_rate_by_segment,
    rank_features,
    target_rate_by_segment,
    target_rate_table,
    target_summary,
    woe_table,
)
from .text import nmf_topics, text_length_summary, top_ngrams, top_tfidf

__all__ = [
    "screen_pii",
    "overview",
    "duplicate_keys",
    "guess_column_kinds",
    "downcast",
    "findings",
    "missing_summary",
    "top_missing_together",
    "numeric_summary",
    "categorical_summary",
    "level_counts",
    "cross_table",
    "similar_levels",
    "top_correlations",
    "plot_correlation_heatmap",
    "top_associations",
    "plot_association_heatmap",
    "plot_numeric_distributions",
    "plot_categorical_distributions",
    "plot_counts_over_time",
    "plot_target_rate_over_time",
    "target_summary",
    "plot_numeric_by_target",
    "target_rate_table",
    "target_rate_by_segment",
    "plot_target_rate_by_segment",
    "rank_features",
    "woe_table",
    "text_length_summary",
    "top_ngrams",
    "top_tfidf",
    "nmf_topics",
]
