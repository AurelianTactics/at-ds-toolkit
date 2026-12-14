"""Tuning: the plain random search, the tuner an experiment uses outside Snowflake.

A tuner is one function, handed to the experiment stage as an argument so
that it can be swapped: it takes a function from hyperparameters to a
score on the validation rows, the ranges, the number of trials, the
search, the seed and whether a higher score is better, and returns the
best hyperparameters and the table of trials. Snowflake's tuner, in the
Snowflake module, takes and returns the same.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd


def random_search(
    score: Callable[[dict], float],
    ranges: dict,
    trials: int,
    search: str,
    seed: int,
    higher_is_better: bool,
) -> tuple[dict, pd.DataFrame]:
    """Run ``trials`` trials of hyperparameters drawn at random from ``ranges``, and return the best and the table of trials.

    ``ranges`` maps each hyperparameter to tune to its range, a low and a
    high. A range of two integers gives integers, low and high included;
    any other range gives numbers drawn evenly between its low and high.
    The draws come from ``numpy.random.default_rng(seed)``, so the same
    ranges, number of trials and seed give the same trials. ``score``
    takes one trial's hyperparameters, as plain Python integers and
    numbers, and returns its score; the best trial is the one with the
    highest score, or the lowest when ``higher_is_better`` is False, and a
    tie goes to the earliest trial.

    Returns the best trial's hyperparameters as a dict, and the table of
    trials, one row per trial, in the order they ran:
    - ``trial``: the trial's number, from 1;
    - one column per hyperparameter, in the order of ``ranges``;
    - ``score``: the trial's score.

    Only ``search`` ``random`` is run: ``bayes`` raises a ValueError,
    since only Snowflake's tuner has a Bayesian search.
    """
    if search != "random":
        raise ValueError(
            f"The plain random search has no search {search!r}: only Snowflake's tuner has a Bayesian search, "
            "so give search 'random' outside Snowflake."
        )
    rng = np.random.default_rng(seed)
    rows = []
    for trial in range(1, trials + 1):
        hyperparameters = {name: _draw(rng, low, high) for name, (low, high) in ranges.items()}
        rows.append({"trial": trial, **hyperparameters, "score": float(score(hyperparameters))})
    table = pd.DataFrame(rows)
    best = table["score"].idxmax() if higher_is_better else table["score"].idxmin()
    return {name: rows[best][name] for name in ranges}, table


def _draw(rng: np.random.Generator, low, high) -> int | float:
    """One value drawn from the range from low to high: an integer, ends included, when both are integers, else a number."""
    if isinstance(low, int) and isinstance(high, int):
        return int(rng.integers(low, high, endpoint=True))
    return float(rng.uniform(low, high))
