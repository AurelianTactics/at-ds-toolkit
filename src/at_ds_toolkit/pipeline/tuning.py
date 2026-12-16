"""Tuning: the plain random search, the tuner an experiment uses outside Snowflake.

A tuner is one function, handed to the experiment stage as an argument so
that it can be swapped: it takes a function from hyperparameters to a
score on the validation rows, the ranges, the number of trials, the
search, the seed and whether a higher score is better, and returns the
best hyperparameters and the table of trials. Snowflake's tuner, in the
Snowflake module, takes and returns the same.

The plain parts of Snowflake's tuner are here too, so that CI tests them
with no connection: the ranges turned into its search space
(``tuner_search_space``), a trial's drawn values turned into the
hyperparameters the score function is handed (``tuner_trial``), and its
results turned into the best hyperparameters and the table of trials
(``tuner_outputs``).
"""

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

# The name each trial of Snowflake's tuner reports its score under, and so its column in the tuner's results.
TUNER_SCORE = "score"
# The start of the name of the column of the tuner's results that holds a drawn hyperparameter, as config/num_leaves.
TUNER_CONFIG_PREFIX = "config/"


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
    return _best_and_table(rows, ranges, higher_is_better)


def tuner_search_space(ranges: dict, search: str) -> dict:
    """Return the search space Snowflake's tuner draws ``ranges`` from, as plain tuples.

    Each hyperparameter maps to the tuner's sampling function, by name, and
    the two values it is called with. With ``search`` ``random``, a range of
    two integers is ``("randint", low, high + 1)``, because the tuner's
    ``randint`` leaves out its upper end and the plain random search
    includes the high; any other range is ``("uniform", low, high)``. With
    ``search`` ``bayes``, every range is ``("uniform", low, high)``,
    because the tuner's Bayesian search takes only uniform ranges: a
    hyperparameter whose range is two integers is rounded inside the trial
    (``tuner_trial``).
    """
    space = {}
    for name, (low, high) in ranges.items():
        if search == "random" and _is_integer_range(low, high):
            space[name] = ("randint", low, high + 1)
        else:
            space[name] = ("uniform", low, high)
    return space


def tuner_trial(drawn: dict, ranges: dict) -> dict:
    """Return the hyperparameters one trial of Snowflake's tuner hands the score function, from the values it drew.

    A hyperparameter whose range is two integers is rounded to the nearest
    integer, a half rounded up, since the Bayesian search draws it as a
    number; any other is a number. Both are plain Python integers and
    numbers, as the plain random search hands over.
    """
    trial = {}
    for name, (low, high) in ranges.items():
        if _is_integer_range(low, high):
            trial[name] = math.floor(drawn[name] + 0.5)
        else:
            trial[name] = float(drawn[name])
    return trial


def tuner_outputs(results: pd.DataFrame, ranges: dict, higher_is_better: bool) -> tuple[dict, pd.DataFrame]:
    """Return the best hyperparameters and the table of trials from the table of results of Snowflake's tuner.

    ``results`` has one row per trial, with the score each trial reported
    as ``score`` and each drawn value as ``config/<hyperparameter>``, beside
    columns of the tuner's own, which are left out. The table of trials has
    the columns of the plain random search's, one row per trial in the
    order of ``results``: ``trial``, from 1; one column per hyperparameter,
    in the order of ``ranges``, as the trial handed it to the score function
    (``tuner_trial``), so rounded when its range is two integers; and
    ``score``. The best trial is picked as the plain random search picks
    it: the highest score, or the lowest when ``higher_is_better`` is
    False, a tie going to the earliest trial.
    """
    rows = []
    for trial, (_, result) in enumerate(results.iterrows(), start=1):
        drawn = {name: result[TUNER_CONFIG_PREFIX + name] for name in ranges}
        rows.append({"trial": trial, **tuner_trial(drawn, ranges), "score": float(result[TUNER_SCORE])})
    return _best_and_table(rows, ranges, higher_is_better)


def _best_and_table(rows: list[dict], ranges: dict, higher_is_better: bool) -> tuple[dict, pd.DataFrame]:
    """The best trial's hyperparameters and the table of trials, from one dict per trial; a tie goes to the earliest."""
    table = pd.DataFrame(rows)
    best = table["score"].idxmax() if higher_is_better else table["score"].idxmin()
    return {name: rows[best][name] for name in ranges}, table


def _draw(rng: np.random.Generator, low, high) -> int | float:
    """One value drawn from the range from low to high: an integer, ends included, when both are integers, else a number."""
    if _is_integer_range(low, high):
        return int(rng.integers(low, high, endpoint=True))
    return float(rng.uniform(low, high))


def _is_integer_range(low, high) -> bool:
    """Whether the range from low to high is of two integers, so it gives integers."""
    return isinstance(low, int) and isinstance(high, int)
