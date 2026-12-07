"""The modelling package lists its public functions in __all__, which the notebooks and docs tests read."""

import inspect

from at_ds_toolkit import modelling


def test_all_lists_exactly_the_functions_the_package_offers():
    offered = [
        name
        for name, value in vars(modelling).items()
        if inspect.isfunction(value) and not name.startswith("_")
    ]

    assert sorted(modelling.__all__) == sorted(offered)
