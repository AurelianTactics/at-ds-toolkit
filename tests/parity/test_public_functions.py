"""The pandas and polars packages offer the same public functions (the mirror rule, ADR 0001)."""

import inspect

import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


def test_both_packages_list_the_same_public_functions():
    assert sorted(pandas_eda.__all__) == sorted(polars_eda.__all__)


@pytest.mark.parametrize("package", [pandas_eda, polars_eda], ids=["pandas_eda", "polars_eda"])
def test_all_lists_exactly_the_functions_the_package_offers(package):
    offered = [
        name
        for name, value in vars(package).items()
        if inspect.isfunction(value) and not name.startswith("_")
    ]

    assert sorted(package.__all__) == sorted(offered)
