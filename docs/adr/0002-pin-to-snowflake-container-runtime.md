# Pin Python and packages to the Snowflake Container Runtime

The toolkit is used in Snowflake notebooks (Container Runtime 3.1, CPU image, Python 3.12) as well as locally, so Python is fixed at 3.12 and every runtime package is pinned with `==` to the version that runtime ships: pandas 2.3.3, numpy 2.3.5, polars 2.1.0, scikit-learn 1.9.1, scipy 1.15.3, seaborn 0.13.2, matplotlib 3.11.2, ipython 9.19.1, lightgbm 4.7.0. What is tested locally is then what runs in Snowflake, and installing the toolkit there replaces none of Snowflake's own packages. We chose this over pinning the newest releases (pandas 3 would replace Snowflake's pandas and could break its packages) and over loose version ranges (tests would no longer run on the versions used in Snowflake).

## Consequences

- The code is written against pandas 2, not pandas 3. pandas 2.3.3's behaviour is the reference.
- The pins move only when Snowflake upgrades its runtime, all together, with the test suite re-run on the new versions. Snowflake publishes a package list only for its newest release, on its [Container Runtime 3 page](https://docs.snowflake.com/en/developer-guide/container-runtime/version-3), so a move compares every pin with that list. The pins moved from runtime 3.0 to 3.1 in December 2026: polars from 2.0.0 to 2.1.0 and ipython from 9.17.1 to 9.19.1.
- lightgbm 4.7.0 brings in narwhals as a dependency of its own, so narwhals appears in the lock file. The toolkit never imports it: ADR 0001's choice of plain pandas and plain polars over a shared layer stands.
- snowflake-ml-python is pinned to 2.10.0, the version runtime 3.1 ships, for the training pipeline's Snowflake calls. Its own dependencies are not pinned, so the lock file may hold a newer one than the runtime ships: snowflake-snowpark-python 1.60.0 against the runtime's 1.55.3 in December 2026. snowflake-ml-python 2.10.0 accepts the runtime's, so installing the toolkit in Snowflake replaces neither.
- Development tools (pytest, pytest-xdist, notebook, ruff) are not in Snowflake and are pinned to their current versions.
