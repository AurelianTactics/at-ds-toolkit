# to_do.md

## progressive discloser
* eda versus other things
* pandas versus ploars knowelege. duplicate pandas into ploars for eda
- **pandas is the reference.** The owner knows pandas well and polars little. Where the two differ, make the polars version behave like pandas if that is simple.

## Adding an EDA function

1. Write it in `pandas_eda.py`.
2. Write the mirror in `polars_eda.py`, with the same name and arguments.
3. Test each on hand-built DataFrames that include edge cases (empty, all missing, constant, single row, mixed types). Plot functions get a smoke test only.
4. Add a parity test that feeds the same data to both modules.
5. Add a cell for it to `notebooks/eda_demo.ipynb`.