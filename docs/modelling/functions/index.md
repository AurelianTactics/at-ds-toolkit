# Modelling function catalogue

Every public modelling function, grouped by topic module (`src/at_ds_toolkit/modelling/<topic>.py`). The package is pandas only. Call them through the package:

```python
from at_ds_toolkit import modelling
```

For the rules and the steps for adding a function, see the [modelling index](../index.md).

**Display form.** As in the EDA packages (see [the EDA function catalogue](../../eda/functions/index.md)): a function below that shows its table "in display form" shows it with every float rounded to 3 decimals, and with no index column added to a plain 0..n index. The table it returns keeps full precision.

**Shown whole.** As in the EDA packages: a function below that shows a table shows it whole, every row and every column, whatever pandas' display limits are set to, and leaves the limits as they were.

**Target.** Every function takes a binary `target` by the rules of the EDA function `target_rate_table`: 0/1 or True/False, with 1/True the positive class; any other target raises `ValueError` naming it. Rows with a missing target are left out. A target with a single class among the rows left raises `ValueError` saying a model needs both classes.

**Features.** Features are columns other than the target; date columns are never features. An unknown column, or a named column that cannot be a feature, raises `ValueError` naming it.

**Rows.** Every function uses the rows it is given and does not sample; sampling happens in the notebook, where it is visible. It fits its models, shows and returns its table, and keeps nothing.

Each topic module has one page, with one entry per function: its signature, then what it shows and returns.

## [`quick_models`](quick_models.md)

- [`best_single_splits`](quick_models.md#best_single_splits): for each numeric feature, the one threshold that best separates the classes, with the rows and the target rate on each side.
- [`quick_importance`](quick_models.md#quick_importance): one LightGBM model, a random forest by default, scored by AUC on held-out rows; for each feature, how far that AUC drops when its values are shuffled, beside a column of random noise.
- [`top_feature_pairs`](quick_models.md#top_feature_pairs): one small tree for every pair of features, scored on held-out rows; the pairs whose AUC gains most over the better of their two features alone, top n shown.
