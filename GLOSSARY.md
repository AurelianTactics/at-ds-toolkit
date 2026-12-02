# Data Science Toolkit

Reusable helpers for data science work, called from notebooks. The first area is exploratory data analysis (EDA) of a single tabular dataset.

## Language

### Outputs

**Summary**:
A small table that describes a dataset, with one row per column or per pair of columns.
_Avoid_: Report, stats table, profile

**Plot**:
A drawn figure that shows the shape of a column or the relationship between columns.
_Avoid_: Chart, graph, viz

**Overview**:
The first-look facts about a dataset as a whole: its size, its column types, and its duplicate rows.
_Avoid_: Info, description

### Data

**Missing**:
A value that is absent: a null, a NaN, or a sentinel the caller has named.
_Avoid_: NA, null, empty, blank

**Sentinel**:
A real-looking value that a dataset uses to stand for missing, such as -999 or an empty string.
_Avoid_: Placeholder, magic value

**Duplicate row**:
A row that matches an earlier row in every column.

**Numeric column**:
A column of integers or floats.
_Avoid_: Continuous column, number column

**Categorical column**:
A column of strings, categories, or booleans.
_Avoid_: Discrete column, text column, object column

**Target**:
The column an analysis is trying to explain or predict.
_Avoid_: Label, outcome, y, response

**Feature**:
Any column that is not the target.
_Avoid_: Predictor, variable, x

### Quality

**Parity**:
The pandas and polars versions of a function giving the same summary for the same data.
_Avoid_: Equivalence, consistency
