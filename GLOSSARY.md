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

**Cross table**:
A table of two columns' levels against each other, with one cell per pair of levels.
_Avoid_: Crosstab, contingency table, pivot

### Data

**Missing**:
A value that is absent: a null, a NaN, or a sentinel the caller has named.
_Avoid_: NA, null, empty, blank

**Sentinel**:
A real-looking value that a dataset uses to stand for missing, such as -999 or an empty string.
_Avoid_: Placeholder, magic value

**Duplicate row**:
A row that matches an earlier row in every column.

**Key**:
A column, or several columns taken together, meant to identify each row.
_Avoid_: ID, identifier, primary key

**Duplicate key**:
A value of a key that more than one row has.

**Numeric column**:
A column of integers or floats.
_Avoid_: Continuous column, number column

**Categorical column**:
A column of strings, categories, or booleans.
_Avoid_: Discrete column, object column

**Text column**:
A column of strings that holds free-form writing, such as a note or a narrative. Only the caller says that a column is one; to anything not told so, it is a categorical column.
_Avoid_: Free-text column, narrative column, document column

**Date column**:
A column of dates, or of dates with times.
_Avoid_: Datetime column, time column, timestamp column

**Period**:
A span of the calendar that rows are counted in: a day, week, month, quarter or year.
_Avoid_: Frequency, interval, time bucket

**Target**:
The column an analysis is trying to explain or predict.
_Avoid_: Label, outcome, y, response

**Feature**:
Any column that is not the target.
_Avoid_: Predictor, variable, x

**Class**:
One value of the target. A binary target has two classes, and the one being counted is the positive class.
_Avoid_: Level (of the target), label value

**Level**:
One group of a column's rows: a distinct value of the column, one bucket of a numeric column, or the rest of its values taken together.
_Avoid_: Category, value, bin

**Bucket**:
A range of values of a numeric column, used to treat it as a set of levels.
_Avoid_: Bin, band, interval

**Target rate**:
The share of a group's rows whose target is the positive class.
_Avoid_: Target score, hit rate, conversion

**Segment**:
One level of the feature that a table is split by, so that each other feature can be compared across it.
_Avoid_: Split, slice, group

### Text

**N-gram**:
A run of n words in a row in a value of a text column: a single word, a pair of words, and so on.
_Avoid_: Token, term, phrase

**Topic**:
A group of n-grams that tend to appear together in the values of a text column, found by a model and not named by the owner.
_Avoid_: Theme, cluster

### Privacy

**PII column**:
A column whose values could identify a person, such as a name, email, phone number or date of birth. Only the owner decides that a column is one.
_Avoid_: Sensitive column, personal column

**Mask**:
To replace each distinct value of a column with a stand-in that hides it, while keeping which rows share a value and which are missing.
_Avoid_: Anonymize, obfuscate, redact, hash

**Clear**:
To make every value of a column missing, while keeping the column itself.
_Avoid_: Null out, blank, wipe

### Quality

**Parity**:
The pandas and polars versions of a function giving the same summary for the same data.
_Avoid_: Equivalence, consistency
