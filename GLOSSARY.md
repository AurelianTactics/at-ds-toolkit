# Data Science Toolkit

Reusable helpers for data science work, called from notebooks. The first area is exploratory data analysis (EDA) of a single tabular dataset.

An _Avoid_ word is a breach only when prose uses it to name that term's concept; identifiers, library names and the word's other meanings are fine.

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

### Findings

**Finding**:
Something of note about a column, or about a pair of columns, that a data check found, for the owner to look at first.
_Avoid_: Flag, alert, warning, issue

**Data check**:
A fixed rule that looks for one kind of finding and gives the same findings for the same data.
_Avoid_: Test, validation, rule

**Constant column**:
A column with a single distinct non-missing value.
_Avoid_: Single-valued column, zero-variance column

### Data

**Missing**:
A value that is absent: a null, a NaN, or a sentinel the caller has named.
_Avoid_: NA, null, empty, blank

**Sentinel**:
A real-looking value that a dataset uses to stand for missing, such as -999 or an empty string.
_Avoid_: Placeholder, magic value

**Outlier**:
A value of a numeric column far outside the middle half of its values: more than 1.5 times the interquartile range below the first quartile or above the third. An outlier is not always an error; a skewed column has many.
_Avoid_: Anomaly, extreme value

**Duplicate row**:
A row that matches an earlier row in every column.

**Duplicate column**:
A column that holds the same values, and is missing in the same rows, as an earlier column of the same kind.
_Avoid_: Copied column, redundant column

**Key**:
A column, or several columns taken together, meant to identify each row.
_Avoid_: ID, identifier, primary key

**Duplicate key**:
A value of a key that more than one row has.

**Kind**:
What a column is taken to be: numeric, categorical, date, text or key. Each column has one kind, guessed from its dtype and values unless the caller says.
_Avoid_: Type, semantic type, role

**Numeric column**:
A column of integers or floats.
_Avoid_: Continuous column, number column

**Correlation**:
How far two numeric columns rise and fall together, from -1 to 1.
_Avoid_: Relationship, dependence

**Association**:
How strongly two columns of any kind go together, from 0 to 1, with no direction. Measured as Cramér's V of the cross table of their levels.
_Avoid_: Link, strength of relationship

**Categorical column**:
A column of strings, categories, or booleans.
_Avoid_: Discrete column, object column

**Text column**:
A column of strings that holds free-form writing, such as a note or a narrative. Which columns are text columns is guessed from their values, unless the caller says. To anything not told that a column is one, it is a categorical column.
_Avoid_: Free-text column, narrative column, document column

**Date column**:
A column of dates, or of dates with times.
_Avoid_: Datetime column, time column, timestamp column

**Period**:
A span of the calendar that rows are counted in: a day, week, month, quarter or year.
_Avoid_: Frequency, interval, time bucket

**Calendar part**:
A piece of a date that comes round again, such as its day of the week or its month of the year. A period happens once; a calendar part repeats.
_Avoid_: Date part, cycle, seasonality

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

**Rare level**:
A level held by less than a chosen share of rows (1% unless the caller says).
_Avoid_: Small level, minor category

**Bucket**:
A range of values of a numeric column, used to treat it as a set of levels.
_Avoid_: Bin, band, interval

**Target rate**:
The share of a group's rows whose target is the positive class.
_Avoid_: Target score, hit rate, conversion

**Baseline**:
The target rate of all rows with a known target, the number every other target rate is read against.
_Avoid_: Base rate, prior, average rate

**Weight of evidence (WoE)**:
A score for one level of a feature: the log of the level's share of the positive class's rows over its share of the other class's rows. Above 0, the level leans towards the positive class.
_Avoid_: Evidence weight, log odds

**Information value (IV)**:
A score for a whole feature: how far apart its levels' shares of the two classes are, summed over the levels. The higher it is, the better the feature separates the classes.
_Avoid_: Info value, predictive power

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

### Modelling

**Quick model**:
A small model fitted to describe the data, and thrown away, not kept to make predictions.
_Avoid_: Baseline model, toy model, prototype model

**Held-out rows**:
Rows kept out of fitting a model and used only to score it.
_Avoid_: Test set, validation set, holdout

**Importance**:
How far a model's score falls when one feature's values are shuffled.
_Avoid_: Feature importance, split gain

**Interaction**:
Two features that together say more about the target than either says alone.
_Avoid_: Synergy, feature cross, combined effect

### Privacy

**PII column**:
A column whose values could identify a person, such as a name, email, phone number or date of birth. Only the owner decides that a column is one.
_Avoid_: Sensitive column, personal column

**Mask**:
To replace each distinct value of a column with a stand-in that hides it, while keeping which rows share a value, which are missing and which hold a sentinel.
_Avoid_: Anonymize, obfuscate, redact, hash

**Clear**:
To make every value of a column missing, while keeping the column itself.
_Avoid_: Null out, blank, wipe

### Memory

**Downcast**:
To store a column in a smaller dtype that holds exactly the same values.
_Avoid_: Shrink, compress, reduce

### Notebooks

**Setting**:
A choice the owner makes at the top of a notebook about how its dataset is read, such as the target, the key or the date columns. A setting the owner leaves unset is filled from the guessed kinds, where a kind can stand for it.
_Avoid_: Parameter, option, config

**Demo notebook**:
A notebook whose settings are filled in for the demo data, with notes on what its outputs show.
_Avoid_: Example notebook, sample notebook, tutorial

**Blank notebook**:
A notebook whose settings are left for the owner to fill in for a dataset of their own.
_Avoid_: Template, starter notebook

### Quality

**Parity**:
The pandas and polars versions of a function giving the same summary for the same data.
_Avoid_: Equivalence, consistency

**Guardrail**:
An automated test or tool run that code must pass before it is merged: the linter, the formatter and the test suite.
_Avoid_: Check, gate
