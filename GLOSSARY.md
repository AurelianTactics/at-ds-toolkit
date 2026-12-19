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
Any column that is not the target. In an experiment, only the columns that its settings file lists as features.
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
Rows kept out of fitting a model, to score it or to choose between fits. The validation rows and the test rows of an experiment are both held-out rows.
_Avoid_: Holdout

**Training rows**:
The rows a model is fitted on.
_Avoid_: Train set, training set

**Validation rows**:
Held-out rows that an experiment may use to choose, such as when tuning hyperparameters.
_Avoid_: Validation set, dev set

**Test rows**:
Held-out rows that are only scored, and never used to choose anything inside an experiment.
_Avoid_: Test set

**Importance**:
How far a model's score falls when one feature's values are shuffled.
_Avoid_: Feature importance, split gain

**Built-in importance**:
What an algorithm itself reports about how much it used each feature in fitting on the training rows, such as LightGBM's gain and split counts. It is not the importance, which comes from shuffling.
_Avoid_: Native importance, model importance

**Decile**:
About one tenth of a row set's rows when they are put in order of their prediction: decile 1 holds the highest predictions and decile 10 the lowest. Rows with the same prediction are always in the same decile, so a decile can hold more or less than a tenth.
_Avoid_: Band, score band, tier

**Lift**:
The target rate of a group of rows over the baseline of their row set. A lift of 2 means the group holds twice the row set's share of the positive class.
_Avoid_: Uplift, gain

**Lift interval**:
The range the lift of a group of rows plausibly lies in, given how few or many rows the group has. The fewer the rows, the wider it is.
_Avoid_: Error bar, margin of error

**Top share**:
The rows with the highest predictions, down to a chosen share of a row set's rows, such as the top 10%. It stands for the leads that would be worked.
_Avoid_: Top k, cut

**Capture rate**:
The share of a row set's positive-class rows that are among its highest predictions, down to a chosen share of its rows.
_Avoid_: Recall @k, cumulative recall, hit rate

**Cumulative gains**:
The capture rate at every share of the rows, from the highest prediction down. A model no better than chance captures 10% of the positive class in the first 10% of the rows, 20% in the first 20%, and so on.
_Avoid_: Gains, gain chart

**Interaction**:
Two features that together say more about the target than either says alone.
_Avoid_: Synergy, feature cross, combined effect

### Training pipeline

**Training pipeline**:
The stages that turn raw data into a registered model.
_Avoid_: Workflow, flow, framework

**Project**:
The SQL, functions and settings files that belong to one model being built.
_Avoid_: Use case, workspace

**Stage**:
One separately runnable step of the training pipeline: pull, features, experiment or register. A Snowflake stage, a place that holds files, is always written in full.
_Avoid_: Process, phase

**Settings file**:
The file that holds the settings of one run of a stage. An experiment settings file may name one base file and hold only the settings that differ from it.
_Avoid_: Config file, parameter file

**Resolved settings**:
The settings an experiment runs with: its settings file's own, laid over its base file's when it names one, with a default filled in for each setting the file leaves out that has one.
_Avoid_: Merged settings, effective settings, filled settings

**Experiment**:
One fit and evaluation of a model, described by one settings file and made to try one hypothesis. A Snowflake experiment, a group of runs, is always written in full, and an experiment appears in one as a run.
_Avoid_: Run, job

**Experiment batch**:
A set of experiments run one after another, where an experiment that fails does not stop the ones after it.
_Avoid_: Sweep, grid

**Record**:
Everything an experiment writes about itself: its resolved settings, metrics, plots, model and log.
_Avoid_: Artifacts, results folder

**Main metric**:
The one metric an experiment's settings file names to judge it by, read first in its log, in an experiment batch's closing table and in the comparison table. It is always a metric for which higher, or lower, is better.
_Avoid_: Target metric, primary metric, objective

**Key metrics**:
The few metrics of an experiment read first for each row set: the AUC, the lift and the capture rate at each top share it asks for, the baseline, and the target rate rises.
_Avoid_: Summary metrics, headline metrics

**Comparison table**:
One table with a row per run of a project's Snowflake experiment, giving each run's hypothesis, algorithm, status and all-rows metrics, best first.
_Avoid_: Leaderboard, results table

**Refresh**:
Running the pull, features and experiment stages again on newer data.
_Avoid_: Retrain

**End-to-end run**:
One job that runs the pull, features and experiment stages in order, each from its own settings file, and stops at the first failure. Given a folder of experiment settings files in place of one, it runs them as an experiment batch on the one pull. The register stage is never part of one.
_Avoid_: Full pipeline, workflow

**Snowflake module**:
The one module of the training pipeline that imports Snowflake, holding every Snowflake call as a plain function.
_Avoid_: Client, adapter, backend

**Job entry**:
The one script a job of the training pipeline runs: it calls the Snowflake module to read and to log, and a stage function between.
_Avoid_: Main, runner

**Submit command**:
The command the owner runs on their own machine to send a project and a stage's settings file to Snowflake as a job.
_Avoid_: Launcher, deploy script

**Row set**:
One of the three groups an experiment's rows are assigned to: the training rows, the validation rows or the test rows.
_Avoid_: Partition, fold, subset

**Treatment**:
A change made to a dataset's values before a model sees them.
_Avoid_: Preprocessing, cleaning, transform

**Treatment step**:
One named treatment whose values are learned from the training rows and then applied to any rows.
_Avoid_: Transformer, preprocessor

**WoE model**:
A model whose score for a row is the log odds of the baseline plus the sum, over the features, of the weight of evidence of the row's level.
_Avoid_: Naive Bayes, WoE baseline

**IV model**:
A WoE model in which each feature's weight of evidence is multiplied by that feature's share of the total information value.

**Scorecard**:
A logistic regression on weight of evidence, written out as points for each level of each feature.
_Avoid_: Points model, score table

**Tuning**:
Searching for the hyperparameters that score best on the validation rows.
_Avoid_: Hyperparameter search, optimisation, sweep

**Trial**:
One fit made while tuning the hyperparameters of an experiment.
_Avoid_: Iteration, tuning run

**Calibration**:
A final adjustment that makes a model's predicted probabilities match the target rates actually seen.
_Avoid_: Recalibration, probability scaling

**Base model**:
The fitted model inside a calibrated experiment's model, as it was before its calibration.
_Avoid_: Base estimator, uncalibrated model, inner model

**Expected calibration error (ECE)**:
The average gap between the mean prediction and the target rate of each decile, weighted by the deciles' row counts. At 0, every decile's predictions match its target rate.
_Avoid_: Calibration gap, calibration score

**Hyperparameter**:
An argument of an algorithm that is chosen before fitting, by the owner or by tuning, and not learned from the data.
_Avoid_: Parameter, model argument, knob

### Data safety

**Data science database**:
The one database the training pipeline may write to: every table, Snowflake stage, Snowflake experiment and model it makes is in it.
_Avoid_: Sandbox, scratch database, DS database

**Source table**:
A table that holds data the training pipeline did not make, which a pull's SQL reads. The pipeline only ever reads it.
_Avoid_: Raw table, production table, upstream table

**Job rule**:
A fixed rule that a job of the training pipeline must pass before it reads or writes on Snowflake, such as the overwrite rule. A guardrail is passed before code is merged; a job rule is passed each time a job runs.
_Avoid_: Safety check, guard

**Grant check**:
The job rule that reads the grants of the role a project's jobs run as against what the project needs, and reports each missing grant and each grant beyond the list. The check_grants command runs it, and the submit command before every job. It is a job rule, not the barrier: the role's grants are (ADR 0008).
_Avoid_: Grants audit, permission check

**Missing grant**:
A grant the project needs that the role does not hold, such as SELECT on a source table the pull reads. The grant check prints it; it does not stop the submit command, as the job fails by itself and says so.
_Avoid_: Absent grant, lacking privilege

**Beyond the list**:
Said of a grant the role holds that is not on the agreed list of the grants script, such as INSERT on a source table or any role granted to it. The grant check prints it, with why, and the submit command stops at one.
_Avoid_: Extra grant, excess privilege, over-grant

**Table stamp**:
The note the training pipeline leaves on each table it writes, saying which project, stage and settings file wrote it. A table is only ever replaced by the settings file its table stamp names.
_Avoid_: Tag, label, mark, table comment

**Kept table**:
A table of the pull or the features stage that outlives the job that wrote it: written under `keep_rows: tables`, as a transient table with a table stamp, it lasts until the user drops it.
_Avoid_: Permanent table, saved table

**Transient table**:
The Snowflake table type a kept table is written as. It lasts until it is dropped, as any table does; once dropped or replaced, its rows are gone within a day and cannot be brought back, only pulled again.
_Avoid_: Temporary table, which is another type

**Temporary table**:
The Snowflake table type the pull's and the features stage's tables are written as under `keep_rows: temporary_tables`. Snowflake removes it when the job's session ends, so no script drops it, and it has no table stamp.
_Avoid_: Scratch table, transient table, which is another type

**Try**:
An end-to-end run made to see what a project's settings files give, under `keep_rows: temporary_tables` or `none`, so that no table outlives it, and often on a small subset that the pull's `limit_rows` takes.
_Avoid_: Trial, which is a fit made while tuning; dry run, test run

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
A choice the owner makes about how something is run, named for where it is made: a notebook setting at the top of a notebook, or a pull, features or experiment setting in that stage's settings file. A notebook setting is about how the dataset is read, such as the target, the key or the date columns, and one the owner leaves unset is filled from the guessed kinds, where a kind can stand for it.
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
