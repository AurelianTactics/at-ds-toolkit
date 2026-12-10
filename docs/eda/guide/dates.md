# `dates`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `date_summary`

**What it is**

One row per date column: how many dates it has and how many are missing, its earliest and latest date, its quartiles and mean as `describe` gives them, the days from first to last, the distinct days, and whether it holds times of day. It answers "are these the dates I expect, before I read anything else?"

**What to look for**

- A `min` or `max` outside the range the data should cover: a date far in the past such as 1900-01-01, or far in the future such as 9999-12-31, often stands for missing [sentinel]. A date after the data was pulled is an error.
- A `pct_missing` you did not expect. Some dates are missing by design, such as the date of an update that never happened: the demo's `last_updated` is missing for 59.8% of customers, those never updated.
- An `n_days` far below `span_days`: the dates bunch on a few days, such as a load date written on every row, or the first of each month.
- A `mean` or `50%` far from the middle of `min` and `max`: most dates sit at one end, such as a table that grew fast lately.
- `has_times`: False means the column holds days only, so two of its values are equal when they fall on the same day. True means they must match to the second.
- In the demo data, `signup_date` has no missing dates and runs from 1 January 2019 to 29 December 2024, on 1,955 distinct days, with times of day.

**Traps**

- One bad date moves `min`, `max` and `span_days` all at once, and the mean with them; the quartiles barely move. Compare the quartiles with the ends.
- The mean and the percentiles are to the second, rounded down; `describe` itself would give them to the nanosecond.
- A date column read as text is not a date column, so it is not in the table: parse it first, such as with `pd.to_datetime`.
- `has_times` True can come from a single value; the column may be days only but for a few rows.

**Read more**

- [pandas: `DataFrame.describe`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html), the statistics this table follows.
- [Wikipedia: Quartile](https://en.wikipedia.org/wiki/Quartile)
- [Wikipedia: Sentinel value](https://en.wikipedia.org/wiki/Sentinel_value)

What it shows and returns: [`date_summary` in the function catalogue](../functions/dates.md#date_summary).

## `plot_counts_over_time`

**What it is**

Counts the rows in each period of a date column, such as each month, and draws the counts as a line, one per segment when a `segment` is given. It answers "when were the rows recorded, and how evenly?"

**What to look for**

- A gap, periods at or near 0: a feed that stopped, or files not loaded.
- A spike: a load run twice, a backfill, or a real event. `duplicate_keys` finds repeats.
- A trend, a steady rise or fall: growth, or old rows deleted. The demo data has none, at about 70 signups a month.
- A pattern that repeats, such as a dip each December [seasonality].
- With a `segment`, a line that starts, stops or changes its share: a level added or retired.

**Traps**

- The period changes what is visible: by day the demo data has 235 days with no signups, noise rather than gaps; by year a gap of a few weeks would vanish. Try more than one.
- The first and last periods may be partly covered: data that ends on 10 March gives a March that looks like a fall.
- Rows with a missing date are in no period; read the printed count of them.

**Read more**

- [Wikipedia: Time series](https://en.wikipedia.org/wiki/Time_series)
- [Wikipedia: Seasonality](https://en.wikipedia.org/wiki/Seasonality)
- [pandas: `Series.dt.to_period`](https://pandas.pydata.org/docs/reference/api/pandas.Series.dt.to_period.html)
- [polars: `Expr.dt.truncate`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.dt.truncate.html)

What it shows and returns: [`plot_counts_over_time` in the function catalogue](../functions/dates.md#plot_counts_over_time).

## `plot_target_rate_over_time`

**What it is**

Gives the target rate of the rows in each period of a date column, such as each month, as a line over the baseline, with the rows of each period as bars below it. It answers "does the target rate move with the calendar, and should a model be checked on later rows than it learned from?"

**What to look for**

- A trend, a steady rise or fall: the world, or the customers, changing. A model learned on the earlier rows will be wrong by the drift on the later ones.
- A step, the rate moving to a new level and staying there: a change of definition, of product or price, of how the target is recorded, or of which rows are kept. Find out what happened on that date before using rows from both sides.
- A drop in the last periods: often rows whose target is not known yet, such as customers who signed up too recently to have churned. They are not a fall in the rate; leave out the periods too recent to have a known target.
- Any of these is a reason to validate a model by time: learn on the earlier periods and test on the later ones, not on a random split, which mixes the periods and hides the drift.
- In the demo data, the monthly rate wanders between 0.136 and 0.348 around the baseline of 0.232, with no trend: about 70 rows a month gives that much noise.

**Traps**

- A period with few rows swings by chance; read its bar before its rate. A rate of 0 or 1 over a handful of rows means little.
- A gap in the line is a period with no rows, not a rate of 0.
- The period changes what is visible: by day almost every rate is noise; by year a step is smoothed into a slope. Try more than one.
- The baseline includes rows with a missing date, which are in no period; read the printed counts of rows left out.
- The first and last periods may be partly covered, and hold few rows.

**Read more**

- [Wikipedia: Concept drift](https://en.wikipedia.org/wiki/Concept_drift), the target's relationship to the data changing over time.
- [scikit-learn: Time Series Split](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split), validating on later rows than those learned from.
- [Wikipedia: Base rate](https://en.wikipedia.org/wiki/Base_rate), the share each period's rate is read against.

What it shows and returns: [`plot_target_rate_over_time` in the function catalogue](../functions/dates.md#plot_target_rate_over_time).
