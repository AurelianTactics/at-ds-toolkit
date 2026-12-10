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

## `calendar_counts`

**What it is**

Counts each date column's rows by day of the week, by month of the year and by year, every level listed, with each count also as a percent of the column's rows that have a date. It answers "on which days, in which months and in which years were the rows recorded?"

**What to look for**

- A day of the week with few rows or none, such as nothing at weekends: rows entered by staff on working days, or a batch that runs on one day. Each day holds about 14% when rows fall evenly.
- A month that stands out, about 8% each when even: a season, a yearly campaign, or a month whose data is missing.
- A year with few rows or none between others: a gap in the data. A first or last year with few rows is often partly covered.
- Years after today, or long before the business began: dates that are wrong, or sentinels such as `1900-01-01`.
- In the demo data, `signup_date` is spread evenly over the days, the months and the years 2019 to 2024; `last_updated` runs on to 2026, with few rows in its last two years.

**Traps**

- A percent is of the rows that have a date: read the printed count of rows left out before comparing columns.
- A year is counted whole: a first or last year partly covered looks like a fall. `plot_counts_over_time` shows where in the year the rows stop.
- With times of day, a date is the day of its own time zone, or of none: a row recorded late in the evening in one zone may fall on the next day in another.
- A date written as text is not a date column: parse it first.

**Read more**

- [Wikipedia: Seasonality](https://en.wikipedia.org/wiki/Seasonality)
- [pandas: `Series.dt.dayofweek`](https://pandas.pydata.org/docs/reference/api/pandas.Series.dt.dayofweek.html)
- [polars: `Expr.dt.weekday`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.dt.weekday.html)

What it shows and returns: [`calendar_counts` in the function catalogue](../functions/dates.md#calendar_counts).

## `days_between`

**What it is**

Compares two date columns of each row, a first, such as when a row was inserted, and a second, such as when it was last updated, and counts the rows in fixed levels: the second missing, the same as the first, before it, or later by whole days in buckets. It answers "how often are rows updated after they are made, and how long after?"

**What to look for**

- `(missing)`: the rows never updated, when the second date is only filled in by an update. In the demo data it is 59.84% of customers.
- `same`: the rows whose second date was set when the row was made, by the same step, so not a sign of a later update. A system that fills the updated-on date at insert puts every row that was never updated here, not in `(missing)`.
- `second before first`: bad data, a clock or a time zone out of step between the two columns, or columns swapped. Any count here is worth a look; the demo data has none.
- `under 1 day`: an update made straight after the insert, often a second step of the same load rather than a real change.
- Where the later rows fall: most within a month suggests corrections soon after entry; many over a year suggests a long-lived record that is still maintained.

**Traps**

- A second date holds only the last update: a row updated every week and one updated once a year ago both have one value. The table counts rows, not updates.
- The buckets are whole days elapsed, rounded down: 7 days and 23 hours is `1 to 7 days`, and two hours across midnight is `under 1 day`, even though the calendar dates differ.
- `same` needs the two values exactly equal, times of day included: an update a second later is `under 1 day`. Dates with no times of day are at midnight, so two on the same day are `same`.
- `pct` is of the rows with a first date; read the printed count of the rows left out.
- The order of the two columns matters: swapped, every later update is `second before first`.

**Read more**

- [pandas: Time deltas](https://pandas.pydata.org/docs/user_guide/timedeltas.html), the differences between datetimes that the buckets are made from.
- [polars: `Expr.dt.total_days`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.dt.total_days.html)
- [Wikipedia: Slowly changing dimension](https://en.wikipedia.org/wiki/Slowly_changing_dimension), how tables record when a row was made and when it changed.

What it shows and returns: [`days_between` in the function catalogue](../functions/dates.md#days_between).
