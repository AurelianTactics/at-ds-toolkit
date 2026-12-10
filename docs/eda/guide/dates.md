# `dates`

Part of the [reading guide](index.md), which explains the four parts of an entry.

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
