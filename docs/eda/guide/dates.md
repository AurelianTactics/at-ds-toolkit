# `dates`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `plot_counts_over_time`

**What it is**

Counts the rows in each period of a date column, such as each month, and draws the counts as a line, one per segment when a `segment` is given. It answers "when were the rows recorded, and how evenly?"

**What to look for**

- A gap, periods at or near 0: a feed that stopped, or files never loaded.
- A spike: a load run twice, a backfill, or a real event. `duplicate_keys` finds repeats.
- A trend, a steady rise or fall: growth, or old rows deleted. The demo data has none, at about 70 signups a month.
- A pattern that repeats, such as a dip each December (seasonality).
- With a `segment`, a line that starts, stops or changes its share: a level added or retired.

**Traps**

- The period changes what is visible: by day the demo data has 235 days with no signups, noise rather than gaps, while by year a gap of a few weeks would vanish. Try more than one period.
- The first and last periods may cover only part of a period: data that ends on 10 March gives a March that looks like a fall. The demo data's first week starts on 2018-12-31, a day before its data does.
- Rows with a missing date are in no period; read the printed count of them.

**Read more**

- [Wikipedia: Time series](https://en.wikipedia.org/wiki/Time_series), on trends and seasonal patterns.
- [Wikipedia: Seasonality](https://en.wikipedia.org/wiki/Seasonality)
- [pandas: `Series.dt.to_period`](https://pandas.pydata.org/docs/reference/api/pandas.Series.dt.to_period.html)
- [polars: `Expr.dt.truncate`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.dt.truncate.html)

What it shows and returns: [`plot_counts_over_time` in the function catalogue](../functions/dates.md#plot_counts_over_time).
