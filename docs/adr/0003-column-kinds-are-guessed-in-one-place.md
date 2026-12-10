# Column kinds are guessed in one place, and the caller overrules

A column's kind (numeric, categorical, date, text or key) is guessed by one function, `guess_column_kinds`, and the notebooks use its guesses for the text columns, the key and the date columns unless the owner names them, through `settings_from_guess`. No other function guesses: `settings_from_guess` applies a guess and makes none, `quick_models_data` reads the kinds table to leave out every guessed date column and makes no guess of its own, and each other function still takes its columns as arguments and treats a column by its dtype. We chose this over letting every function detect text or key columns itself (convenient, but each guess would be hidden in a different function, where it could not be read or overruled in one place), and over the earlier rule that only the caller names a text column (trustworthy, but every new dataset started with hand work).

## Consequences

- A guess never changes the data. A guess that could only be acted on by changing the data (a numeric column that is really categorical, dates stored as text) is reported as a finding and left to the owner.
- PII columns are not guessed into effect. `screen_pii` suggests and the owner names, because a wrong guess of "not PII" would show real values.
- A key made of several columns cannot be guessed; the owner names it.
- In the settings cell, None means "use the guess", and a list, even an empty one, means "use exactly this".
