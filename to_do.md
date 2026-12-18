# to_do.md

## Backlog
* similar_levels usage and goal is too opaque to me. Need to have a grill on that to understand what it is and if it accomplishes anything
* research whether an existing tool does the job of `scripts/nb.py` better: papermill (run a notebook with settings passed in), nbmake (run notebooks as pytest tests), jupytext (a notebook as plain text), Claude Code's own notebook tools
* way for agent to take anonymized, and read and flag key thigns
* possible NA but coded as a value (ie 0 when all the other numbers are in the 2000's)
* when numeric should be considered more categorical ish
* from the avird EDA inventory (2026-12), not in EDA v4:
  * tabular
    * counts by hour of day
    * target rate over time
    * mutual information and KS in the feature ranking
    * a small decision tree to find interactions
  * text
    * split the text functions by target or segment (for now, filter the rows first)
    * each row's topic from `nmf_topics`, to cross with the target
    * find PII inside text columns
    * LDA topics
    * word cloud (`wordcloud` is not in the Snowflake runtime)
    * gensim topics (`gensim` is not in the Snowflake runtime)
    * spaCy: tokens, entities, noun chunks, matchers (`spacy` is not in the Snowflake runtime)
    * embeddings, then UMAP, clustering, nearest neighbours, BERTopic, KeyBERT (none in the Snowflake runtime)
  * treatment (changes the data, so not EDA)
    * fuzzy matching of near-duplicate levels (`rapidfuzz` is not in the Snowflake runtime)
    * apply a mapping that consolidates levels
  * modelling (its own pandas-only package beside `eda`)
    * quick LightGBM and logistic fits, SHAP importance (`lightgbm` and `shap` are in the Snowflake runtime)
* Deepcheck ideas, top kaggle notebooks, FE tools and auto and quick againsy target, build my why into each tool and other context like what to flag what i use it for what i see and how it helps me understand better
* Design twice idea
    * focus on an output (HTML) rather than notebooks and human review
    * focus on learning for the DS / EDA runner rather than any sort of output
    * Focus more on how the EDA relates to the model building/training pipelien and flagging things
    * make more agentic and focus on flags / deterministic check an agent can discover for specific things (like an output, DS education, or for the model pipelin)
* Think through this a bit more: EDA on interactions, surface interactions that make features that did not score or not score nearly that well jump in performance versus interactions with good scores (but mainly based on the strong underlying features.)
* for binary targets maybe distribution plot over each other (histograms on one thing) feature by feature
* from the EDA utilities design doc grilling (2026-12-07), not in the docs, EDA v5 or quick models specs:
  * targets
    * numeric target (first)
    * multiclass target
  * two datasets (design doc 4.10; revisit when both datasets are in hand)
    * PSI: one column's bucket shares compared between two datasets
    * adversarial validation: a model trained to tell the two datasets apart
    * feature stability over time: PSI of each period against the first
  * feature against target
    * mutual information and KS in the feature ranking (already listed above)
    * intervals on target rates
    * decile lift table
    * statistical tests with false-discovery-rate correction (most useful on small datasets; on large ones nearly every feature passes)
  * association
    * phik, dython (neither is in the Snowflake runtime)
    * correlation ratio
    * PPS: a small model fitted for every pair of columns (`ppscore` is abandoned, so write it)
    * VIF, and correlation clusters with a suggestion of which feature to keep
  * missing and univariate
    * row patterns of missing values
    * missingno plots (`missingno` is not in the Snowflake runtime)
    * ECDF and log-scale plots
    * other outlier rules (MAD, z-score)
  * dates
    * date summary: gaps, future dates, default dates such as 1970-01-01
    * a finding for dates stored as text (pandas and polars parse dates differently, so parity is hard)
  * findings
    * skew and outlier findings
    * checks by an agent
    * a pandera schema written from the findings (`pandera` is in the Snowflake runtime)
  * modelling
    * SHAP importance (already listed above)
    * one small tree over all features, shown as a table of its leaves
    * optbinning: optimal buckets and WoE encoding (`optbinning` is not in the Snowflake runtime)
    * boosted trees as the default of the quick importance, in place of the random forest mode
  * treatment (changes the data, so not EDA)
    * downcast floats to 32-bit (halves their memory, but 0.1 becomes 0.10000000149, which changes level labels, bucket edges and parity)
    * group rare levels into one
  * output
    * the HTML report (design doc 4.13), and adapters to the profiler packages
  * packages outside the Snowflake runtime
    * reuse an established package when there is one; import it inside the function that uses it, and when it is missing that function prints one line saying what to install and returns nothing, so the notebook carries on. Build this with the first function that needs it.
  * lines above that the three specs now cover: possible NA coded as a value (the possible sentinel data check), numeric that is really categorical (the few distinct values data check), target rate over time, a small decision tree to find interactions (the pair scan), quick LightGBM fits
  * hooks/deterministic reviews/code etc
* this function requires you to input the NA values from a list for some reason rather than more intelligently:
  * _ = eda.missing_summary(data_df, na_values=[-999, ""])
* for n_rare in categorical_summary maybe n_rare %, n_outlier % etc
* cross tables: confirm there is a target version for this
* demo explanations should focus on teaching and key techniques, then maybe what the nonsense data says rather than focusing on nonsense findings. Like no explanation of Cramer's V or WOE or IV but plenty of fake analysis
* better FI parts: explain AUC_drop, get the model feature importance, SHAP
* from the training pipeline grilling (2026-12-14), left out of training pipeline v1 (spec #133, finished 2026-12-16):
  * evaluation
    * bespoke metrics: project functions listed in the experiment settings, run for every row set and segment
    * score a saved model on a new table, such as a new client or a later date range, with the full evaluation: the fresh test rows for a good candidate (near the top: choosing between experiments on the test rows depends on it)
    * lead grades (A/B/C/D): cut-offs of the prediction fixed in the settings, and the target rate of each grade
    * a test of whether one experiment's lift beats another's on the same rows (the lift interval is of one model at a time)
    * SHAP beyond LightGBM's built-in mean absolute values: the summary plot with a dot per row, and SHAP for the other algorithms
    * drift between the row sets (PSI of each feature, training rows against test rows)
    * a finding for a feature that predicts the target too well
    * choosing a threshold by cost
    * a model card
    * AI to read the experiment records, write findings and suggest the next experiments
  * fitting
    * sample weights and class weights
    * a cap on the rows of one customer, for when `split.by` names a column with many rows per value
    * under sampling and over sampling
    * cross-validation
    * separate calibration rows, and more advanced calibration
    * monotonic WoE buckets, and `optbinning` (not in the Snowflake runtime; it pulls in `ortools` and `cvxpy`)
    * more automated feature engineering and feature selection
    * Optuna, alone or through Ray Tune's `OptunaSearch`, in place of Snowflake's tuner (`optuna` is not in the Snowflake runtime)
    * numeric and multiclass targets
  * register stage and after
    * a snapshot table at registration: the features table's rows with each row's row set and prediction
    * a wrapper so that a registered model that needs treatment scores raw rows by itself
    * registering a WoE model or an IV model
    * scoring new data on a schedule, monitoring
  * storage
    * the record's files in a Snowflake database, once one is set up
    * running with no Snowflake at all (rewrite the one Snowflake module, ADR 0005)
  * polars
    * a polars version of the pipeline (it is pandas only, as ADR 0001 provides for every area but EDA)
* from the blank notebooks grilling (2026-12-10), left out of that spec:
  * a `Decimal` column (a Snowflake `NUMBER`) is categorical in pandas and in neither `numeric_summary` nor `categorical_summary` in polars
  * a finding for numbers stored as text (a VARCHAR column that holds numbers)
  * a scrollable box around each displayed table, if the VS Code setting `notebook.output.scrolling` is not enough

### Pipeline
* More algs like xgboost
* Venn abers package or something similar for calibration
* Calibration bar plot
* Calibration tables by part
* When fitting a LR model way to monitor the correlation and print a warning?
* WoE and working with summing over multiple feature columns
* Run same experiment but on different random seeds and compare results and stabilities
* Polars/numpy for pipeline for large data
* More sql statements ofr light feature treatments
* Treat columns for capitalization
* Guide or skill for making the experiment yaml files
* Learn from experiments and suggest the next ones. Can be rules or eventually an llm
* Understand the hyper param tunings better in snowflake. Use optuna or a good package
* Better hyper param tuning: categories, log scale, check hyperparam names with the algo in case they fail silently
