# to_do.md
* add the overall value counts with NA
* have a generic couple of notebooks that given a load path or flexible header run through everything
* 8 warnings in tests for some reason

## progressive discloser
* eda versus other things
* pandas versus ploars knowelege. duplicate pandas into ploars for eda
- **pandas is the reference.** The owner knows pandas well and polars little. Where the two differ, make the polars version behave like pandas if that is simple.

## Adding an EDA function

1. Write it in `pandas_eda.py`.
2. Write the mirror in `polars_eda.py`, with the same name and arguments.
3. Test each on hand-built DataFrames that include edge cases (empty, all missing, constant, single row, mixed types). Plot functions get a smoke test only.
4. Add a parity test that feeds the same data to both modules.
5. Add a cell for it to `notebooks/eda_demo.ipynb`.

* research and brainstorm other things

## Backlog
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
  * lines above that the three specs now cover: possible NA coded as a value (the possible sentinel check), numeric that is really categorical (the few distinct values check), target rate over time, a small decision tree to find interactions (the pair scan), quick LightGBM fits