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