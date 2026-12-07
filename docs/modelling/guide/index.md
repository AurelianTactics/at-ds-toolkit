# Modelling reading guide

How to read what each public modelling function shows, so that running it also teaches what it measures. The [function catalogue](../functions/index.md) says exactly what each function shows and returns; the guide leaves that to the catalogue and says how to read it.

Each function has one entry, on the page of its topic module, in four parts:

- **What it is**: what the function fits and measures, and the question it answers.
- **What to look for**: what in the result deserves attention, what it would mean, and which function to run next.
- **Traps**: the ways the result can mislead, and what moving a rule-of-thumb threshold does.
- **Read more**: Wikipedia first, then the documentation of the library the function calls; or `No further reading.`

A link to the function's catalogue entry closes the four parts. Anything after it is the owner's own notes. Examples come from the customer-churn demo data (see [the EDA index](../../eda/index.md#demo-data)), as the demo notebooks' Quick models section shows it.

## [`quick_models`](quick_models.md)

- [`best_single_splits`](quick_models.md#best_single_splits): where each numeric feature turns, and why the sharpest cut is not the only one.
- [`quick_importance`](quick_models.md#quick_importance): what a model would use, whether the target can be predicted at all, and what an AUC that is too good means.
- [`top_feature_pairs`](quick_models.md#top_feature_pairs): which features work together, and why a pair's gain is not all working together.
