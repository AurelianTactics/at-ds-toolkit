# Fitted treatment is plain learn and apply functions, fitted only inside an experiment

Anything learned from data (a median that fills missing values, a WoE table, a scaling) is fitted inside an experiment, on its training rows only, and the features stage never fits anything, so no held-out row can leak into a fit. Each treatment step is two plain functions: one learns its values from the training rows and returns them as a plain dict, and one applies those values to any rows. An experiment saves the fitted model as one file and the learned values of its treatment steps, in order, as one readable file beside it. We chose this over a scikit-learn `Pipeline` (one object that the Snowflake Model Registry takes as it is, and that scores raw rows in one call) because learned values in a readable file can be checked by eye, and a pickled `Pipeline` cannot.

## Consequences

- Where a feature is computed follows its cost, not this rule: a costly feature that needs no fitting, such as a rolling feature, is computed in the features stage, and a light one may be computed inside the experiment.
- Scoring new rows takes the model file, the file of learned values and the toolkit's apply functions. A registered model that needs treatment (logistic regression, the scorecard) cannot score raw rows by itself until a wrapper is written for it.
- Calibration is fitted on the validation rows, which tuning and early stopping also use, so only the test rows judge a model.
- Calibration is the exception to the readable file. It is scikit-learn's `CalibratedClassifierCV` around the frozen fitted model, saved as the model itself, `model.pkl`, with no readable file of its own, because one object that scores calibrated chances and can be registered was judged worth more than a calibration readable by eye. It is still fitted on the validation rows only. Treatment stays as plain learn and apply functions with readable learned values.
