# Validation-based threshold tuning

## Purpose

This contribution tests whether choosing a probability cutoff on validation data
changes hit-detection performance compared with the default 0.5 cutoff. It adds a
standalone experiment. It does not replace the existing training pipeline.

## Run

From the project root, with the project's Python environment activated:

```bash
python3 -m unittest discover -s tests -p test_threshold_tuning.py
python3 src/tune_thresholds.py
```

Use the existing `data/processed/modeling_dataset.csv`. Do not scrape again.
No new dependencies beyond the existing requirements.txt are needed.

Every run creates a new timestamped folder under `reports/threshold_tuning/`:

- `test_comparison.csv`: default/tuned test precision, recall, F1, ROC-AUC, average
  precision, and confusion counts for Logistic Regression and Random Forest.
- `validation_summary.csv`: scores used to select cutoffs and a candidate model.
- `validation_threshold_curves.csv`: validation metrics for distinct score cutoffs.
- `validation_thresholds.png`: validation precision/recall/F1 versus cutoff.
- `test_f1_comparison.png`: paired test F1 comparison.
- `test_predictions.csv`: game-level scores and both decisions for error analysis.
- `split_membership.csv`: record identities, years, labels, and split assignments.
- `run_metadata.json`: input hash, split sizes, model settings, warnings, and versions.
- `summary.md`: generated results and limitations for the final report.

No baseline files or trained model files are overwritten. Each run retrains the
two classifiers from scratch, rather than loading .joblib files.

## Experimental design

1. Validate the processed labels against the one-million-unit rule.
2. Order rows by release year and game name, as in the baseline script.
3. Retain the outer 20% test set. Split the earlier 80% again: its first 80% is
   training, and its last 20% is validation (roughly 64/16/20 overall).
4. Fit each model and a separate encoder on training data only.
5. Evaluate each distinct validation score as a cutoff. Maximize hit F1, breaking
   ties with the highest cutoff. Lock both model cutoffs before scoring test data.
6. Identify a candidate model by tuned validation F1, then validation average
   precision, then name for deterministic ties. Do not select by test results.
7. Compare both fixed cutoffs on the same test records without refitting.

Both models retain the baseline hyperparameters, including balanced class
weights and the original release-year treatment. This isolates a decision-cutoff
experiment rather than adding hyperparameter or scaling experiments at once.

## How to interpret the results

Better validation F1 does not guarantee better test F1. Report a decline if one
occurs. ROC-AUC and average precision do not change when the same probability
scores are thresholded differently. Precision, recall, F1, and the confusion
counts can change.

Compare the paired rows from this experiment. The models train on less data than
the original 80/20 experiment, so a new tuned score versus the old baseline alone
does not isolate the effect of the threshold.

The test set has already been inspected during the project. This code keeps its
labels out of threshold selection, but that does not make it a completely new
holdout. The row split may divide years, and platform variants of a title may
appear across splits. Missing sales, incomplete digital coverage, and different
time to accumulate sales remain data limitations. A million sales is not profit.

If a fit produces a convergence warning, it is printed and saved in metadata.
Treat it as a limitation to investigate, not a warning to hide.

## Suggested contribution statement

After successfully running and reviewing the experiment:

"I added validation-based threshold tuning for Logistic Regression and Random
Forest, compared the default and tuned cutoffs on the same test records, and
documented the precision/recall trade-off. I also added tests and reproducibility
metadata."

## Reference

Scikit-learn, Tuning the decision threshold for class prediction:
https://scikit-learn.org/stable/modules/classification_threshold.html
