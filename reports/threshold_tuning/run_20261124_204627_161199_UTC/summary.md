# Threshold tuning results

## Method

The outer 80/20 split matches the baseline ordering. The last 20% of the earlier 80% becomes validation data (approximately 64/16/20 overall). Preprocessing and model fitting use training records only. We maximize validation F1 and freeze the cutoffs before test scoring. No model is refitted after cutoff selection.

Model selected using validation data: **Random_Forest**.

## Paired test comparison

| Model | Setting | Cutoff | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic_Regression | default_0.5 | 0.500000 | 0.075 | 1.000 | 0.140 | 0.791 |
| Logistic_Regression | validation_tuned | 0.619206 | 0.282 | 0.447 | 0.346 | 0.791 |
| Random_Forest | default_0.5 | 0.500000 | 0.232 | 0.525 | 0.321 | 0.791 |
| Random_Forest | validation_tuned | 0.530716 | 0.336 | 0.394 | 0.363 | 0.791 |

## Interpretation

- Logistic_Regression: test F1 change = +0.2053. A validation improvement does not guarantee a test improvement.
- Random_Forest: test F1 change = +0.0416. A validation improvement does not guarantee a test improvement.

ROC-AUC and average precision use the same scores at both cutoffs, so threshold tuning alone does not change them.

## Limitations

- Models here train on fewer rows than the original 80/20 baseline. Compare the paired default/tuned rows here, not just a new F1 against the old reported F1.
- The test records were examined in earlier project work. They are excluded from cutoff selection in this script, but they are not a completely unseen final holdout.
- Row boundaries can divide a release year. The same title on different platforms may occur across splits. This is not a full-year or unseen-title evaluation.
- Missing sales, incomplete digital coverage, and different time available to accumulate sales can bias the findings. A million sales does not measure profit.
- See run_metadata.json for exact package versions and any fitting warnings.
- No raw data, baseline metrics, charts, README, dependencies, or saved models are overwritten by this script.
