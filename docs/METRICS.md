# Metrics

Run `python -m src.train --cv-folds 5` to regenerate every number and figure. The final metrics from the reference run are below; exact values can shift slightly with library versions.

## Holdout results

| Metric | Value |
| --- | --- |
| Accuracy | 0.8650 |
| Macro F1 | 0.8649 |
| Positive precision | 0.8510 |
| Positive recall | 0.8850 |
| Positive F1 | 0.8676 |
| Balanced accuracy | 0.8650 |
| ROC AUC | 0.9437 |
| Brier score | 0.0987 |
| Log loss | 0.3285 |

## Confusion matrix

|  | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Observed negative | 169 | 31 |
| Observed positive | 23 | 177 |

## Cross-validation comparison

Reference 5-fold means on the 1,600-review training split:

| Candidate | Accuracy | Macro F1 | ROC AUC |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.8750 | 0.8749 | 0.9477 |
| Complement naive Bayes | 0.8194 | 0.8191 | 0.8595 |
| SGD log-loss | 0.8169 | 0.8167 | 0.9037 |
| Multinomial naive Bayes | 0.8194 | 0.8191 | 0.8595 |

`reports/cv_scores.json` is the authoritative run. The comparison figure is `reports/cv_comparison.png`; ROC, PR, confusion matrix, threshold sweep and top-term plots are in the same folder.

## Reading the numbers

- Accuracy and macro F1 are close because the classes are balanced.
- ROC AUC measures ranking quality across thresholds, not the quality of the default cut-off.
- Brier score and log loss penalise overconfident probabilities; both are reported for calibration awareness.
- The threshold sweep in `reports/threshold_analysis.csv` shows the precision/recall trade-off. Choose a threshold from the target application's error costs, not from the holdout set alone.

## Reproducibility

```bash
python -m src.train --cv-folds 5 --threshold 0.5
python scripts/check_project.py --require-model
```

The committed dataset, fixed seed and deterministic split make runs comparable. Model artifacts and reports are git-ignored and must be regenerated after cloning.
