# Model card — movie review sentiment

## Model family

A scikit-learn pipeline selected from four candidates:

| Name | Classifier | Feature view |
| --- | --- | --- |
| `logistic_regression` | L2 logistic regression, `C=4`, balanced | word + stats |
| `complement_nb` | Complement naive Bayes, `alpha=0.5` | word + stats |
| `sgd_log_loss` | SGD with log loss, balanced | word + stats |
| `multinomial_nb` | Multinomial naive Bayes, `alpha=0.5` | word + stats |

The selected model is chosen by mean 5-fold training macro F1, then refit on the full training split. The default decision threshold is `0.50`; the API and UI expose an adjustable threshold.

## Features

- Word TF-IDF, 1–2 grams, `min_df=2`, up to 30,000 features, sublinear TF.
- Ten numeric text statistics: length, word count, average word length, exclamation and question counts, digits, negations, positive/negative lexicon hits and a positive-word ratio.
- `StandardScaler(with_mean=False)` aligns the very different numeric ranges before classification while preserving sparse input.

## Training

- Corpus: 2,000 balanced IMDb-style reviews.
- Split: 80/20 stratified holdout, seed 42.
- CV: 5 stratified folds on the training split.
- No pretrained embeddings or external LLM calls.

## Evaluation

Metrics are written to `reports/metrics.json` and summarised in `docs/METRICS.md`. The test set is 400 reviews. The project reports accuracy, macro F1, positive-class precision/recall/F1, balanced accuracy, ROC AUC, Brier score, log loss, confusion matrix, threshold sweep and per-class support.

## Explainability

For linear classifiers, per-term contributions are `tfidf_value × coefficient`. For naive Bayes, the signed difference between positive and negative log probabilities is used as the weight. Global top terms and per-review contributions are shown in the UI and API. These are correlational signals, not causal explanations.

## Limitations

- Small, historical, English-only corpus.
- Bag-of-words features miss long-range syntax and sarcasm.
- A 400-review holdout has meaningful uncertainty.
- Thresholds should be tuned for the cost of false positives versus false negatives in the target application.

## Intended use

Education, benchmarking, portfolio demonstrations and low-stakes exploratory review triage with human oversight.

## Out-of-scope use

Automated decisions about people, content removal, employment, credit, housing, healthcare or any high-impact domain. Do not present predictions as ground truth.
