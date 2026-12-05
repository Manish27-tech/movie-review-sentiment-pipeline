# Data card — movie review sentiment

## Source

The CSV is an export of the NLTK `movie_reviews` corpus, a commonly used sentiment benchmark assembled from IMDb movie reviews. The corpus contains 2,000 documents, exactly 1,000 labelled positive and 1,000 labelled negative. Reviews are long-form, English and written by IMDb users.

The repository stores the export so that CI and fresh clones do not need to download NLTK data. `scripts/download_data.py` can regenerate it from NLTK.

## Schema

| Column | Type | Description |
| --- | --- | --- |
| `review_id` | string | NLTK file stem |
| `text` | string | raw review text with newlines collapsed |
| `label` | integer | `1` positive, `0` negative |

## Quality checks

- 2,000 rows, two classes, no missing text.
- Average review length is several hundred words.
- Reviews may contain HTML fragments, punctuation noise and domain-specific film vocabulary; `clean_text` normalizes these before feature extraction.
- The split is stratified 80/20 with random seed 42. The holdout set is never used for fitting.

## Intended use

Benchmarking and demonstrating an end-to-end NLP workflow: preprocessing, feature engineering, model selection, evaluation, explainability and inference. It is suitable for teaching and portfolio review.

## Not intended for

- Production moderation, recommendation or casting decisions.
- Claims about audience opinion at large.
- Languages or review styles outside the IMDb-like English domain.
- Sensitive inferences about reviewers.

## Ethical and statistical caveats

Sentiment labels are coarse. Sarcasm, mixed reviews and plot descriptions can confuse any bag-of-words model. The corpus is historical and may contain outdated language. Reported holdout metrics have uncertainty from a 400-review test set. Always validate on the target domain before deployment.

## License

The NLTK corpus is distributed under its own terms. This project's code is MIT; the dataset export is included for reproducibility and should be used consistently with the original corpus terms.
