# banking77-eval

Reproducible evaluation of a banking intent classifier on the official
Banking77 test split. It measures accuracy, per-intent performance, confusion
pairs, confidence calibration, and compares a configured decision model with a
TF-IDF + logistic-regression baseline.

## Results

| Model | Accuracy | ECE | Evaluation |
| --- | ---: | ---: | --- |
| Decision Model / ModernBERT | Not measured | Not measured | Its source adapter is not available in this folder. |
| TF-IDF bigrams + logistic regression | **85.88%** | **0.4384** | Full official test set, 3,080 examples. |

The baseline performs well on intent classification, but its confidence scores
are poorly calibrated: across all 3,080 examples, the top-label confidence
averages 7.2% in the lowest confidence bucket while accuracy there is 42.8%.
The most frequent directional error is `virtual_card_not_working` predicted
as `getting_virtual_card` (10 cases), followed by
`virtual_card_not_working` predicted as `get_disposable_virtual_card` (8).
There were no baseline errors with confidence at or above 90%.

![Baseline calibration plot](reports/baseline_calibration.png)

The small [`data/baseline_predictions_sample.csv`](data/baseline_predictions_sample.csv)
contains 20 real baseline predictions from different intents. Full predictions
and the SQLite database are generated locally and ignored by Git.

## Dataset

The canonical Hugging Face dataset is
[`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77). Its
dataset card identifies the license as **CC-BY 4.0**, with 10,003 training
examples, 3,080 test examples, and 77 intents. The card was checked at
[the dataset README](https://huggingface.co/datasets/PolyAI/banking77/raw/main/README.md)
and [Hugging Face dataset metadata](https://huggingface.co/api/datasets/PolyAI/banking77).
Attribute the dataset to PolyAI when redistributing its text or derived
samples.

The 500-example pilot uses deterministic round-robin stratification over
intent labels. The final baseline run used the entire official test split.
No training examples are used for reported test metrics.

## Run it

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Inspect a few real examples and their labels.
python -m src.data

# Run the TF-IDF baseline on the 500-example stratified pilot.
python -m src.baseline --limit 500

# Run on the full test split after confirming the pilot is feasible.
python -m src.baseline --limit 0

# Store the output locally in SQLite, run SQL error analysis, and plot ECE.
python -m src.analyze data/baseline_predictions.csv \
  --db data/baseline.db --plot reports/baseline_calibration.png

# Run the tests.
python -m pytest -q
```

### Decision-model adapter

Select an adapter with `BANKING77_PREDICTOR=package.module:function`. The
included nearest-centroid adapter encodes the training split with
`nomic-ai/modernbert-embed-base`, caches its intent centroids in the ignored
`data/centroids.npz`, and predicts by cosine similarity. Its first run builds
the cache; remove it if the encoder or training data changes. The default
softmax temperature is `0.05` and can be changed with
`BANKING77_TEMPERATURE`.

```bash
export BANKING77_PREDICTOR=src.adapters:nearest_centroid
python tools/check_adapter.py
python -m src.predict --limit 500
python -m src.analyze data/predictions.csv \
  --db data/predictions.db --plot reports/decision_model_calibration.png
```

The included alternatives are `src.adapters:zero_shot`, which uses
`facebook/bart-large-mnli` without training data and is slow across all 77
intents, and `src.adapters:finetuned`, which requires
`BANKING77_MODEL` to point to a fine-tuned sequence-classification checkpoint.
Zero-shot results answer a different question from the trained baseline and
should be labelled accordingly. The model-backed adapters download their
models on first use; the unit tests exercise the centroid maths without
loading models.

The runner rejects unknown intent labels and non-finite or out-of-range
confidence values. Pass `--limit 0` only after the 500-example run completes.
For a like-for-like comparison, run both prediction commands with the same
limit and then analyze the Decision Model file with
`--compare data/baseline_predictions.csv`. The comparator checks that both
files contain the same test examples in the same order before reporting
accuracy and ECE deltas.

## Baseline measurement

The measured full run used Python 3.12.16 and scikit-learn 1.10.0 on Apple
Silicon (`arm64`). Times are from one local run and are hardware-dependent.

| Stage | Measurement |
| --- | ---: |
| Dataset load (cached) | 4.47 s |
| Fit, all 10,003 training examples | 2.53 s |
| Predict, all 3,080 test examples | 0.02 s |
| Measured prediction throughput | 127,045 queries/s |

The score and throughput above describe only this TF-IDF baseline. They are
not measurements of ModernBERT or the unavailable Decision Model.

## Error analysis and calibration

`src/queries.sql` is executed against the local `predictions` table and reports:

- Overall accuracy and the least accurate intents.
- The most common true-label → predicted-label confusion pairs.
- Incorrect predictions with confidence of at least 90%.
- Ten confidence buckets with average confidence and observed accuracy.

`src/evaluation.py` contains pure, unit-tested accuracy, per-class accuracy,
calibration-bin, and expected-calibration-error functions. ECE is the
confidence/accuracy gap weighted by the number of predictions in each bin.
The calibration plot shows the observed reliability diagram.

## Tests

`python -m pytest -q` covers metric edge cases, balanced subsetting, adapter
output validation, CSV validation, and safe SQLite updates. The configured
GitHub Actions workflow runs the unit tests on Python 3.12.

## Limits

- Banking77 covers short, English-language retail-banking queries only; results
  do not establish performance on other domains, languages, or real customer
  traffic.
- The 500-example pilot is a stratified subset; use the full test split for
  final baseline metrics, as done for the result above.
- The baseline's confidence is uncalibrated; no temperature scaling or other
  post-hoc adjustment is applied.
- ModernBERT / Decision Model metrics and throughput remain unknown until its
  actual inference source is connected.
- Prediction CSVs, SQLite databases, and generated fake smoke-test outputs are
  local artifacts; the small baseline sample is the only prediction CSV
  intended for version control.

## German CV bullets (draft)

- Implementierte eine reproduzierbare Evaluationspipeline für 77 Banking-
  Intents mit SQL-basierter Fehleranalyse, Kalibrierungsauswertung und
  automatisierten Tests.
- Trainierte einen TF-IDF-Bigramm- und Logistic-Regression-Baseline auf 10.003
  Beispielen und erreichte 85,88 % Accuracy auf dem vollständigen Banking77-
  Testsplit mit 3.080 Beispielen; ECE: 0,4384.
- Analysierte häufige Intent-Verwechslungen und Konfidenzkalibrierung in einer
  lokalen SQLite-Datenbank; ModernBERT-Ergebnisse sind noch nicht gemessen.
