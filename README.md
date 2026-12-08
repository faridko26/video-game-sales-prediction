# Predicting Video Game Sales Success

COMP 641: Fundamentals of Data Science, CSUN, Fall 2026

**Team:** Federico Bailaque, Joseph Held, Farid Koushaneh, and Moe Nasir

## Project question

Can basic game information such as console, genre, publisher, developer, and release year help identify whether a game reaches at least one million reported sales?

This project treats a game as a **hit** when `Total Sales >= 1.0` million units. A hit is a sales label, not a measure of profit or return on investment.

## Data

The raw data was collected from [VGChartz](https://www.vgchartz.com/) for educational analysis. The raw file contains 67,244 records and 20 columns. The final modeling file contains 18,825 records and 23 columns after sales conversion, filtering, and release-year preparation.

VGChartz figures are reported estimates. Coverage is incomplete, especially for digital sales and review fields. Records without usable `Total Sales` values are excluded from supervised learning because their hit label is unknown.

## Repository structure

```text
data/
  raw/vgchartz_raw.csv                 Original scraped records
  processed/modeling_dataset.csv      Cleaned modeling data
src/
  data_quality.py                     Missing values and quality report
  eda_analysis.py                     Exploratory charts
  model_visualizations.py             Model evaluation charts
  scrape_vgchartz.py                  Optional data collection scraper
  train_model.py                      Cleaning, features, training, metrics
  tune_thresholds.py                  Validation-selected cutoff experiment
tests/
  test_threshold_tuning.py            Eight offline unit tests
reports/
  figures/                            EDA and model charts
  final/                              Baseline metrics and reports
  threshold_tuning/                   Reproducible tuning outputs
docs/
  cleaning_log.md                     Cleaning decisions
  data_dictionary.md                  Key field definitions
  threshold_tuning.md                 Tuning method and limitations
```

## Setup

Use Python 3.10 or newer. The commands below work on macOS and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1` instead.

## Reproduce the main analysis

The raw and processed CSV files are included, so scraping is not required.

```bash
python3 src/data_quality.py
python3 src/eda_analysis.py
python3 src/train_model.py
python3 src/model_visualizations.py
```

The main split is time ordered: rows are sorted by release year and game name, with the first 80% used for training and the newest 20% used for testing. This is intended to approximate prediction on newer releases; it is not a random split.

## Reproduce threshold tuning

Threshold tuning uses the same ordered data. It creates approximately 64% training, 16% validation, and 20% test data. The model and preprocessing are fit on training data, the probability cutoff is selected using validation F1, and the cutoff is frozen before test scoring.

```bash
python3 src/tune_thresholds.py
python3 -m unittest discover -s tests -p 'test_threshold_tuning.py'
```

The script writes a timestamped folder under `reports/threshold_tuning/` and does not overwrite baseline metrics or charts.

## Main results

In the original time-ordered 80/20 experiment, Random Forest had the strongest hit-class F1 score (0.366) and ROC-AUC (0.862). The dummy majority-class model reached 0.925 accuracy but found zero hits, showing why accuracy alone is misleading with an 8% hit rate.

In the paired threshold experiment, validation-selected cutoffs increased test F1 from 0.321 to 0.363 for Random Forest and from 0.140 to 0.346 for Logistic Regression. For Random Forest, precision improved while recall declined, so the tuning changes the false-alarm versus missed-hit trade-off rather than improving every metric.

## Limitations

- Missing sales and incomplete digital coverage may bias which games enter the modeling data.
- The one-million-unit threshold measures sales, not profitability.
- The time-based test contains newer releases, which may have different market conditions and less time to accumulate lifetime sales.
- Release-year boundaries can be split between partitions, and related platform versions can occur across partitions.
- The test data was examined during earlier project work, so it is not a completely untouched final holdout.
- The project compares a small set of models rather than performing a broad hyperparameter search.

See `docs/threshold_tuning.md` and the final report for further details.
