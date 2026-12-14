# Predicting Developer Salaries: A Comparison of Regression Models

This repository contains the code for a student research paper (course AP9SI, Team 8).
The authors are students at the Faculty of Applied Informatics, Tomas Bata University in Zlín, Czech Republic:

- Bc. Adam Novák
- Bc. Libor Výleta
- Bc. Pavel Bařina

We use the Stack Overflow Developer Survey 2023 to answer three questions:

- **RQ1:** Does CatBoost predict the yearly salary with a lower MAE than multiple linear regression?
- **RQ2:** Do attributes other than country and years of professional experience lower the MAE of CatBoost?
- **RQ3:** Do developers in Germany who work fully remotely earn less than developers who work in the office?

## Data

The survey zip is in `Data/stack-overflow-developer-survey-2023.zip` (ODbL licence,
https://survey.stackoverflow.co/2023/). The code unzips it and checks the SHA-256 of the csv.
If the zip is missing, the code downloads it again.

## Setup

We used Python 3.13 (the exact versions are in `results/environment.json`).

```
pip install -r requirements.txt
```

## How to run

Run everything from the project folder:

```
python src/main.py
```

All runs take about 1.5 hours. Runs that are already finished are skipped.
You can also run each step on its own:

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/unzipData.py` | Unzips the survey into `Data/` |
| 2 | `python src/prepare.py` | Filters the sample (full-time, salary 1,000–1,000,000 USD) and cleans it |
| 3 | `python src/describe.py` | Descriptive tables and figures |
| 4 | `python src/experiment.py` | 3×10-fold cross-validation of all models (RQ1, RQ2, sensitivity runs) |
| 5 | `python src/report.py` | Corrected t-tests, Holm correction, tables and figures |
| 6 | `python src/rq3.py` | Regression for remote work in Germany (RQ3) |

All settings (seeds, folds, CatBoost parameters, which runs to compute, the RQ3 country) are in `src/config.py`.
For a quick test, set `SMOKE_FOLDS` to a small number, for example 2.

## Results

- `results/tables/tests.csv`: all paired tests (RQ1, ridge, RQ2 and the sensitivity runs)
- `results/tables/model_metrics.csv`: MAE, RMSE, median error and R² of each model
- `results/tables/rq3_model.csv`, `rq3_robustness.csv`: RQ3 regression and robustness checks
- `results/tables/summary.json`: main numbers of RQ1 and RQ2
- `results/fold_results_*.csv`: error of every model on every fold
- `results/figures/`: all figures (PNG and PDF)

The cleaned row-level data (`results/survey_cleaned.csv`) is not in the repository. `prepare.py` makes it again.

## Tests

```
python -m pytest tests
```

The tests use small fake data, so they do not need the survey data and do not train CatBoost.

## License

The code is under the MIT License (see `LICENSE`). The survey data is under the Open Database License (ODbL).
