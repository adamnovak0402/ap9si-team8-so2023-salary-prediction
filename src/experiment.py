# Experiment for RQ1 and RQ2: OLS vs. ridge vs. CatBoost on 30 shared folds (10-fold CV repeated with seeds 0, 1, 2).
# Target is ln(salary), predictions are turned back to USD with exp(). Takes about 1.5 hours for all runs.
# Output: results/fold_results_<run>.csv, shap_importance_primary.csv, folds_primary.csv and environment.json.

import json
import os
import platform
import time
import warnings

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import KFold

from config import (
    BOUNDS_SENSITIVITY,
    CATBOOST_PARAMS,
    CV_FOLDS,
    CV_SEEDS,
    FORCE_RECOMPUTE,
    RESTRICTED_FEATURES,
    RESULTS_DIR,
    RUNS_TO_DO,
    SEED_STRIDE,
    SMOKE_FOLDS,
    TARGET,
    TRIM_QUANTILES,
)
from features import fitPrep, transformPrep
from models import (
    CATBOOST,
    CATBOOST_RESTRICTED,
    CATBOOST_TUNED,
    LINREG,
    RIDGE,
    fitCatBoost,
    fitPredictLinear,
    predictCatBoost,
    shapImportance,
    tuneCatBoost,
)
from prepare import loadAnalysisData
from statTests import predictionMetrics

# All runs: the main one ("primary") and the sensitivity analyses. "ce_only" is the small CatBoost for RQ2.
# sample: None = whole sample, "trim" = 5-95 percentile, "bounds" = 5k-500k USD, "consistent" = no impossible answers.
RUNS = [
    {"name": "primary", "models": [LINREG, RIDGE, CATBOOST], "sample": None},
    {"name": "trim_5_95", "models": [LINREG, CATBOOST], "sample": "trim"},
    {"name": "bounds_5k_500k", "models": [LINREG, CATBOOST], "sample": "bounds"},
    {"name": "drop_workexp", "models": [LINREG, CATBOOST], "sample": None, "dropWorkExp": True},
    {"name": "raw_target", "models": [LINREG, CATBOOST], "sample": None, "rawTarget": True},
    {"name": "median_objective", "models": [LINREG, CATBOOST], "sample": None, "objective": "median"},
    {"name": "tuned_catboost", "models": [CATBOOST_TUNED], "sample": None},
    {"name": "consistent_experience", "models": [LINREG, CATBOOST], "sample": "consistent"},
    {"name": "ce_only", "models": [CATBOOST_RESTRICTED], "sample": None},
]


# Find a run by its name.
def getRun(name):
    for run in RUNS:
        if run["name"] == name:
            return run
    allNames = ", ".join(run["name"] for run in RUNS)
    raise KeyError(f"Unknown run '{name}'. Available: {allNames}")


# Make the smaller sample used by some sensitivity runs.
def selectSample(df, sample):
    if sample == "trim":
        low, high = df[TARGET].quantile(TRIM_QUANTILES)
        return df[df[TARGET].between(low, high)].reset_index(drop=True)
    if sample == "bounds":
        return df[df[TARGET].between(BOUNDS_SENSITIVITY[0], BOUNDS_SENSITIVITY[1])].reset_index(drop=True)
    if sample == "consistent":
        return df[~df["inconsistent_experience"]].reset_index(drop=True)
    return df


# The 30 folds as a list of (repeat, fold index, train rows, test rows).
def makeFolds(nRows):
    folds = []
    for repeat, seed in enumerate(CV_SEEDS):
        kfold = KFold(CV_FOLDS, shuffle=True, random_state=seed)
        for index, (train, test) in enumerate(kfold.split(np.arange(nRows))):
            folds.append((repeat, index, train, test))
    return folds


# Table with the fold number of every respondent in each repetition.
def foldAssignment(df):
    assignment = pd.DataFrame({"ResponseId": df["ResponseId"]})
    for seed in CV_SEEDS:
        column = np.empty(len(df), int)
        kfold = KFold(CV_FOLDS, shuffle=True, random_state=seed)
        for index, (_, test) in enumerate(kfold.split(df)):
            column[test] = index
        assignment[f"fold_seed{seed}"] = column
    return assignment


# Fit one model on the training fold and predict the test fold.
# Returns the prediction, extra info and SHAP rows (SHAP only for CatBoost in the primary run).
def fitModelOnFold(run, modelName, repeat, foldIndex, prep, trainFeatures, testFeatures, yTrain):
    objective = run.get("objective", "rmse")
    if modelName == LINREG or modelName == RIDGE:
        prediction, extra = fitPredictLinear(modelName, trainFeatures, yTrain, testFeatures, prep, objective)
        return prediction, extra, []

    if modelName == CATBOOST_RESTRICTED:
        columns = RESTRICTED_FEATURES
    else:
        columns = list(trainFeatures.columns)
    xTrain = trainFeatures[columns]
    xTest = testFeatures[columns]
    seed = SEED_STRIDE * repeat + foldIndex

    extra = {}
    tuned = None
    if modelName == CATBOOST_TUNED:
        tuned = tuneCatBoost(xTrain, yTrain, seed, objective)
        extra = dict(tuned)
    model, catIdx = fitCatBoost(xTrain, yTrain, seed, objective, tuned)
    extra["best_iteration"] = model.get_best_iteration()

    shapRows = []
    if run["name"] == "primary" and modelName == CATBOOST:
        for attribute, importance in shapImportance(model, catIdx, testFeatures).items():
            shapRows.append({"repeat": repeat, "fold": foldIndex, "attribute": attribute, "importance": importance})
    return predictCatBoost(model, catIdx, xTest), extra, shapRows


# Run one experiment on all folds and save fold_results_<run>.csv.
def runExperiment(run, dfAll, nFolds, force):
    name = run["name"]
    suffix = "" if nFolds is None else f"_smoke{nFolds}"
    outPath = RESULTS_DIR / f"fold_results_{name}{suffix}.csv"
    if outPath.exists() and not force:
        print(f"[{name}] already done: {outPath.name}")
        return

    rawTarget = run.get("rawTarget", False)
    df = selectSample(dfAll, run["sample"])
    yUsd = df[TARGET].to_numpy(float)
    y = yUsd if rawTarget else np.log(yUsd)
    folds = makeFolds(len(df))
    if nFolds:
        folds = folds[:nFolds]
    print(f"[{name}] n={len(df):,}, folds={len(folds)}, models={run['models']}")

    if name == "primary" and nFolds is None:
        foldAssignment(df).to_csv(RESULTS_DIR / "folds_primary.csv", index=False)

    rows = []
    allShapRows = []
    started = time.time()
    for position, (repeat, foldIndex, trainIdx, testIdx) in enumerate(folds, start=1):
        train = df.iloc[trainIdx]
        test = df.iloc[testIdx]
        prep = fitPrep(train, run.get("dropWorkExp", False))
        trainFeatures = transformPrep(prep, train)
        testFeatures = transformPrep(prep, test)

        foldRows = []
        for modelName in run["models"]:
            fitStarted = time.time()
            prediction, extra, shapRows = fitModelOnFold(
                run, modelName, repeat, foldIndex, prep, trainFeatures, testFeatures, y[trainIdx]
            )
            if rawTarget:
                metrics = predictionMetrics(yUsd[testIdx], prediction, None)
            else:
                metrics = predictionMetrics(yUsd[testIdx], np.exp(prediction), prediction)
            # The order of the keys is the column order of the csv file.
            foldRows.append(
                {
                    "run": name,
                    "repeat": repeat,
                    "fold": foldIndex,
                    "model": modelName,
                    "n_train": len(trainIdx),
                    "n_test": len(testIdx),
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MedAE": metrics["MedAE"],
                    "R2": metrics["R2"],
                    "MAE_log": metrics["MAE_log"],
                    "fit_seconds": round(time.time() - fitStarted, 1),
                    "extra": json.dumps(extra),
                }
            )
            allShapRows.extend(shapRows)
        rows.extend(foldRows)

        maeText = ", ".join(f"{r['model']} MAE={r['MAE']:.0f}" for r in foldRows)
        print(f"[{name}] fold {position}/{len(folds)} done, elapsed {time.time() - started:.0f}s, {maeText}")

    pd.DataFrame(rows).to_csv(outPath, index=False)
    if allShapRows:
        pd.DataFrame(allShapRows).to_csv(RESULTS_DIR / f"shap_importance_primary{suffix}.csv", index=False)
    print(f"[{name}] written {outPath.name}")


# Save the software versions and the fixed settings to environment.json.
def writeEnvironment():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "catboost": catboost.__version__,
        "cpu_count": os.cpu_count(),
        "catboost_params": CATBOOST_PARAMS,
        "cv": {"k": CV_FOLDS, "seeds": list(CV_SEEDS)},
    }
    (RESULTS_DIR / "environment.json").write_text(json.dumps(info, indent=2))


# Run the experiments chosen in config.py (RUNS_TO_DO, SMOKE_FOLDS, FORCE_RECOMPUTE).
def runExperiments(names=RUNS_TO_DO, nFolds=SMOKE_FOLDS, force=FORCE_RECOMPUTE):
    if "all" in names:
        selected = [run["name"] for run in RUNS]
    else:
        selected = list(names)
    runs = [getRun(name) for name in selected]

    RESULTS_DIR.mkdir(exist_ok=True)
    writeEnvironment()
    df = loadAnalysisData()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        for run in runs:
            runExperiment(run, df, nFolds, force)


if __name__ == "__main__":
    runExperiments()
