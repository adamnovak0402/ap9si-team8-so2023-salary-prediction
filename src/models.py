# The models: OLS, ridge with interactions, median (LAD) regression and CatBoost (fixed and tuned).

import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold

from config import (
    CATBOOST_PARAMS,
    CATEGORICAL,
    LAD_EPS,
    LAD_ITERATIONS,
    LAD_JITTER,
    RIDGE_ALPHAS,
    RIDGE_INNER_FOLDS,
    TUNE_GRID,
    TUNE_INNER_FOLDS,
    TUNE_ITER,
    TUNE_MAX_ITERATIONS,
    VALIDATION_SHARE,
)
from features import fitScaler, makeDesignMatrix

# Model names as they are written in the result files.
LINREG = "LinReg"
RIDGE = "Ridge"
CATBOOST = "CatBoost"
CATBOOST_TUNED = "CatBoostTuned"
CATBOOST_RESTRICTED = "CatBoostCE"


# Median linear regression, solved by iteratively reweighted least squares.
def fitLad(X, y):
    design = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    for _ in range(LAD_ITERATIONS):
        weights = 1.0 / np.maximum(np.abs(y - design @ beta), LAD_EPS)
        gram = (design * weights[:, None]).T @ design
        rhs = (design * weights[:, None]).T @ y
        beta = np.linalg.lstsq(gram + LAD_JITTER * np.eye(len(gram)), rhs, rcond=None)[0]
    return beta


# Fit OLS, ridge or LAD regression and predict the test fold. Returns (prediction, extra info).
def fitPredictLinear(modelName, trainFeatures, yTrain, testFeatures, prep, objective):
    useInteractions = modelName == RIDGE
    mean, std = fitScaler(trainFeatures, prep)
    xTrain = makeDesignMatrix(trainFeatures, prep, mean, std, useInteractions)
    xTest = makeDesignMatrix(testFeatures, prep, mean, std, useInteractions)

    if modelName == RIDGE:
        ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=RIDGE_INNER_FOLDS).fit(xTrain, yTrain)
        return ridge.predict(xTest), {"alpha": float(ridge.alpha_)}
    if objective == "median":
        beta = fitLad(xTrain, yTrain)
        return np.column_stack([np.ones(len(xTest)), xTest]) @ beta, {}
    ols = LinearRegression().fit(xTrain, yTrain)
    return ols.predict(xTest), {}


# CatBoost loss: MAE for the median run, RMSE otherwise.
def lossName(objective):
    if objective == "median":
        return "MAE"
    return "RMSE"


# Positions of the categorical columns in the feature table.
def categoricalIndexes(features, onlyPresent):
    columns = list(features.columns)
    return [columns.index(c) for c in CATEGORICAL if not onlyPresent or c in columns]


# Random split of the training fold into a fitting part and a part for early stopping.
def validationSplit(nRows, seed):
    indices = np.random.RandomState(seed).permutation(nRows)
    nVal = int(round(VALIDATION_SHARE * nRows))
    return indices[nVal:], indices[:nVal]


# Fit CatBoost with the fixed settings (or tuned ones) and early stopping on 10 % of the fold.
# Returns the model and the positions of the categorical columns.
def fitCatBoost(features, y, seed, objective, tuned=None):
    catIdx = categoricalIndexes(features, True)
    fitIdx, valIdx = validationSplit(len(features), seed)
    params = dict(CATBOOST_PARAMS)
    params["loss_function"] = lossName(objective)
    if tuned is not None:
        params.update(tuned)
    model = CatBoostRegressor(**params)
    model.fit(
        Pool(features.iloc[fitIdx], y[fitIdx], cat_features=catIdx),
        eval_set=Pool(features.iloc[valIdx], y[valIdx], cat_features=catIdx),
    )
    return model, catIdx


# Predict with a fitted CatBoost model.
def predictCatBoost(model, catIdx, features):
    return model.predict(Pool(features, cat_features=catIdx))


# Inner 3-fold random search over depth, learning rate and L2 (only for the tuned sensitivity run).
def tuneCatBoost(features, y, seed, objective):
    rng = np.random.RandomState(seed)
    candidates = [TUNE_GRID[i] for i in rng.choice(len(TUNE_GRID), TUNE_ITER, replace=False)]
    catIdx = categoricalIndexes(features, False)
    inner = list(KFold(TUNE_INNER_FOLDS, shuffle=True, random_state=seed).split(features))

    best = candidates[0]
    bestScore = np.inf
    for candidate in candidates:
        scores = []
        for fitIdx, valIdx in inner:
            params = dict(CATBOOST_PARAMS)
            params.update(candidate)
            params["iterations"] = TUNE_MAX_ITERATIONS
            params["loss_function"] = lossName(objective)
            model = CatBoostRegressor(**params)
            model.fit(
                Pool(features.iloc[fitIdx], y[fitIdx], cat_features=catIdx),
                eval_set=Pool(features.iloc[valIdx], y[valIdx], cat_features=catIdx),
            )
            prediction = np.exp(model.predict(Pool(features.iloc[valIdx], cat_features=catIdx)))
            scores.append(np.mean(np.abs(prediction - np.exp(y[valIdx]))))
        if np.mean(scores) < bestScore:
            best = candidate
            bestScore = np.mean(scores)
    return best


# Name of the survey question that a CatBoost feature comes from.
def shapGroup(column):
    if column == "WorkExp_missing":
        return "WorkExp"
    if column.startswith("lang_"):
        return "Languages"
    if column.startswith("emp_"):
        return "Employment"
    return column


# Mean absolute SHAP value (log scale) of every survey question on the test fold.
def shapImportance(model, catIdx, testFeatures):
    shapValues = model.get_feature_importance(Pool(testFeatures, cat_features=catIdx), type="ShapValues")
    shapValues = shapValues[:, :-1]
    groups = np.array([shapGroup(c) for c in testFeatures.columns])
    importance = {}
    for g in dict.fromkeys(groups):
        importance[g] = float(np.mean(np.abs(shapValues[:, groups == g].sum(axis=1))))
    return importance
