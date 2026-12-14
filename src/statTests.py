# Statistics: corrected t-test, comparison of two models, Holm correction, error metrics and OLS with HC3.

import numpy as np
from scipy import stats

from config import ALPHA, CONFIDENCE, PRACTICAL_THRESHOLD, TEST_TRAIN_RATIO


# Corrected resampled t-test (Nadeau-Bengio) for the mean of the fold differences.
def correctedTTest(x, mu0=0.0):
    k = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = np.sqrt((1 / k + TEST_TRAIN_RATIO) * sd**2)
    t = (mean - mu0) / se
    tCrit = stats.t.ppf(CONFIDENCE, k - 1)
    return {
        "k": k,
        "mean": mean,
        "sd": sd,
        "se_corrected": se,
        "t": t,
        "df": k - 1,
        "p_one_sided": stats.t.sf(t, k - 1),
        "p_two_sided": 2 * stats.t.sf(abs(t), k - 1),
        "ci_low": mean - tCrit * se,
        "ci_high": mean + tCrit * se,
        "d_z": (mean - mu0) / sd,
    }


# Compare two models on the same folds, difference = MAE_base - MAE_new (positive means new is better).
# The keys of the returned dict are the columns of tests.csv.
def compareModels(base, new, label, kind):
    diff = base.to_numpy() - new.to_numpy()
    result = correctedTTest(diff)
    maeBase = base.mean()
    wilcoxon = stats.wilcoxon(diff, alternative="greater")
    shapiro = stats.shapiro(diff)
    delta = result["mean"] / maeBase
    significant = bool(result["p_one_sided"] < ALPHA)
    return {
        "comparison": label,
        "kind": kind,
        "MAE_base": maeBase,
        "MAE_new": new.mean(),
        "mean_diff_usd": result["mean"],
        "t": result["t"],
        "df": result["df"],
        "p_one_sided": result["p_one_sided"],
        "p_two_sided": result["p_two_sided"],
        "ci_low_usd": result["ci_low"],
        "ci_high_usd": result["ci_high"],
        "delta": delta,
        "delta_ci_low": result["ci_low"] / maeBase,
        "delta_ci_high": result["ci_high"] / maeBase,
        "d_z": result["d_z"],
        "wilcoxon_p": wilcoxon.pvalue,
        "shapiro_p": shapiro.pvalue,
        "reject_H0": significant,
        "practically_relevant": significant and bool(delta >= PRACTICAL_THRESHOLD),
    }


# Holm correction of a list of p-values (returned in the same order).
def holmCorrection(p):
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


# MAE, RMSE, median error and R2 in USD, plus MAE on the log scale if we have the log prediction.
def predictionMetrics(yUsd, predUsd, predLog=None):
    error = predUsd - yUsd
    if predLog is not None:
        maeLog = np.mean(np.abs(predLog - np.log(yUsd)))
    else:
        maeLog = np.nan
    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error**2)),
        "MedAE": np.median(np.abs(error)),
        "R2": 1 - np.sum(error**2) / np.sum((yUsd - yUsd.mean()) ** 2),
        "MAE_log": maeLog,
    }


# Ordinary least squares with HC3 robust standard errors. Returns beta, se, degrees of freedom and R2.
def olsHc3(y, X):
    n, k = X.shape
    xtxInv = np.linalg.inv(X.T @ X)
    beta = xtxInv @ X.T @ y
    resid = y - X @ beta
    leverage = np.einsum("ij,jk,ik->i", X, xtxInv, X)
    meat = (X * (resid / (1 - leverage))[:, None] ** 2).T @ X
    cov = xtxInv @ meat @ xtxInv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)
    return beta, se, n - k, r2


# Cohen's d of two groups with the pooled standard deviation.
def cohenD(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled
