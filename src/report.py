# Statistical tests, tables and figures made from the fold results of experiment.py.
# Main test: corrected t-test on the 30 paired MAE values (one-sided, alpha 0.05) and the 5 % MAE reduction rule.
# Ridge, RQ2 and the sensitivity runs get the same test and the Holm correction.

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import FIGURES_DIR, PRACTICAL_THRESHOLD, RESULTS_DIR, TABLES_DIR, makeOutputDirs
from models import CATBOOST, CATBOOST_RESTRICTED, CATBOOST_TUNED, LINREG, RIDGE
from plots import BLUE, GREY, GRID, INK, ORANGE, removeSpines, saveFigure, serifStyle
from statTests import compareModels, holmCorrection

SENSITIVITY_LABELS = {
    "trim_5_95": "Target trimmed to 5th-95th percentile",
    "bounds_5k_500k": "Bounds 5,000-500,000 USD",
    "drop_workexp": "WorkExp dropped",
    "raw_target": "Raw (untransformed) target",
    "median_objective": "Median objective (LAD vs. CatBoost MAE loss)",
    "tuned_catboost": "Tuned CatBoost (vs. OLS of the primary run)",
    "consistent_experience": "Inconsistent age/experience rows removed",
}
METRICS = ["MAE", "RMSE", "MedAE", "R2", "MAE_log"]
RQ2_LABEL = "RQ2: full CatBoost vs. CatBoost with country + experience only"
HOLM_FAMILY = ["secondary", "sensitivity", "rq2"]


# Read all fold_results_<run>.csv files (the quick "smoke" runs are skipped).
def loadRuns():
    runs = {}
    for path in sorted(RESULTS_DIR.glob("fold_results_*.csv")):
        name = path.stem.replace("fold_results_", "")
        if "smoke" in name:
            continue
        runs[name] = pd.read_csv(path)
    if "primary" not in runs:
        raise FileNotFoundError("results/fold_results_primary.csv is missing; run experiment.py first.")
    return runs


# MAE of one model on all folds, sorted by repeat and fold.
def maeOfModel(df, modelName):
    rows = df[df["model"] == modelName].sort_values(["repeat", "fold"])
    return rows.set_index(["repeat", "fold"])["MAE"]


# Mean and standard deviation of every metric for each model of the primary run.
def modelMetrics(primary):
    rows = []
    for modelName, group in primary.groupby("model"):
        row = {"model": modelName, "folds": len(group)}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


# All paired tests: primary, ridge, RQ2 and the sensitivity runs.
def runTests(runs):
    primary = runs["primary"]
    label = "Primary: OLS vs. CatBoost"
    results = [compareModels(maeOfModel(primary, LINREG), maeOfModel(primary, CATBOOST), label, "primary")]

    if RIDGE in set(primary["model"]):
        label = "Secondary: ridge + interactions vs. CatBoost"
        results.append(compareModels(maeOfModel(primary, RIDGE), maeOfModel(primary, CATBOOST), label, "secondary"))

    if "ce_only" in runs:
        base = maeOfModel(runs["ce_only"], CATBOOST_RESTRICTED)
        results.append(compareModels(base, maeOfModel(primary, CATBOOST), RQ2_LABEL, "rq2"))

    for name, label in SENSITIVITY_LABELS.items():
        if name not in runs:
            continue
        df = runs[name]
        if name == "tuned_catboost":
            base = maeOfModel(primary, LINREG)
            new = maeOfModel(df, CATBOOST_TUNED)
        else:
            base = maeOfModel(df, LINREG)
            new = maeOfModel(df, CATBOOST)
        results.append(compareModels(base, new, label, "sensitivity"))
    return results


# Put the tests in a table and add Holm adjusted p-values for the secondary tests.
def testsTable(results):
    tests = pd.DataFrame(results)
    family = list(tests.index[tests["kind"].isin(HOLM_FAMILY)])
    adjusted = holmCorrection(np.array([tests.loc[i, "p_one_sided"] for i in family]))
    tests["p_holm"] = np.nan
    for position, index in enumerate(family):
        tests.loc[index, "p_holm"] = adjusted[position]
    return tests


# Share of each attribute in the total SHAP importance of each fold.
def importanceShares(shap):
    wide = shap.pivot_table(index=["repeat", "fold"], columns="attribute", values="importance")
    return wide.div(wide.sum(axis=1), axis=0)


# Histogram and Q-Q plot of the fold differences MAE(OLS) - MAE(CatBoost).
def plotPairedDifferences(differences):
    with serifStyle():
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))

        ax = axes[0]
        ax.hist(differences, bins=10, color=BLUE, alpha=0.6, edgecolor="white")
        ax.axvline(differences.mean(), color=INK, linewidth=1.4)
        ax.axvline(0, color=GREY, linestyle="--", linewidth=1)
        ax.set_xlabel("MAE(OLS) - MAE(CatBoost) per fold (USD)")
        ax.set_ylabel("Number of folds")
        removeSpines(ax)

        ax = axes[1]
        (osm, osr), (slope, intercept, _) = stats.probplot(differences, dist="norm")
        ax.scatter(osm, osr, s=14, color=BLUE)
        ax.plot(osm, slope * np.array(osm) + intercept, color=INK, linewidth=1)
        ax.set_xlabel("Theoretical normal quantiles")
        ax.set_ylabel("Ordered differences (USD)")
        removeSpines(ax)

        saveFigure(fig, FIGURES_DIR, "fig_paired_differences")


# Forest plot of the relative MAE reduction of CatBoost with its 95 % interval.
def plotSensitivity(tests):
    sub = tests[tests["kind"].isin(["primary", "secondary", "sensitivity"])].iloc[::-1]
    with serifStyle():
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        y = np.arange(len(sub))
        lowerError = (sub["delta"] - sub["delta_ci_low"]) * 100
        upperError = (sub["delta_ci_high"] - sub["delta"]) * 100
        ax.errorbar(
            sub["delta"] * 100,
            y,
            xerr=[lowerError, upperError],
            fmt="o",
            color=BLUE,
            ecolor=BLUE,
            capsize=3,
            markersize=4,
        )
        ax.axvline(0, color=GREY, linestyle="--", linewidth=1)
        ax.axvline(PRACTICAL_THRESHOLD * 100, color=ORANGE, linestyle=":", linewidth=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["comparison"], fontsize=7.5)
        ax.set_xlabel("Relative MAE reduction of CatBoost (%)")
        removeSpines(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        saveFigure(fig, FIGURES_DIR, "fig_sensitivity")


# Make the metric table, the tests, the SHAP shares, summary.json and the figures.
def buildReport():
    makeOutputDirs()
    runs = loadRuns()
    primary = runs["primary"]

    metrics = modelMetrics(primary)
    metrics.to_csv(TABLES_DIR / "model_metrics.csv", index=False)

    tests = testsTable(runTests(runs))

    shapPath = RESULTS_DIR / "shap_importance_primary.csv"
    if shapPath.exists():
        shares = importanceShares(pd.read_csv(shapPath))
        meanShares = shares.mean().sort_values(ascending=False).rename("mean_share")
        meanShares.to_csv(TABLES_DIR / "importance_share.csv")
    tests.to_csv(TABLES_DIR / "tests.csv", index=False)

    differences = (maeOfModel(primary, LINREG) - maeOfModel(primary, CATBOOST)).to_numpy()
    plotPairedDifferences(differences)
    plotSensitivity(tests)

    rq2Rows = tests[tests["kind"] == "rq2"]
    rq2 = rq2Rows.iloc[0].to_dict() if len(rq2Rows) else None
    summary = {"primary": tests.iloc[0].to_dict(), "rq2": rq2, "n_runs": list(runs)}
    (TABLES_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    columns = [
        "comparison", "MAE_base", "MAE_new", "t", "p_one_sided", "p_two_sided", "delta", "delta_ci_low",
        "delta_ci_high", "d_z", "wilcoxon_p", "p_holm", "practically_relevant",
    ]
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.4g}"):
        print(metrics.to_string(index=False) + "\n")
        print(tests[columns].to_string(index=False))


if __name__ == "__main__":
    buildReport()
