# RQ3: do developers in one country (Germany by default) earn less when they work fully remote than in the office?
# Model: ln(salary) = b0 + b1*Remote + b2*Hybrid + b3*Exp + b4*Exp^2 + role + organisation size, HC3 errors.
# H0: b1 >= 0, H1: b1 < 0 (one-sided, alpha 0.05). Reference: in person, back-end developer, 100-499 employees.
# Output: results/tables/rq3_model.csv, rq3_robustness.csv, rq3_descriptive.csv and fig_salary_by_remote.

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

from config import (
    CONFIDENCE,
    FIGURES_DIR,
    HYBRID,
    IN_PERSON,
    LOG_TARGET,
    REMOTE,
    RQ3_COUNTRY,
    TABLES_DIR,
    TARGET,
    makeOutputDirs,
)
from features import EDUCATION_GROUPS, ORG_GROUPS, ORG_MAP, ROLES, educationGroup, roleGroup
from plots import BLUE, INK, saveFigure
from prepare import loadCleaned
from statTests import cohenD, olsHc3

REFERENCE_ORG = "100-499"


# Take the people from one country and remove the rows we cannot use. Returns a dict with the samples and counts.
def selectSample(df, country):
    countryAll = df[df["Country"] == country]
    kept = countryAll[~countryAll["inconsistent_experience"]]
    nRemoved = len(countryAll) - len(kept)

    # Organisation size "I don't know" cannot be used as a control.
    nOrgUnknown = int((~kept["OrgSize"].isin(ORG_MAP)).sum())
    kept = kept[kept["OrgSize"].isin(ORG_MAP)]

    # Years of professional experience is a control, so it must not be missing.
    nExpMissing = int(kept["YearsCodePro"].isna().sum())
    kept = kept[kept["YearsCodePro"].notna()]

    twoArrangements = kept[kept["RemoteWork"].isin([REMOTE, IN_PERSON])]
    return {
        "countryRows": len(countryAll),
        "analysis": kept,
        "twoArrangements": twoArrangements,
        "nRemovedInconsistent": nRemoved,
        "nRemovedOrgUnknown": nOrgUnknown,
        "nRemovedExperienceMissing": nExpMissing,
    }


# Design matrix of the regression. Returns the matrix and the names of the columns.
def designMatrix(df, hybrid=False, education=False):
    experience = df["YearsCodePro"].to_numpy()
    columns = {
        "Intercept": np.ones(len(df)),
        "Remote": (df["RemoteWork"] == REMOTE).astype(float).to_numpy(),
    }
    if hybrid:
        columns["Hybrid"] = (df["RemoteWork"] == HYBRID).astype(float).to_numpy()
    columns["Experience (years)"] = experience
    columns["Experience squared"] = experience**2

    role = df["DevType"].map(roleGroup)
    for name in ROLES[1:]:
        columns[f"Role: {name}"] = (role == name).astype(float).to_numpy()

    organisation = df["OrgSize"].map(ORG_MAP)
    for name in ORG_GROUPS:
        if name != REFERENCE_ORG:
            columns[f"Organisation size: {name}"] = (organisation == name).astype(float).to_numpy()

    if education:
        degree = df["EdLevel"].map(educationGroup)
        for name in EDUCATION_GROUPS[1:]:
            columns[f"Education: {name}"] = (degree == name).astype(float).to_numpy()

    return np.column_stack(list(columns.values())), list(columns)


# Fit the regression and return the table of coefficients, p-values, intervals and relative effects.
def fitModel(df, hybrid=False, education=False):
    X, names = designMatrix(df, hybrid, education)
    beta, se, dof, r2 = olsHc3(df[LOG_TARGET].to_numpy(), X)
    t = beta / se
    tCrit = stats.t.ppf(CONFIDENCE, dof)
    out = pd.DataFrame(
        {
            "term": names,
            "coef_ln": beta,
            "se_hc3": se,
            "t": t,
            "df": dof,
            "p_two_sided": 2 * stats.t.sf(np.abs(t), dof),
            "p_one_sided_less": stats.t.cdf(t, dof),
            "ci_low_ln": beta - tCrit * se,
            "ci_high_ln": beta + tCrit * se,
        }
    )
    out["rel_effect"] = np.exp(out["coef_ln"]) - 1
    out["rel_ci_low"] = np.exp(out["ci_low_ln"]) - 1
    out["rel_ci_high"] = np.exp(out["ci_high_ln"]) - 1
    out["n"] = len(df)
    out["R2"] = r2
    return out


# Rows with the Remote (and Hybrid) coefficient of one regression, for the robustness table.
def regressionRows(label, df, hybrid=False, education=False):
    table = fitModel(df, hybrid, education)
    rows = []
    for term in ["Remote", "Hybrid"]:
        if term not in set(table["term"]):
            continue
        r = table[table["term"] == term].iloc[0]
        rows.append(
            {
                "model": label,
                "term": term,
                "n": int(r["n"]),
                "coef_ln": r["coef_ln"],
                "se_hc3": r["se_hc3"],
                "t": r["t"],
                "p_one_sided_less": r["p_one_sided_less"],
                "p_two_sided": r["p_two_sided"],
                "rel_effect": r["rel_effect"],
                "rel_ci_low": r["rel_ci_low"],
                "rel_ci_high": r["rel_ci_high"],
                "mann_whitney_p_one_sided_less": None,
                "cohen_d": None,
            }
        )
    return rows


# Welch and Mann-Whitney test of remote vs. in person without any controls.
def unadjustedRow(two):
    remote = two.loc[two["RemoteWork"] == REMOTE, LOG_TARGET]
    inPerson = two.loc[two["RemoteWork"] == IN_PERSON, LOG_TARGET]
    welch = stats.ttest_ind(remote, inPerson, equal_var=False, alternative="less")
    interval = stats.ttest_ind(remote, inPerson, equal_var=False).confidence_interval(0.95)
    mannWhitney = stats.mannwhitneyu(remote, inPerson, alternative="less")
    return {
        "model": "Unadjusted Welch test",
        "term": "Remote",
        "n": len(two),
        "coef_ln": remote.mean() - inPerson.mean(),
        "se_hc3": None,
        "t": welch.statistic,
        "p_one_sided_less": welch.pvalue,
        "p_two_sided": 2 * min(welch.pvalue, 1 - welch.pvalue),
        "rel_effect": np.exp(remote.mean() - inPerson.mean()) - 1,
        "rel_ci_low": np.exp(interval.low) - 1,
        "rel_ci_high": np.exp(interval.high) - 1,
        "mann_whitney_p_one_sided_less": mannWhitney.pvalue,
        "cohen_d": cohenD(remote, inPerson),
    }


# Robustness checks: main model, without hybrid, with education and the test without controls.
def robustnessTable(sample):
    rows = []
    rows += regressionRows("Main model (all arrangements, hybrid as a separate group)", sample["analysis"], hybrid=True)
    rows += regressionRows("Remote vs. in person only (hybrid dropped)", sample["twoArrangements"])
    rows += regressionRows("Education added to the controls", sample["analysis"], hybrid=True, education=True)
    rows.append(unadjustedRow(sample["twoArrangements"]))
    return pd.DataFrame(rows)


# Salary and experience for each work arrangement, with the numbers of removed people.
def descriptiveTable(sample):
    analysis = sample["analysis"]
    desc = (
        analysis.assign(arrangement=analysis["RemoteWork"].replace({HYBRID: "Hybrid"}))
        .groupby("arrangement")
        .agg(
            n=(TARGET, "size"),
            median_usd=(TARGET, "median"),
            mean_ln=(LOG_TARGET, "mean"),
            sd_ln=(LOG_TARGET, "std"),
            median_experience=("YearsCodePro", "median"),
        )
        .reset_index()
    )
    desc.insert(0, "n_removed_inconsistent", sample["nRemovedInconsistent"])
    desc.insert(1, "n_removed_org_unknown", sample["nRemovedOrgUnknown"])
    desc.insert(2, "n_removed_experience_missing", sample["nRemovedExperienceMissing"])
    return desc


# Boxplot of the salary by work arrangement (log scale, whiskers at the 5th and 95th percentile).
def plotByArrangement(df):
    order = [IN_PERSON, HYBRID, REMOTE]
    short = ["In-person", "Hybrid", "Remote"]
    data = [df.loc[df["RemoteWork"] == c, TARGET] for c in order]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    ax.boxplot(
        data,
        vert=False,
        tick_labels=[f"{s} (n={len(d)})" for s, d in zip(short, data)],
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        widths=0.55,
        medianprops={"color": INK, "linewidth": 1.4},
        boxprops={"facecolor": BLUE, "alpha": 0.35, "edgecolor": BLUE},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
    )
    ax.set_xscale("log")
    ax.set_xticks([10_000, 30_000, 100_000])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Annual salary (USD, log scale)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    saveFigure(fig, FIGURES_DIR, "fig_salary_by_remote")


# Fit the RQ3 model for one country and save the tables and the figure.
def runRq3(country=RQ3_COUNTRY):
    makeOutputDirs()
    sample = selectSample(loadCleaned(), country)

    mainModel = fitModel(sample["analysis"], hybrid=True)
    mainModel.to_csv(TABLES_DIR / "rq3_model.csv", index=False)
    robustness = robustnessTable(sample)
    robustness.to_csv(TABLES_DIR / "rq3_robustness.csv", index=False)
    descriptive = descriptiveTable(sample)
    descriptive.to_csv(TABLES_DIR / "rq3_descriptive.csv", index=False)
    plotByArrangement(sample["analysis"])

    print(
        f"{country} sample {sample['countryRows']} -> {len(sample['analysis'])} after removing "
        f"{sample['nRemovedInconsistent']} inconsistent rows, {sample['nRemovedOrgUnknown']} with unknown "
        f"organisation size and {sample['nRemovedExperienceMissing']} with missing experience; "
        f"remote vs in-person n = {len(sample['twoArrangements'])}"
    )
    print(f"R2 = {mainModel['R2'].iloc[0]:.3f}")
    columns = [
        "term", "coef_ln", "se_hc3", "t", "p_one_sided_less", "p_two_sided", "rel_effect", "rel_ci_low", "rel_ci_high",
    ]
    with pd.option_context("display.width", 220, "display.float_format", lambda v: f"{v:.4g}", "display.max_columns", 30):
        print(mainModel[columns].to_string(index=False))
        print(robustness.to_string(index=False))
        print(descriptive.to_string(index=False))


if __name__ == "__main__":
    runRq3()
