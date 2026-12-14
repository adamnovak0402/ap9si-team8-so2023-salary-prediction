# Descriptive tables (results/tables) and figures (results/figures) of the cleaned sample.

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from config import FIGURES_DIR, HYBRID, IN_PERSON, LOG_TARGET, MIN_COUNTRY_N, REMOTE, TABLES_DIR, TARGET, makeOutputDirs
from plots import BLUE, GRID, INK, removeSpines, saveFigure, serifStyle
from prepare import loadCleaned, loadRaw

EXPERIENCE_BINS = [(0, 2), (3, 5), (6, 10), (11, 15), (16, 25), (26, 60)]
EXPERIENCE_LABELS = ["0-2", "3-5", "6-10", "11-15", "16-25", "26+"]
NUMERIC_LABELS = {
    TARGET: "Annual salary (USD)",
    LOG_TARGET: "ln(annual salary)",
    "YearsCodePro": "YearsCodePro (years)",
    "YearsCode": "YearsCode (years)",
    "WorkExp": "WorkExp (years)",
}
CATEGORICAL_COLUMNS = ["Country", "Age", "EdLevel", "RemoteWork", "OrgSize", "ICorPM", "Industry", "DevType"]
NOT_TABULATED = ["ResponseId", TARGET, LOG_TARGET, "inconsistent_experience"]
SHORT_COUNTRY = {
    "United States of America": "United States",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
}
BOX_STYLE = {
    "patch_artist": True,
    "showfliers": False,
    "whis": (5, 95),
    "medianprops": {"color": INK, "linewidth": 1.4},
    "boxprops": {"facecolor": BLUE, "alpha": 0.35, "edgecolor": BLUE},
    "whiskerprops": {"color": BLUE},
    "capprops": {"color": BLUE},
}
TABLES_PRINTED = [
    "numeric_summary",
    "missingness",
    "target_summary",
    "country_coverage",
    "salary_by_country",
    "salary_by_experience",
]


# Mean, median, spread and skewness of the numeric columns.
def numericSummary(df):
    rows = []
    for column, label in NUMERIC_LABELS.items():
        x = df[column]
        rows.append(
            {
                "variable": label,
                "n": int(x.notna().sum()),
                "missing_pct": round(x.isna().mean() * 100, 1),
                "mean": x.mean(),
                "median": x.median(),
                "std": x.std(),
                "min": x.min(),
                "p25": x.quantile(0.25),
                "p75": x.quantile(0.75),
                "max": x.max(),
                "skewness": x.skew(),
            }
        )
    return pd.DataFrame(rows).round(2)


# Number and percentage of missing values in each column.
def missingValues(df):
    columns = [c for c in df.columns if c not in NOT_TABULATED]
    counts = [int(df[c].isna().sum()) for c in columns]
    out = pd.DataFrame({"variable": columns, "n_missing": counts})
    out["missing_pct"] = (out["n_missing"] / len(df) * 100).round(1)
    return out.sort_values("missing_pct", ascending=False)


# Number of categories and the most common category of each categorical column.
def categoricalLevels(df):
    rows = []
    for column in CATEGORICAL_COLUMNS:
        counts = df[column].value_counts()
        rows.append(
            {
                "variable": column,
                "n_levels": len(counts),
                "most_frequent": counts.index[0],
                "most_frequent_pct": round(counts.iloc[0] / df[column].notna().sum() * 100, 1),
            }
        )
    return pd.DataFrame(rows)


# Skewness of the salary before and after the filters and percentiles of the final sample.
def targetSummary(df, rawSalary):
    rows = [
        {"quantity": "Reported salaries before filtering (n)", "value": len(rawSalary)},
        {"quantity": "Skewness before filtering", "value": round(rawSalary.skew(), 1)},
        {"quantity": "Maximum before filtering (USD)", "value": rawSalary.max()},
        {"quantity": "Reported salaries below 1,000 USD (n)", "value": int((rawSalary < 1_000).sum())},
        {"quantity": "Reported salaries above 1,000,000 USD (n)", "value": int((rawSalary > 1_000_000).sum())},
        {"quantity": "Analytic sample (n)", "value": len(df)},
        {"quantity": "Skewness of salary (analytic sample)", "value": round(df[TARGET].skew(), 2)},
        {"quantity": "Skewness of ln(salary) (analytic sample)", "value": round(df[LOG_TARGET].skew(), 2)},
    ]
    for q in [0.05, 0.25, 0.5, 0.75, 0.95]:
        rows.append({"quantity": f"Salary percentile {int(q * 100)} (USD)", "value": round(df[TARGET].quantile(q))})
    return pd.DataFrame(rows)


# Salary in the ten biggest countries and how many countries have at least 100 people.
def salaryByCountry(df):
    counts = df["Country"].value_counts()
    kept = counts[counts >= MIN_COUNTRY_N]
    coverage = pd.DataFrame(
        [
            {
                "countries_total": len(counts),
                f"countries_n_ge_{MIN_COUNTRY_N}": len(kept),
                "share_of_sample_pct": round(kept.sum() / len(df) * 100, 1),
            }
        ]
    )
    top = counts.head(10).index
    grouped = df[df["Country"].isin(top)].groupby("Country")[TARGET]
    table = pd.DataFrame(
        {
            "n": grouped.size(),
            "median_usd": grouped.median(),
            "mean_usd": grouped.mean().round(0),
            "p25_usd": grouped.quantile(0.25),
            "p75_usd": grouped.quantile(0.75),
        }
    ).sort_values("n", ascending=False)
    return table.reset_index(), coverage


# Salary for groups of years of professional experience.
def salaryByExperience(df):
    experience = df["YearsCodePro"]
    rows = []
    for (low, high), label in zip(EXPERIENCE_BINS, EXPERIENCE_LABELS):
        s = df.loc[(experience >= low) & (experience <= high), TARGET]
        rows.append(
            {
                "YearsCodePro": label,
                "n": len(s),
                "median_usd": s.median(),
                "p25_usd": s.quantile(0.25),
                "p75_usd": s.quantile(0.75),
            }
        )
    return pd.DataFrame(rows)


# Format a number like 30000 as "30k".
def thousandsLabel(value, position):
    if value >= 1000:
        return f"{int(value / 1000)}k"
    return f"{int(value)}"


# Log scale salary axis with labels like 10k, 30k, 100k.
def setLogSalaryAxis(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Annual salary (USD, log scale)")


# Same axis look for all boxplots.
def styleAxes(ax):
    removeSpines(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)


# Boxplots of the salary in the ten biggest countries.
def plotByCountry(df, table):
    order = table.sort_values("median_usd")["Country"].tolist()
    sizes = table.set_index("Country")["n"]
    data = [df.loc[df["Country"] == c, TARGET] for c in order]
    labels = [f"{SHORT_COUNTRY.get(c, c)} (n={int(sizes.loc[c]):,})" for c in order]
    with serifStyle():
        fig, ax = plt.subplots(figsize=(5.6, 3.5))
        ax.boxplot(data, orientation="horizontal", tick_labels=labels, widths=0.6, **BOX_STYLE)
        setLogSalaryAxis(ax, [10_000, 30_000, 100_000, 300_000])
        styleAxes(ax)
        saveFigure(fig, FIGURES_DIR, "fig_salary_by_country")


# Median salary and the 25th-75th percentile band by experience.
def plotByExperience(table):
    x = np.arange(len(table))
    with serifStyle():
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.fill_between(
            x, table["p25_usd"], table["p75_usd"], color=BLUE, alpha=0.18, linewidth=0, label="25th-75th percentile"
        )
        ax.plot(x, table["median_usd"], color=BLUE, linewidth=2, marker="o", markersize=5, label="Median")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{label}\n(n={n:,})" for label, n in zip(table["YearsCodePro"], table["n"])])
        ax.set_xlabel("Years of professional coding experience (YearsCodePro)")
        ax.set_ylabel("Annual salary (USD)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(thousandsLabel))
        ax.set_ylim(bottom=0)
        styleAxes(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, loc="upper left")
        saveFigure(fig, FIGURES_DIR, "fig_salary_by_experience")


# Boxplots of the salary by work arrangement for all countries.
def plotByRemote(df):
    order = [IN_PERSON, HYBRID, REMOTE]
    short = ["In-person", "Hybrid", "Remote"]
    data = [df.loc[df["RemoteWork"] == c, TARGET] for c in order]
    labels = [f"{s} (n={len(d):,})" for s, d in zip(short, data)]
    with serifStyle():
        fig, ax = plt.subplots(figsize=(4.6, 2.6))
        ax.boxplot(data, orientation="horizontal", tick_labels=labels, widths=0.55, **BOX_STYLE)
        setLogSalaryAxis(ax, [10_000, 30_000, 100_000, 300_000])
        styleAxes(ax)
        saveFigure(fig, FIGURES_DIR, "fig_salary_by_remote_all_countries")


# Make all descriptive tables and figures.
def runDescribe():
    makeOutputDirs()
    df = loadCleaned()
    rawSalary = loadRaw([TARGET])[TARGET].dropna()

    numericSummary(df).to_csv(TABLES_DIR / "numeric_summary.csv", index=False)
    missingValues(df).to_csv(TABLES_DIR / "missingness.csv", index=False)
    categoricalLevels(df).to_csv(TABLES_DIR / "categorical_levels.csv", index=False)
    targetSummary(df, rawSalary).to_csv(TABLES_DIR / "target_summary.csv", index=False)
    byCountry, coverage = salaryByCountry(df)
    byCountry.to_csv(TABLES_DIR / "salary_by_country.csv", index=False)
    coverage.to_csv(TABLES_DIR / "country_coverage.csv", index=False)
    byExperience = salaryByExperience(df)
    byExperience.to_csv(TABLES_DIR / "salary_by_experience.csv", index=False)

    plotByCountry(df, byCountry)
    plotByExperience(byExperience)
    plotByRemote(df)

    for name in TABLES_PRINTED:
        print(f"\n== {name}")
        print(pd.read_csv(TABLES_DIR / f"{name}.csv").to_string(index=False))


if __name__ == "__main__":
    runDescribe()
