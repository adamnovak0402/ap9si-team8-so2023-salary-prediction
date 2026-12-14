# Loads the survey, keeps full-time employees with a salary of 1,000-1,000,000 USD and cleans the columns.
# Grouping of rare categories, imputation and scaling are done later inside the CV folds (features.py).

import numpy as np
import pandas as pd

from config import (
    AGE_UPPER,
    CLEANED_CSV,
    FULL_TIME,
    KEEP_COLUMNS,
    LOG_TARGET,
    MIN_WORKING_AGE,
    RAW_CSV,
    SALARY_MAX,
    SALARY_MIN,
    TABLES_DIR,
    TARGET,
    YEARS_TEXT,
    makeOutputDirs,
)


# Read the raw survey file.
def loadRaw(columns=None):
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing {RAW_CSV}. Run unzipData.py first or see README.md.")
    return pd.read_csv(RAW_CSV, usecols=columns)


# Read the cleaned sample made by this script.
def loadCleaned():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(f"Missing {CLEANED_CSV}. Run prepare.py first.")
    return pd.read_csv(CLEANED_CSV)


# Convert the years columns to numbers, the text answers are mapped by hand.
def yearsToNumber(column):
    return pd.to_numeric(column.replace(YEARS_TEXT), errors="coerce")


# Table of True/False values, True means the answer is not possible (for example working before age 14).
def consistencyRules(df):
    ageUpper = df["Age"].map(AGE_UPPER)
    rules = pd.DataFrame(
        {
            "YearsCodePro > age - 14 (professional work before age 14)": df["YearsCodePro"]
            > ageUpper - MIN_WORKING_AGE,
            "WorkExp > age - 14 (work before age 14)": df["WorkExp"] > ageUpper - MIN_WORKING_AGE,
            "YearsCodePro > YearsCode (professional > total coding years)": df["YearsCodePro"] > df["YearsCode"],
            "YearsCode > age (coding for longer than alive)": df["YearsCode"] > ageUpper,
        },
        index=df.index,
    )
    return rules.fillna(False)


# Apply the filters and count how many people are left after each step.
def filterPopulation(df):
    fullTime = df["Employment"].fillna("").str.contains(FULL_TIME, regex=False)
    hasSalary = df[TARGET].notna()
    inBounds = df[TARGET].between(SALARY_MIN, SALARY_MAX)

    labels = [
        "All respondents",
        "Reported yearly compensation (ConvertedCompYearly not missing)",
        "... and employed full-time",
        f"... and salary within {SALARY_MIN:,}-{SALARY_MAX:,} USD (analytic sample)",
    ]
    masks = [
        pd.Series(True, index=df.index),
        hasSalary,
        hasSalary & fullTime,
        hasSalary & fullTime & inBounds,
    ]
    flow = pd.DataFrame({"step": labels, "n": [int(mask.sum()) for mask in masks]})
    flow["share_of_all_pct"] = (flow["n"] / flow["n"].iloc[0] * 100).round(1)
    sample = df[masks[-1]].copy()
    return sample, flow


# Keep only the columns we need, convert years to numbers and add ln(salary) and the consistency flag.
def cleanData(df):
    df = df[KEEP_COLUMNS].copy()
    df["YearsCode"] = yearsToNumber(df["YearsCode"])
    df["YearsCodePro"] = yearsToNumber(df["YearsCodePro"])
    df["WorkExp"] = pd.to_numeric(df["WorkExp"], errors="coerce")
    df[LOG_TARGET] = np.log(df[TARGET])
    df["inconsistent_experience"] = consistencyRules(df).any(axis=1)
    return df.reset_index(drop=True)


# Count the rows that break each consistency rule.
def qualityTable(cleaned):
    rules = consistencyRules(cleaned)
    names = list(rules.columns) + ["Any rule (rows flagged as inconsistent)"]
    counts = [int(rules[column].sum()) for column in rules.columns] + [int(rules.any(axis=1).sum())]
    quality = pd.DataFrame({"rule": names, "n": counts})
    quality["share_of_sample_pct"] = (quality["n"] / len(cleaned) * 100).round(2)
    return quality


# Split a "a;b;c" answer into a set of answers.
def splitAnswers(value, strip):
    parts = [part for part in value.split(";") if part]
    if strip:
        parts = [part.strip() for part in parts]
    return frozenset(parts)


# Cleaned sample with languages and employment turned into sets (used by the experiment).
def loadAnalysisData():
    df = loadCleaned()
    df["lang_set"] = df["LanguageHaveWorkedWith"].fillna("").map(lambda s: splitAnswers(s, False))
    df["emp_set"] = df["Employment"].fillna("").map(lambda s: splitAnswers(s, True))
    return df


# Run the whole preparation and write the results.
def prepareData():
    raw = loadRaw()
    if not raw["ResponseId"].is_unique:
        raise ValueError("ResponseId is expected to be unique")

    sample, flow = filterPopulation(raw)
    cleaned = cleanData(sample)
    quality = qualityTable(cleaned)

    makeOutputDirs()
    quality.to_csv(TABLES_DIR / "data_quality.csv", index=False)
    flow.to_csv(TABLES_DIR / "sample_flow.csv", index=False)
    cleaned.to_csv(CLEANED_CSV, index=False)

    print(flow.to_string(index=False))
    print("\n" + quality.to_string(index=False))
    print(f"\nRaw: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    print(f"Analytic sample: {len(cleaned):,} rows, {cleaned['Country'].nunique()} countries")
    print(f"Written: {CLEANED_CSV}")


if __name__ == "__main__":
    prepareData()
