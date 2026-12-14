# Building the model inputs. Everything learned from data (rare countries, top languages, medians, scaling)
# is learned only on the training fold, so the test fold does not leak into the model.

import numpy as np
import pandas as pd

from config import CATEGORICAL, FULL_TIME, MIN_COUNTRY_N, MIN_EMPLOYMENT_N, N_LANGUAGES

# groups used in RQ3
ROLES = [
    "Back-end developer",
    "Full-stack developer",
    "Front-end developer",
    "Other developer",
    "Non-developer role",
]
ORG_GROUPS = ["Under 20", "20-99", "100-499", "500-4,999", "5,000 or more"]
ORG_MAP = {
    "Just me - I am a freelancer, sole proprietor, etc.": "Under 20",
    "2 to 9 employees": "Under 20",
    "10 to 19 employees": "Under 20",
    "20 to 99 employees": "20-99",
    "100 to 499 employees": "100-499",
    "500 to 999 employees": "500-4,999",
    "1,000 to 4,999 employees": "500-4,999",
    "5,000 to 9,999 employees": "5,000 or more",
    "10,000 or more employees": "5,000 or more",
}
EDUCATION_GROUPS = [
    "Secondary or no degree",
    "Bachelor's or associate",
    "Master's",
    "Doctorate or professional",
]
EDUCATION_PREFIXES = [
    ("Secondary", EDUCATION_GROUPS[0]),
    ("Some college", EDUCATION_GROUPS[0]),
    ("Associate", EDUCATION_GROUPS[1]),
    ("Bachelor", EDUCATION_GROUPS[1]),
    ("Master", EDUCATION_GROUPS[2]),
    ("Professional degree", EDUCATION_GROUPS[3]),
]


# Put the DevType answer into one of five role groups (back-end is the reference).
def roleGroup(devType):
    if devType == "Developer, back-end":
        return ROLES[0]
    if devType == "Developer, full-stack":
        return ROLES[1]
    if devType == "Developer, front-end":
        return ROLES[2]
    if isinstance(devType, str) and devType.startswith("Developer"):
        return ROLES[3]
    return ROLES[4]


# Put the EdLevel answer into one of four education groups.
def educationGroup(education):
    if isinstance(education, str):
        for prefix, group in EDUCATION_PREFIXES:
            if education.startswith(prefix):
                return group
    return EDUCATION_GROUPS[0]


# preprocessing inside the folds


# Learn the categories, top languages and medians from the training fold. Returns a dict.
def fitPrep(train, dropWorkExp=False):
    countryCounts = train["Country"].value_counts()
    countries = set(countryCounts[countryCounts >= MIN_COUNTRY_N].index)

    langCounts = pd.Series([lang for langs in train["lang_set"] for lang in langs]).value_counts()
    langs = list(langCounts.index[:N_LANGUAGES])

    empCounts = pd.Series([emp for emps in train["emp_set"] for emp in emps]).value_counts()
    emps = [emp for emp in empCounts.index if emp != FULL_TIME and empCounts[emp] >= MIN_EMPLOYMENT_N]

    levels = {}
    for column in CATEGORICAL:
        if column != "Country":
            levels[column] = sorted(set(train[column].fillna("Unknown")) | {"Unknown"})
    levels["Country"] = sorted(countries | {"Other"})

    median = {"YearsCodePro": train["YearsCodePro"].median(), "WorkExp": train["WorkExp"].median()}

    return {
        "dropWorkExp": dropWorkExp,
        "countries": countries,
        "langs": langs,
        "emps": emps,
        "levels": levels,
        "median": median,
    }


# Make the feature table of a fold with what fitPrep learned (new categories become Other/Unknown).
def transformPrep(prep, df):
    features = pd.DataFrame(index=df.index)
    features["Country"] = df["Country"].where(df["Country"].isin(prep["countries"]), "Other")
    for column in CATEGORICAL[1:]:
        values = df[column].fillna("Unknown")
        features[column] = values.where(values.isin(prep["levels"][column]), "Unknown")

    features["YearsCodePro"] = df["YearsCodePro"].fillna(prep["median"]["YearsCodePro"])
    if not prep["dropWorkExp"]:
        features["WorkExp"] = df["WorkExp"].fillna(prep["median"]["WorkExp"])
        features["WorkExp_missing"] = df["WorkExp"].isna().astype(float)

    features["lang_count"] = df["lang_set"].map(len).astype(float)
    for lang in prep["langs"]:
        features[f"lang_{lang}"] = df["lang_set"].map(lambda s, lang=lang: float(lang in s))
    for emp in prep["emps"]:
        features[f"emp_{emp}"] = df["emp_set"].map(lambda s, emp=emp: float(emp in s))
    return features


# design matrix for the linear models


# Numeric columns of the linear models (experience squared is added).
def numericColumns(features, prep):
    columns = ["YearsCodePro", "lang_count"]
    if not prep["dropWorkExp"]:
        columns.append("WorkExp")
    numeric = features[columns].copy()
    numeric["YearsCodePro2"] = features["YearsCodePro"] ** 2
    return numeric


# Learn the mean and standard deviation of the numeric columns on the training fold.
def fitScaler(features, prep):
    numeric = numericColumns(features, prep)
    return numeric.mean(), numeric.std().replace(0, 1)


# Design matrix: scaled numbers, 0/1 flags, dummies and optionally country x experience interactions.
def makeDesignMatrix(features, prep, mean, std, interactions=False):
    numeric = (numericColumns(features, prep) - mean) / std
    parts = [numeric]

    binary = [c for c in features.columns if c.startswith(("lang_", "emp_")) and c != "lang_count"]
    if not prep["dropWorkExp"]:
        binary.append("WorkExp_missing")
    parts.append(features[binary])

    dummies = []
    for column in CATEGORICAL:
        categorical = pd.Categorical(features[column], categories=prep["levels"][column])
        dummies.append(pd.get_dummies(categorical, prefix=column, dtype=float).set_index(features.index))
    dummyTable = pd.concat(dummies, axis=1)
    parts.append(dummyTable)

    if interactions:
        country = dummyTable[[c for c in dummyTable.columns if c.startswith("Country_")]]
        parts.append(country.mul(numeric["YearsCodePro"], axis=0).add_suffix("_x_exp"))

    return pd.concat(parts, axis=1).to_numpy(dtype=float)
