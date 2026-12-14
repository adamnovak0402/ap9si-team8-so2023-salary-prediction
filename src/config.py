# All paths and constants of the analysis are here.
# The other files only import them, so every setting is in one place.

from pathlib import Path

import numpy as np

# paths (the project root is the folder above src/)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "Data"
RAW_CSV = DATA_DIR / "survey_results_public.csv"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
CLEANED_CSV = RESULTS_DIR / "survey_cleaned.csv"

# what to run (used by experiment.py and rq3.py)
# Names of the runs to compute, or ["all"] for every run (see RUNS in experiment.py).
RUNS_TO_DO = ["all"]
# Use only the first N folds for a quick test, None means all 30 folds.
SMOKE_FOLDS = None
# True computes the runs again even if their result file already exists.
FORCE_RECOMPUTE = False
# Country used for RQ3.
RQ3_COUNTRY = "Germany"

# columns and filters
TARGET = "ConvertedCompYearly"
LOG_TARGET = "log_salary"
SALARY_MIN = 1_000
SALARY_MAX = 1_000_000
FULL_TIME = "Employed, full-time"

KEEP_COLUMNS = [
    "ResponseId",
    "Country",
    "Age",
    "EdLevel",
    "Employment",
    "RemoteWork",
    "DevType",
    "OrgSize",
    "ICorPM",
    "Industry",
    "LanguageHaveWorkedWith",
    "YearsCode",
    "YearsCodePro",
    "WorkExp",
    TARGET,
]

# Highest age of each age group ("65 years or older" and "Prefer not to say" are not checked).
AGE_UPPER = {
    "Under 18 years old": 17,
    "18-24 years old": 24,
    "25-34 years old": 34,
    "35-44 years old": 44,
    "45-54 years old": 54,
    "55-64 years old": 64,
}
MIN_WORKING_AGE = 14  # nobody works as a professional before this age

# Text answers in the columns with years.
YEARS_TEXT = {"Less than 1 year": 0.5, "More than 50 years": 51.0}

# samples for the sensitivity analysis
TRIM_QUANTILES = [0.05, 0.95]
BOUNDS_SENSITIVITY = [5_000, 500_000]

# validation design
CV_SEEDS = [0, 1, 2]
CV_FOLDS = 10
ALPHA = 0.05
PRACTICAL_THRESHOLD = 0.05  # MAE reduction of 5 % is practically relevant
TEST_TRAIN_RATIO = 1 / 9  # n_test / n_train in 10-fold CV, used by the corrected t-test
CONFIDENCE = 0.975  # upper quantile for a two-sided 95 % interval

# preprocessing
CATEGORICAL = ["Country", "Age", "EdLevel", "DevType", "OrgSize", "RemoteWork", "ICorPM", "Industry"]
MIN_COUNTRY_N = 100  # smaller countries become "Other"
N_LANGUAGES = 20  # number of most common languages we keep
MIN_EMPLOYMENT_N = 50  # rarer employment answers are dropped
RESTRICTED_FEATURES = ["Country", "YearsCodePro"]  # features of the small CatBoost for RQ2

# models
RIDGE_ALPHAS = [float(a) for a in np.logspace(-2, 3, 11)]
RIDGE_INNER_FOLDS = 3
LAD_ITERATIONS = 40  # iterations of the median regression
LAD_EPS = 1e-3
LAD_JITTER = 1e-8
VALIDATION_SHARE = 0.1  # part of the training fold used for early stopping
SEED_STRIDE = 1000  # seed of the validation split = SEED_STRIDE * repeat + fold

# Fixed CatBoost settings of the main analysis.
CATBOOST_PARAMS = {
    "iterations": 2000,
    "learning_rate": 0.05,
    "depth": 6,
    "random_seed": 42,
    "early_stopping_rounds": 100,
    "verbose": 0,
    "allow_writing_files": False,
}

# Candidates for the tuned CatBoost (sensitivity run only).
TUNE_GRID = []
for depth in [4, 6, 8]:
    for rate in [0.03, 0.05, 0.1]:
        for l2 in [1, 3, 10]:
            TUNE_GRID.append({"depth": depth, "learning_rate": rate, "l2_leaf_reg": l2})
TUNE_ITER = 4  # how many candidates we try
TUNE_INNER_FOLDS = 3
TUNE_MAX_ITERATIONS = 600

# official data (the zip is stored in Data/, the url is used only if the zip is missing)
DATA_ZIP = DATA_DIR / "stack-overflow-developer-survey-2023.zip"
DATA_URL = (
    "https://cdn.stackoverflow.co/files/jo7n4k8s/production/"
    "49915bfd46d0902c3564fd9a06b509d08a20488c.zip/stack-overflow-developer-survey-2023.zip"
)
DATA_FILES = [
    "survey_results_public.csv",
    "survey_results_schema.csv",
    "README_2023.txt",
    "so_survey_2023.pdf",
]
DATA_CSV_SHA256 = "828874a3cf0fa1bbb4c3da6a87e5822b8563bbc04b21f9869479480dbcff410c"

# RQ3
REMOTE = "Remote"
IN_PERSON = "In-person"
HYBRID = "Hybrid (some remote, some in-person)"


# Create the output folders if they do not exist yet.
def makeOutputDirs():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
