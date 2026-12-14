# Small fake data for the tests, so they do not need the survey or model training.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The code is in src/, so we add it to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CATEGORICAL, MIN_COUNTRY_N  # noqa: E402


# Table that looks like the cleaned sample, with one big and one small country.
def makeFrame(nBig, nSmall, seed=0):
    rng = np.random.default_rng(seed)
    n = nBig + nSmall
    df = pd.DataFrame({column: ["x"] * n for column in CATEGORICAL})
    df["Country"] = ["Big"] * nBig + ["Small"] * nSmall
    df["YearsCodePro"] = rng.integers(1, 20, n).astype(float)
    df["WorkExp"] = rng.integers(1, 25, n).astype(float)
    df.loc[0, "WorkExp"] = np.nan
    df["lang_set"] = [frozenset({"Python"}) if i % 2 else frozenset({"Python", "SQL"}) for i in range(n)]
    df["emp_set"] = [frozenset({"Employed, full-time"}) for _ in range(n)]
    return df


@pytest.fixture
def frame():
    return makeFrame(MIN_COUNTRY_N + 20, MIN_COUNTRY_N // 2)
