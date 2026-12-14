import zipfile

import numpy as np
import pandas as pd
import pytest

import config
import prepare
from config import CATBOOST_PARAMS, DATA_CSV_SHA256, DATA_FILES, TUNE_GRID
from experiment import RUNS, getRun
from prepare import cleanData, consistencyRules, yearsToNumber
from unzipData import extractFiles, sha256OfFile


def testPathsAreInTheProjectFolder():
    assert config.RAW_CSV == config.ROOT_DIR / "Data" / "survey_results_public.csv"
    assert config.TABLES_DIR == config.ROOT_DIR / "results" / "tables"
    assert config.CLEANED_CSV == config.ROOT_DIR / "results" / "survey_cleaned.csv"
    assert (config.ROOT_DIR / "src" / "config.py").exists()


def testExperimentRunsAndSettings():
    names = [run["name"] for run in RUNS]
    assert names[0] == "primary"
    assert len(names) == len(set(names)) == 9
    with pytest.raises(KeyError):
        getRun("does-not-exist")
    assert CATBOOST_PARAMS["learning_rate"] == 0.05
    assert CATBOOST_PARAMS["depth"] == 6
    assert len(TUNE_GRID) == 27


def testYearsToNumber():
    out = yearsToNumber(pd.Series(["Less than 1 year", "More than 50 years", "7", None]))
    assert out.iloc[0] == 0.5
    assert out.iloc[1] == 51.0
    assert out.iloc[2] == 7.0
    assert np.isnan(out.iloc[3])


def testConsistencyRules():
    df = pd.DataFrame(
        {
            "Age": ["18-24 years old", "18-24 years old", "25-34 years old", "65 years or older"],
            "YearsCodePro": [11.0, 3.0, 10.0, 30.0],  # 11 years at age 24 means work before 14
            "YearsCode": [12.0, 2.0, 12.0, 40.0],  # 3 > 2 means professional longer than coding
            "WorkExp": [1.0, 1.0, 1.0, 1.0],
        }
    )
    flags = consistencyRules(df)
    assert flags.any(axis=1).tolist() == [True, True, False, False]
    assert flags.shape[1] == 4


def testCleanDataAddsLogSalaryAndFlag():
    row = {column: "x" for column in config.KEEP_COLUMNS}
    row["Extra column that must be dropped"] = "x"
    row["Age"] = "25-34 years old"
    row["YearsCode"] = "10"
    row["YearsCodePro"] = "5"
    row["WorkExp"] = "5"
    row["ConvertedCompYearly"] = 100.0
    cleaned = cleanData(pd.DataFrame([row]))
    assert "Extra column that must be dropped" not in cleaned.columns
    assert cleaned["log_salary"].iloc[0] == pytest.approx(np.log(100.0))
    assert not cleaned["inconsistent_experience"].iloc[0]


def testMissingFilesGiveErrors(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "RAW_CSV", tmp_path / "missing.csv")
    monkeypatch.setattr(prepare, "CLEANED_CSV", tmp_path / "missing_cleaned.csv")
    with pytest.raises(FileNotFoundError, match="unzipData.py"):
        prepare.loadRaw()
    with pytest.raises(FileNotFoundError, match="prepare.py"):
        prepare.loadCleaned()


def testExtractIgnoresFoldersInTheZip(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in DATA_FILES:
            zf.writestr(f"../../evil/{name}", b"data")
    out = tmp_path / "out"
    out.mkdir()
    written = extractFiles(archive, out, DATA_FILES)
    assert {p.parent for p in written} == {out}
    assert not (tmp_path / "evil").exists()


def testExtractReportsMissingFiles(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(DATA_FILES[0], b"x")
    with pytest.raises(FileNotFoundError):
        extractFiles(archive, tmp_path, DATA_FILES)


def testSha256(tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    assert sha256OfFile(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert len(DATA_CSV_SHA256) == 64
