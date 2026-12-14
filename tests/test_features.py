import numpy as np
import pytest

from config import MIN_COUNTRY_N
from features import (
    EDUCATION_GROUPS,
    ORG_MAP,
    ROLES,
    educationGroup,
    fitPrep,
    fitScaler,
    makeDesignMatrix,
    roleGroup,
    transformPrep,
)

from .conftest import makeFrame


@pytest.mark.parametrize(
    ("answer", "group"),
    [
        ("Developer, back-end", ROLES[0]),
        ("Developer, full-stack", ROLES[1]),
        ("Developer, front-end", ROLES[2]),
        ("Developer, mobile", ROLES[3]),
        ("Data scientist or machine learning specialist", ROLES[4]),
        (np.nan, ROLES[4]),
    ],
)
def testRoleGroup(answer, group):
    assert roleGroup(answer) == group


@pytest.mark.parametrize(
    ("answer", "group"),
    [
        ("Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)", EDUCATION_GROUPS[0]),
        ("Some college/university study without earning a degree", EDUCATION_GROUPS[0]),
        ("Associate degree (A.A., A.S., etc.)", EDUCATION_GROUPS[1]),
        ("Bachelor’s degree (B.A., B.S., B.Eng., etc.)", EDUCATION_GROUPS[1]),
        ("Master’s degree (M.A., M.S., M.Eng., MBA, etc.)", EDUCATION_GROUPS[2]),
        ("Professional degree (JD, MD, Ph.D, Ed.D, etc.)", EDUCATION_GROUPS[3]),
        (np.nan, EDUCATION_GROUPS[0]),
    ],
)
def testEducationGroup(answer, group):
    assert educationGroup(answer) == group


def testOrganisationSizeGroups():
    assert len(ORG_MAP) == 9
    assert set(ORG_MAP.values()) == {"Under 20", "20-99", "100-499", "500-4,999", "5,000 or more"}


def testRareCountriesBecomeOther(frame):
    prep = fitPrep(frame)
    assert prep["countries"] == {"Big"}
    assert set(transformPrep(prep, frame)["Country"]) == {"Big", "Other"}


def testPrepLearnsOnlyFromTrainingFold():
    train = makeFrame(MIN_COUNTRY_N + 5, 3)
    test = makeFrame(2, MIN_COUNTRY_N * 3)  # "Small" is common only in the test fold
    prep = fitPrep(train)
    assert "Small" not in prep["countries"]
    assert (transformPrep(prep, test)["Country"] == "Other").sum() == MIN_COUNTRY_N * 3


def testMissingValuesGetTrainingMedian(frame):
    prep = fitPrep(frame)
    test = frame.head(3).copy()
    test["YearsCodePro"] = [np.nan, 5.0, np.nan]
    transformed = transformPrep(prep, test)
    assert transformed["YearsCodePro"].iloc[0] == prep["median"]["YearsCodePro"]
    assert transformed["YearsCodePro"].iloc[1] == 5.0


def testUnseenCategoriesBecomeUnknown(frame):
    prep = fitPrep(frame)
    test = frame.head(2).copy()
    test["Industry"] = ["Never seen before", None]
    assert set(transformPrep(prep, test)["Industry"]) == {"Unknown"}


def testDropWorkExpRemovesColumns(frame):
    prep = fitPrep(frame, dropWorkExp=True)
    features = transformPrep(prep, frame)
    assert "WorkExp" not in features.columns
    assert "WorkExp_missing" not in features.columns


def testDesignMatrix(frame):
    prep = fitPrep(frame)
    features = transformPrep(prep, frame)
    mean, std = fitScaler(features, prep)
    matrix = makeDesignMatrix(features, prep, mean, std)
    assert matrix.shape[0] == len(frame)
    assert np.isfinite(matrix).all()
    withInteractions = makeDesignMatrix(features, prep, mean, std, interactions=True)
    assert withInteractions.shape[1] > matrix.shape[1]
