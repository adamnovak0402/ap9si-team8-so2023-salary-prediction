import numpy as np
import pandas as pd
import pytest
from scipy import stats

from statTests import cohenD, compareModels, correctedTTest, holmCorrection, olsHc3


def testCorrectedTTestByHand():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    result = correctedTTest(x)
    # corrected variance = (1/10 + 1/9) * s^2
    expectedSe = np.sqrt((1 / 10 + 1 / 9) * x.var(ddof=1))
    assert result["mean"] == pytest.approx(5.5)
    assert result["se_corrected"] == pytest.approx(expectedSe)
    assert result["t"] == pytest.approx(5.5 / expectedSe)
    assert result["df"] == 9
    assert result["p_one_sided"] == pytest.approx(stats.t.sf(result["t"], 9))
    assert result["p_two_sided"] == pytest.approx(2 * result["p_one_sided"])
    halfWidth = stats.t.ppf(0.975, 9) * expectedSe
    assert result["ci_low"] == pytest.approx(5.5 - halfWidth)
    assert result["ci_high"] == pytest.approx(5.5 + halfWidth)


def testCorrectedTTestIsMoreCarefulThanPlainT():
    x = np.random.default_rng(1).normal(0.5, 1.0, 30)
    plain = stats.ttest_1samp(x, 0.0, alternative="greater")
    assert correctedTTest(x)["p_one_sided"] > plain.pvalue


def testHolmExample():
    adjusted = holmCorrection(np.array([0.01, 0.04, 0.03, 0.005]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])


def testHolmIsAtMostOneAndNotBelowRawP():
    p = np.array([0.5, 0.9, 0.2])
    adjusted = holmCorrection(p)
    assert (adjusted <= 1).all()
    assert (adjusted >= p).all()


def testCompareModelsWhenNewIsBetter():
    rng = np.random.default_rng(0)
    base = pd.Series(30_000 + rng.normal(0, 300, 30))
    new = base - 2_000 + pd.Series(rng.normal(0, 100, 30))  # new model is about 7 % better
    result = compareModels(base, new, "base vs new", "primary")
    assert result["reject_H0"]
    assert result["mean_diff_usd"] == pytest.approx((base - new).mean())
    assert result["delta"] == pytest.approx((base - new).mean() / base.mean())
    assert result["delta_ci_low"] < result["delta"] < result["delta_ci_high"]
    assert result["practically_relevant"]


def testCompareModelsWhenModelsAreSame():
    base = pd.Series(np.linspace(29_000, 31_000, 30))
    noise = pd.Series(np.random.default_rng(3).normal(0, 50, 30))
    result = compareModels(base, base + noise - noise.mean(), "same", "secondary")
    assert not result["reject_H0"]
    assert not result["practically_relevant"]


def testOlsFindsTheCoefficients():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 2.0 + 3.0 * x + rng.normal(0, 0.1, 500)
    beta, se, dof, r2 = olsHc3(y, np.column_stack([np.ones(500), x]))
    np.testing.assert_allclose(beta, [2.0, 3.0], atol=0.05)
    assert dof == 498
    assert 0.99 < r2 <= 1


def testCohenDOfSameGroupsIsZero():
    a = pd.Series([1.0, 2.0, 3.0])
    assert cohenD(a, a.copy()) == 0.0
