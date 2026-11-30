import numpy as np
import pandas as pd
import pytest

from src.stats import bootstrap_mean_ci, chi_square, cramers_v, gini, holm, kruskal, mann_whitney, spearman

rng = np.random.default_rng(0)


def test_mann_whitney_direction_and_size():
    a, b = pd.Series(rng.normal(1, 1, 500)), pd.Series(rng.normal(0, 1, 500))
    res = mann_whitney(a, b)
    assert res["p_value"] < 1e-6 and res["effect_size"] > 0.3
    assert mann_whitney(b, a)["effect_size"] == pytest.approx(-res["effect_size"])


def test_mann_whitney_no_difference():
    a = pd.Series(rng.normal(0, 1, 400))
    assert abs(mann_whitney(a, a.sample(frac=1, random_state=1))["effect_size"]) < 0.05


def test_kruskal_detects_group_shift():
    groups = [pd.Series(rng.normal(m, 1, 300)) for m in (0, 0, 2)]
    res = kruskal(groups)
    assert res["p_value"] < 1e-6 and 0 < res["effect_size"] <= 1


def test_spearman_monotonic():
    x = pd.Series(np.arange(100.0))
    assert spearman(x, x ** 3)["effect_size"] == pytest.approx(1.0)
    assert spearman(x, -x)["effect_size"] == pytest.approx(-1.0)


def test_cramers_v_bounds():
    x = pd.Series(list("ab") * 200)
    assert cramers_v(x, x) == pytest.approx(1.0, abs=0.01)
    assert cramers_v(x, pd.Series(rng.choice(list("xy"), 400))) < 0.1
    assert cramers_v(x, pd.Series(["z"] * 400)) == 0.0


def test_chi_square_reports_effect():
    x = pd.Series(list("ab") * 200)
    assert chi_square(x, x)["magnitude"] == "large"


def test_holm_is_monotone_and_capped():
    p = pd.Series([0.01, 0.04, 0.03, 0.5], index=list("abcd"))
    adj = holm(p)
    assert adj["a"] == pytest.approx(0.04) and adj["d"] == pytest.approx(0.5)
    assert (adj >= p).all() and (adj <= 1).all()


def test_gini_extremes():
    assert gini(pd.Series([5, 5, 5, 5])) == pytest.approx(0.0)
    assert gini(pd.Series([0] * 99 + [100])) == pytest.approx(0.99)
    assert gini(pd.Series([0, 0])) == 0.0


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = bootstrap_mean_ci(pd.Series(rng.normal(4, 0.5, 300)))
    assert lo < mean < hi and hi - lo < 0.2
