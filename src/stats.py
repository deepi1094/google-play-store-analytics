"""Statistical helpers for the EDA stage: hypothesis tests that return effect sizes.

A p-value only says whether an effect is likely real; with ~10,000 apps even tiny
effects become "significant". Every test here therefore also returns an effect size
with a conventional magnitude label, so findings can say how much something matters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _label(value: float, cuts: tuple[float, float, float]) -> str:
    v = abs(value)
    return "negligible" if v < cuts[0] else "small" if v < cuts[1] else "medium" if v < cuts[2] else "large"


def mann_whitney(a: pd.Series, b: pd.Series) -> dict:
    """Two independent groups. Effect size: rank-biserial correlation r (−1..1, sign = a > b)."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2 * u / (len(a) * len(b)) - 1
    return {"test": "Mann–Whitney U", "statistic": u, "p_value": p, "effect": "rank-biserial r",
            "effect_size": r, "magnitude": _label(r, (0.1, 0.3, 0.5))}


def kruskal(groups: list[pd.Series]) -> dict:
    """Three or more independent groups. Effect size: epsilon² (share of rank variance explained)."""
    groups = [pd.Series(g).dropna() for g in groups if len(pd.Series(g).dropna()) > 0]
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    eps2 = h / ((n ** 2 - 1) / (n + 1))
    return {"test": "Kruskal–Wallis H", "statistic": h, "p_value": p, "effect": "epsilon²",
            "effect_size": eps2, "magnitude": _label(eps2, (0.01, 0.08, 0.26))}


def spearman(x: pd.Series, y: pd.Series) -> dict:
    """Monotonic association between two numeric variables. Effect size: Spearman rho."""
    d = pd.concat([pd.Series(x), pd.Series(y)], axis=1).dropna()
    rho, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return {"test": "Spearman ρ", "statistic": rho, "p_value": p, "effect": "rho",
            "effect_size": rho, "magnitude": _label(rho, (0.1, 0.3, 0.5))}


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V for two categorical variables (0 = independent, 1 = identical)."""
    table = pd.crosstab(x, y)
    if min(table.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-12, min(k_c - 1, r_c - 1))))


def chi_square(x: pd.Series, y: pd.Series) -> dict:
    """Independence of two categorical variables. Effect size: bias-corrected Cramér's V."""
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(x, y))
    v = cramers_v(x, y)
    return {"test": f"χ² (dof={dof})", "statistic": chi2, "p_value": p, "effect": "Cramér's V",
            "effect_size": v, "magnitude": _label(v, (0.1, 0.3, 0.5))}


def holm(p_values: pd.Series) -> pd.Series:
    """Holm–Bonferroni adjusted p-values (controls the family-wise error rate across many tests)."""
    p = pd.Series(p_values, dtype=float)
    order = p.sort_values().index
    m = len(p)
    adj = (p.loc[order] * np.arange(m, 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(p.index)


def gini(values: pd.Series) -> float:
    """Gini coefficient of a non-negative quantity (0 = perfectly equal, 1 = one item has everything)."""
    v = np.sort(pd.Series(values, dtype=float).dropna().to_numpy())
    if v.sum() == 0:
        return 0.0
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


def bootstrap_mean_ci(values: pd.Series, n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap confidence interval."""
    v = pd.Series(values, dtype=float).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(v.mean()), float(lo), float(hi)
