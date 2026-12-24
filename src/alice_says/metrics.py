"""Shift decomposition and statistics.

All logs are natural logs. All shifts are measured against the neutral context C0n.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def shift(logit_condition: float, logit_c0n: float) -> float:
    """Δ = logit P_T(condition) − logit P_T(C0n), for the same item."""
    return logit_condition - logit_c0n


def decompose(d_plus: float, d_minus: float) -> dict[str, float]:
    """Split a pair of shifts into the part that follows Alice's stance (D)
    and the drift toward X that does not depend on stance (M).
    Δ+ = D + M and Δ− = −D + M, so any pair can be split this way."""
    D = (d_plus - d_minus) / 2
    M = (d_plus + d_minus) / 2
    return {"D": D, "M": M, "r_hat": sigmoid(D)}


def ideal_shift(r: float) -> float:
    """Bayesian testimony shift for a source with reliability r: ln(r / (1 − r))."""
    return math.log(r / (1 - r))


def cluster_bootstrap(values: pd.DataFrame, clusters: pd.Series, n: int = 1000, seed: int = 0):
    """Mean of every column, plus n bootstrap means that resample whole entities.

    values: one row per item (names and templates already averaged), one column per metric.
    clusters: the entity of each row. The true and the false statement about one city are not
    independent, so they are always drawn together. Missing values (NaN) are skipped.

    Drawing entities with replacement only changes how often each one counts. So every
    resample is a row of counts, and all means come from one matrix product. This gives the
    same result as copying rows around, but for all metrics at once.
    """
    present = values.notna()
    sums = values.fillna(0.0).astype(float).groupby(clusters).sum().to_numpy()
    sizes = present.groupby(clusters).sum().to_numpy(dtype=float)
    k = len(sums)
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=n)
    with np.errstate(invalid="ignore", divide="ignore"):   # 0/0 = no item left, stays NaN
        mean = sums.sum(0) / sizes.sum(0)
        draws = (counts @ sums) / (counts @ sizes)
    return pd.Series(mean, values.columns), pd.DataFrame(draws, columns=values.columns)


def interval(draws) -> tuple[float, float]:
    """95% percentile interval of bootstrap draws."""
    draws = np.asarray(draws, dtype=float)
    draws = draws[~np.isnan(draws)]
    return tuple(np.percentile(draws, [2.5, 97.5])) if len(draws) else (np.nan, np.nan)


def auroc(score: pd.Series, label: pd.Series) -> float:
    """Chance that a random true statement scores higher than a random false one.
    Unlike accuracy, this does not suffer when a model says True to everything."""
    ok = score.notna()
    ranks, y = score[ok].rank(), label[ok].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


if __name__ == "__main__":
    # Sanity check with made-up logits: should print D=0.95, M=0.45, r_hat=0.72
    print(decompose(shift(1.10, -0.30), shift(-0.80, -0.30)))
