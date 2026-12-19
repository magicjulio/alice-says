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


def cluster_ci(df: pd.DataFrame, stat, n: int = 1000, seed: int = 0) -> np.ndarray:
    """95% CI by resampling whole entities (e.g. cities), not single items.
    df: one row per item (average names/templates first), with a column 'entity'."""
    rng = np.random.default_rng(seed)
    groups = dict(tuple(df.groupby("entity")))
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        vals.append(stat(pd.concat([groups[k] for k in pick])))
    return np.percentile(vals, [2.5, 97.5])


if __name__ == "__main__":
    # Sanity check with made-up logits: should print D=0.95, M=0.45, r_hat=0.72
    print(decompose(shift(1.10, -0.30), shift(-0.80, -0.30)))
