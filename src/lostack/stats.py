from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import roc_auc_score


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, mid - half), min(1.0, mid + half))


def auroc_ci(y, score, groups, n_boot: int = 1000, seed: int = 0):
    """AUROC with a 95% interval from resampling whole groups (tasks), since
    rows from one task share their wording and are not independent."""
    y, score, groups = np.asarray(y), np.asarray(score), np.asarray(groups)
    if len(set(y)) < 2:
        return None
    point = roc_auc_score(y, score)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([index[g] for g in rng.choice(uniq, len(uniq))])
        if len(set(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auroc": float(point), "lo": float(lo), "hi": float(hi)}
