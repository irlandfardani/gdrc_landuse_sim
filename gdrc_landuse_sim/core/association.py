"""Hubungan faktor pendorong dengan tutupan lahan: Cramer's V dan multikolinearitas (VIF)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

V_LIMITS = (0.05, 0.10)   # < 0.05 lemah, > 0.10 berpengaruh
VIF_LIMIT = 10.0


def quantile_bins(x: np.ndarray, bins: int = 10) -> np.ndarray:
    q = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(q, x, side="left")      # nilai dominan (mis. 0) menjadi kelas tersendiri


def cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    """Cramer's V dengan koreksi bias (Bergsma, 2013) dua peubah kategorik."""
    ua, a = np.unique(a, return_inverse=True)
    ub, b = np.unique(b, return_inverse=True)
    r, c = ua.size, ub.size
    if r < 2 or c < 2:
        return 0.0
    t = np.bincount(a * c + b, minlength=r * c).reshape(r, c).astype(float)
    n = t.sum()
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = float(((t - e) ** 2 / np.where(e > 0, e, 1)).sum())
    phi2 = max(0.0, chi2 / n - (r - 1) * (c - 1) / (n - 1))
    rc, cc = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    d = min(rc - 1, cc - 1)
    return float(np.sqrt(phi2 / d)) if d > 0 else 0.0


def vif(X: np.ndarray) -> np.ndarray:
    """Variance Inflation Factor = diagonal invers matriks korelasi."""
    X = np.asarray(X, dtype=float)
    out = np.full(X.shape[1], np.nan)
    ok = X.std(0) > 1e-9
    if ok.sum() < 2:
        out[ok] = 1.0
        return out
    R = np.corrcoef(X[:, ok], rowvar=False)
    if np.linalg.cond(R) > 1e10:
        out[ok] = np.where(np.abs(R - np.eye(ok.sum())).max(1) > 0.9999, np.inf, np.diag(np.linalg.pinv(R)))
    else:
        out[ok] = np.diag(np.linalg.inv(R))
    return out


def driver_diagnostics(X: np.ndarray, idx_from: np.ndarray, idx_to: np.ndarray, names: Sequence[str],
                       n_classes: int, sample: int = 100_000, seed: int = 0) -> dict:
    """V terhadap tutupan lahan akhir, V terhadap perubahan, dan VIF pada sampel sel."""
    rng = np.random.default_rng(seed)
    s = np.arange(X.shape[0]) if X.shape[0] <= sample else rng.choice(X.shape[0], sample, replace=False)
    Xs, a, b = X[s], idx_from[s], idx_to[s]
    trans = np.where(a == b, 0, a.astype(np.int64) * n_classes + b + 1)
    v = vif(Xs)
    rows = []
    for j, nm in enumerate(names):
        q = quantile_bins(Xs[:, j])
        rows.append({"name": nm, "v_landcover": cramers_v(q, b), "v_change": cramers_v(q, trans), "vif": float(v[j])})
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Xs, rowvar=False) if Xs.shape[1] > 1 else np.ones((1, 1))
    return {"rows": rows, "corr": np.nan_to_num(np.atleast_2d(corr)).tolist(), "sample": int(s.size)}
