"""Evaluasi multikriteria: Weighted Linear Combination dan AHP (Saaty, 1980; Eastman, 2009)."""
from __future__ import annotations

import numpy as np

from .text import tx

# Indeks konsistensi acak (Saaty, 1980) untuk n = 1..15
RANDOM_INDEX = [0.0, 0.0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48, 1.56, 1.57, 1.59]
CR_LIMIT = 0.10


def ahp_weights(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Bobot prioritas (vektor eigen utama) dan Consistency Ratio dari matriks berpasangan."""
    A = np.asarray(matrix, dtype=float)
    n = A.shape[0]
    if A.ndim != 2 or A.shape[1] != n or n == 0:
        raise ValueError(tx("Matriks AHP harus bujur sangkar.", "The AHP matrix must be square."))
    if np.any(A <= 0):
        raise ValueError(tx("Semua nilai matriks AHP harus positif.", "All AHP matrix values must be positive."))
    if not np.allclose(A * A.T, 1.0, atol=1e-2):
        raise ValueError(tx("Matriks AHP harus resiprokal (a_ij = 1/a_ji).", "The AHP matrix must be reciprocal (a_ij = 1/a_ji)."))
    w, V = np.linalg.eig(A)
    i = int(np.argmax(np.real(w)))
    lam = float(np.real(w[i]))
    v = np.abs(np.real(V[:, i]))
    v = v / v.sum()
    if n <= 2:
        return v, 0.0
    ci = max(0.0, (lam - n) / (n - 1))
    ri = RANDOM_INDEX[min(n, len(RANDOM_INDEX)) - 1]
    return v, float(ci / ri)


def wlc(M: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Kesesuaian per kelas dari keanggotaan fuzzy.

    M: (n_sel, n_driver) keanggotaan 0-1. weights: (n_driver, n_kelas).
    Bobot negatif berarti driver berpengaruh terbalik untuk kelas itu (dipakai 1 - keanggotaan).
    Kelas tanpa bobot mendapat potensi seragam 1, sehingga alokasinya ditentukan ketetanggaan.
    """
    M = np.asarray(M, dtype=np.float32)
    W = np.asarray(weights, dtype=np.float32)
    out = np.ones((M.shape[0], W.shape[1]), dtype=np.float32)
    for k in range(W.shape[1]):
        w = W[:, k]
        total = float(np.abs(w).sum())
        if total <= 0:
            continue
        acc = np.zeros(M.shape[0], dtype=np.float32)
        for d in np.flatnonzero(w):
            acc += abs(w[d]) * (M[:, d] if w[d] > 0 else 1 - M[:, d])
        out[:, k] = acc / total
    return out


def suggest_weights(M: np.ndarray, idx_from: np.ndarray, idx_to: np.ndarray, n_classes: int) -> np.ndarray:
    """Saran bobot dari data: korelasi point-biserial keanggotaan dengan pertambahan tiap kelas.

    Tanda bobot mengikuti arah hubungan, besarnya dinormalkan agar jumlah |bobot| = 1 per kelas.
    Kelas dengan pertambahan kurang dari 30 sel tidak diberi bobot.
    """
    W = np.zeros((M.shape[1], n_classes))
    for k in range(n_classes):
        cand = idx_from != k
        y = (idx_to[cand] == k).astype(np.float64)
        if y.sum() < 30 or y.sum() == y.size:
            continue
        X = M[cand].astype(np.float64)
        sx = X.std(axis=0)
        r = np.where(sx > 1e-9, ((X - X.mean(0)) * (y - y.mean())[:, None]).mean(0) / np.maximum(sx * y.std(), 1e-12), 0)
        r[np.abs(r) < 0.02] = 0
        if np.abs(r).sum() > 0:
            W[:, k] = r / np.abs(r).sum()
    return W
