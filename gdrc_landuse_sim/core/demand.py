"""Kebutuhan lahan (kuantitas) per langkah waktu sebagai matriks transisi sel (spesifikasi 3.5 dan 4.3).

Trend   : D = S . P^r (rantai Markov). Permintaan yang tertahan pembatas kawasan dialokasikan ke
          sel lain yang masih boleh berubah; kekurangannya dilaporkan bila sel tersebut habis.
Target  : kelas bertarget mencapai luas target; kelas lain hanya berubah untuk memberi ruang.
Hybrid  : kelas bertarget mencapai luas target; kelas lain tetap mengikuti tren Markov.
Target dan Hybrid memakai Iterative Proportional Fitting (Deming & Stephan, 1940), yaitu matriks
terdekat dengan pola transisi historis yang memenuhi target, dengan batas sel yang boleh berubah.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .markov import fractional_power
from .text import tx


def largest_remainder(row: np.ndarray, total: int) -> np.ndarray:
    """Bulatkan vektor ke bilangan bulat dengan jumlah tepat ``total``."""
    row = np.maximum(np.asarray(row, dtype=float), 0)
    s = row.sum()
    if total <= 0 or s <= 0:
        out = np.zeros(row.size, dtype=np.int64)
        if total > 0:
            out[0] = total
        return out
    x = row * (total / s)
    base = np.floor(x + 1e-9).astype(np.int64)
    rest = int(total - base.sum())
    if rest > 0:
        base[np.argsort(-(x - base), kind="stable")[:rest]] += 1
    return base


def apply_multiplier(P: np.ndarray, M: Optional[np.ndarray], allowed: Optional[np.ndarray] = None) -> np.ndarray:
    """P' = M.P di luar diagonal; sisanya diserap persistensi sehingga jumlah baris tetap 1."""
    Q = np.array(P, dtype=float)
    n = Q.shape[0]
    off = ~np.eye(n, dtype=bool)
    if M is not None:
        Q[off] *= np.asarray(M, dtype=float)[off]
    if allowed is not None:
        Q[off & ~allowed] = 0.0
    for i in range(n):
        s = Q[i][off[i]].sum()
        if s > 1:
            Q[i][off[i]] /= s
            s = 1.0
        Q[i, i] = 1 - s
    return Q


def ipf(seed: np.ndarray, rows: np.ndarray, cols: np.ndarray, cap: Optional[np.ndarray] = None,
        iters: int = 2000, tol: float = 1e-8) -> tuple[np.ndarray, float]:
    """Iterative Proportional Fitting: matriks terdekat dengan ``seed`` yang memenuhi total baris dan kolom.

    ``cols`` NaN = kolom bebas (tidak disesuaikan). ``cap`` = batas atas tiap sel matriks; sel yang
    melampaui batas dikunci pada batasnya lalu penyesuaian diulang untuk sisanya.
    Mengembalikan (matriks, selisih kolom bertarget terbesar relatif terhadap total).
    """
    seed = np.array(seed, dtype=float)
    rows, cols = np.asarray(rows, float), np.asarray(cols, float)
    tied = ~np.isnan(cols)
    n = seed.shape[0]
    fixed = np.zeros((n, n))
    free = np.ones((n, n), dtype=bool)
    X = seed
    for _ in range(n * n):
        r0 = np.maximum(rows - fixed.sum(1), 0)
        c0 = np.maximum(np.where(tied, cols, 0) - fixed.sum(0), 0)
        X = np.where(free, seed, 0.0)
        for _i in range(iters):
            c = X.sum(0)
            X[:, tied] *= np.divide(c0, c, out=np.zeros(n), where=c > 0)[tied]
            r = X.sum(1)
            X *= np.divide(r0, r, out=np.zeros(n), where=r > 0)[:, None]
            if not tied.any() or np.abs(X.sum(0) - c0)[tied].max() <= tol * max(rows.sum(), 1):
                break
        if cap is None:
            break
        over = free & (X > cap + 1e-6)
        if not over.any():
            break
        fixed[over] = cap[over]
        free &= ~over
    X = X + fixed
    gap = float(np.abs(X.sum(0) - cols)[tied].max() / max(cols[tied].sum(), 1)) if tied.any() else 0.0
    return X, gap


def target_counts(base: np.ndarray, targets: dict, frac: float, total: int) -> tuple[np.ndarray, list[str]]:
    """Sel per kelas bertarget pada satu tahun (linear dari tahun dasar, frac 0-1). NaN = kelas bebas."""
    warnings: list[str] = []
    out = np.full(base.size, np.nan)
    for k, v in targets.items():
        out[k] = base[k] + (v - base[k]) * frac
    s = float(np.nansum(out))
    if not np.isnan(out).any():
        if abs(s - total) > 0.001 * total:
            warnings.append(tx("Jumlah target semua kelas tidak sama dengan luas wilayah; target diskalakan proporsional.",
                               "Targets of all classes do not add up to the study area; they were scaled proportionally."))
        out *= total / s
    elif s > total:
        warnings.append(tx("Jumlah target melebihi luas wilayah; target diskalakan.", "Targets exceed the study area; they were scaled down."))
        out *= total / s
    return out, warnings


def step_matrix(mode: str, counts: np.ndarray, P: np.ndarray, r: float, allowed: np.ndarray,
                col_target: Optional[np.ndarray] = None, M: Optional[np.ndarray] = None,
                cap: Optional[np.ndarray] = None, locked: Optional[np.ndarray] = None) -> tuple[np.ndarray, list[str]]:
    """Matriks transisi sel (bulat) untuk satu langkah. Jumlah baris = sel kelas saat ini.

    ``M``      mengalikan kuantitas Markov per pasangan kelas: D_ij = M_ij . S_i . (P^r)_ij.
    ``cap``    jumlah sel kelas i yang boleh menjadi k menurut pembatas (dipakai target/hybrid).
    ``locked`` jumlah sel kelas i yang tidak boleh berubah sama sekali.
    """
    Pr, warnings = fractional_power(P, r)
    counts = np.asarray(counts, dtype=np.int64)
    n = counts.size
    eye = np.eye(n, dtype=bool)
    off = ~eye
    if M is not None or (Pr[off & ~allowed] > 0).any():
        Pr = apply_multiplier(Pr, M, allowed)
    D = counts[:, None] * Pr
    if mode != "trend" and col_target is not None:
        tied = ~np.isnan(col_target)
        seed = D.copy()
        if mode == "target":                       # kelas tanpa target hanya berubah untuk memberi ruang
            seed[off & ~(tied[:, None] | tied[None, :])] = 0.0
        # benih kecil agar transisi yang belum pernah terjadi (mis. kelas baru) tetap mungkin
        eps = np.maximum(counts[:, None] * 1e-4, 1e-6)
        seed = np.where(off & allowed & (tied[:, None] | tied[None, :]) & (seed < eps), eps, seed)
        seed[off & ~allowed] = 0.0
        lock = np.zeros(n) if locked is None else np.minimum(locked, counts).astype(float)
        seed[eye] = np.maximum(np.diag(D) - lock, 1e-6)
        lim = None
        if cap is not None:
            lim = np.where(off, cap, np.inf).astype(float)
            seed[off & (lim <= 0)] = 0.0
        rest = np.where(tied, np.maximum(col_target - lock, 0), np.nan)
        D, _ = ipf(seed, counts - lock, rest, lim)
        D[eye] += lock
        gap = np.abs(D.sum(0) - col_target)[tied].max() / max(counts.sum(), 1)
        if gap > 0.0005:
            warnings.append(tx("Target tidak dapat dicapai penuh dengan konversi dan kawasan yang diizinkan.",
                               "The targets cannot be fully reached with the allowed conversions and areas."))
    out = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        if counts[i] > 0:
            out[i] = largest_remainder(D[i], int(counts[i]))
    return out, warnings


def targets_to_cells(targets_ha: dict, codes: Sequence[int], pixel_area_m2: float) -> dict[int, float]:
    """{kode kelas: ha} -> {indeks kelas: jumlah sel}."""
    out = {}
    for c, ha in (targets_ha or {}).items():
        if ha is None or ha == "" or int(c) not in codes:
            continue
        out[list(codes).index(int(c))] = float(round(float(ha) * 10000.0 / pixel_area_m2))
    return out
