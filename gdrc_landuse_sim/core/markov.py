"""Rantai Markov untuk kuantitas perubahan tutupan lahan (spesifikasi 4.3).

Matriks probabilitas transisi P diturunkan dari tabulasi silang T1->T2 yang
dinormalisasi per baris. Proyeksi luas memakai vektor baris:

    S(t) = S(T2) . P^((t - T2) / (T2 - T1))

Pangkat pecahan dihitung lewat scipy.linalg.fractional_matrix_power bila tersedia,
atau dekomposisi eigen. Hasil yang tidak stokastik (nilai negatif/kompleks, matriks
tidak 'embeddable') dipotong lalu dinormalisasi ulang dan dicatat sebagai peringatan.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .text import tx

try:  # opsional
    from scipy.linalg import fractional_matrix_power as _scipy_fmp
except Exception:  # pragma: no cover - fallback tanpa scipy
    _scipy_fmp = None


# ------------------------------------------------------------------ tabulasi
def code_lut(codes: Sequence[int], max_value: Optional[int] = None) -> np.ndarray:
    """Lookup table kode kelas -> indeks (0..n-1); kode lain -> -1."""
    codes = [int(c) for c in codes]
    if min(codes) < 0:
        raise ValueError(tx("Kode kelas negatif belum didukung.", "Negative class codes are not supported."))
    size = max(max(codes), max_value or 0) + 1
    lut = np.full(size, -1, dtype=np.int32)
    for i, c in enumerate(codes):
        lut[c] = i
    return lut


def to_index(array: np.ndarray, codes: Sequence[int]) -> np.ndarray:
    """Ubah peta kode kelas menjadi indeks kelas; nilai di luar legenda -> -1."""
    arr = np.asarray(array)
    if np.issubdtype(arr.dtype, np.floating):
        bad = ~np.isfinite(arr)
        arr = np.where(bad, -1, arr).astype(np.int64)
    arr = arr.astype(np.int64, copy=False)
    lut = code_lut(codes)
    out = np.full(arr.shape, -1, dtype=np.int32)
    ok = (arr >= 0) & (arr < lut.size)
    out[ok] = lut[arr[ok]]
    return out


def cross_tab(idx_from: np.ndarray, idx_to: np.ndarray, n: int,
              mask: Optional[np.ndarray] = None, block_rows: int = 2048) -> np.ndarray:
    """Tabulasi silang jumlah piksel (baris = kelas asal, kolom = kelas tujuan)."""
    if idx_from.shape != idx_to.shape:
        raise ValueError(tx("Ukuran kedua peta berbeda; lakukan harmonisasi dulu.", "Map sizes differ; harmonize first."))
    counts = np.zeros(n * n, dtype=np.int64)
    rows = idx_from.shape[0]
    for y0 in range(0, rows, block_rows):
        a = idx_from[y0:y0 + block_rows]
        b = idx_to[y0:y0 + block_rows]
        valid = (a >= 0) & (b >= 0)
        if mask is not None:
            valid &= mask[y0:y0 + block_rows]
        counts += np.bincount((a[valid].astype(np.int64) * n + b[valid]), minlength=n * n)
    return counts.reshape(n, n)


def class_counts(idx: np.ndarray, n: int, mask: Optional[np.ndarray] = None) -> np.ndarray:
    valid = idx >= 0
    if mask is not None:
        valid &= mask
    return np.bincount(idx[valid].ravel(), minlength=n).astype(np.int64)


# ------------------------------------------------------------------ matriks
def transition_matrix(counts: np.ndarray) -> np.ndarray:
    """Normalisasi per baris. Baris tanpa piksel (kelas tidak ada di T1) -> identitas."""
    counts = np.asarray(counts, dtype=float)
    rows = counts.sum(axis=1, keepdims=True)
    P = np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0)
    for i in np.where(rows.ravel() == 0)[0]:
        P[i, i] = 1.0
    return P


def is_stochastic(P: np.ndarray, tol: float = 1e-8) -> bool:
    return bool(np.all(P >= -tol) and np.allclose(P.sum(axis=1), 1.0, atol=1e-6))


def _regularize(M: np.ndarray) -> np.ndarray:
    M = np.clip(M, 0.0, None)
    s = M.sum(axis=1, keepdims=True)
    out = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
    for i in np.where(s.ravel() == 0)[0]:
        out[i, i] = 1.0
    return out


def fractional_power(P: np.ndarray, r: float) -> tuple[np.ndarray, list[str]]:
    """P pangkat r (r boleh pecahan). Mengembalikan (matriks stokastik, peringatan)."""
    warnings: list[str] = []
    if r < 0:
        raise ValueError(tx("Pangkat negatif tidak bermakna untuk proyeksi ke depan.", "A negative power is meaningless for forward projection."))
    if abs(r - round(r)) < 1e-9:
        return np.linalg.matrix_power(P, int(round(r))), warnings
    Pr = None
    if _scipy_fmp is not None:
        try:
            Pr = np.asarray(_scipy_fmp(P, r))
        except Exception:  # pragma: no cover
            Pr = None
    if Pr is None:
        w, V = np.linalg.eig(P)
        try:
            Vinv = np.linalg.inv(V)
        except np.linalg.LinAlgError:
            # matriks defektif: dekati dengan interpolasi antar pangkat bulat
            lo = int(np.floor(r))
            frac = r - lo
            A = np.linalg.matrix_power(P, lo)
            B = A @ P
            warnings.append(tx("Matriks tidak dapat didiagonalisasi; pangkat pecahan didekati interpolasi linear.", "Matrix is not diagonalizable; fractional power approximated by linear interpolation."))
            return _regularize((1 - frac) * A + frac * B), warnings
        Pr = (V * (w.astype(complex) ** r)) @ Vinv
    imag = float(np.abs(np.imag(Pr)).max()) if np.iscomplexobj(Pr) else 0.0
    Pr = np.real(Pr)
    neg = float(-Pr[Pr < 0].sum())
    if imag > 1e-6 or neg > 1e-6:
        warnings.append(tx(
            "Matriks transisi tidak 'embeddable' untuk selang waktu ini "
            f"(komponen imajiner maks {imag:.2e}, massa negatif {neg:.2e}); "
            "nilai negatif dipotong dan baris dinormalisasi ulang.",
            "Transition matrix is not 'embeddable' for this time interval "
            f"(max imaginary part {imag:.2e}, negative mass {neg:.2e}); "
            "negative values were clipped and rows renormalized."))
    return _regularize(Pr), warnings


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Distribusi stasioner (vektor kiri eigen untuk nilai eigen 1)."""
    w, V = np.linalg.eig(P.T)
    i = int(np.argmin(np.abs(w - 1.0)))
    v = np.real(V[:, i])
    v = np.abs(v)
    return v / v.sum() if v.sum() > 0 else v


# ------------------------------------------------------------------ waktu
def build_time_steps(base_year: int, target_year: int, step: int) -> list[int]:
    """Tahun proyeksi: base+dt, base+2dt, ..., dan tahun target (selalu disertakan)."""
    if step <= 0:
        raise ValueError(tx("Selang tahun harus > 0.", "The interval must be > 0 years."))
    if target_year <= base_year:
        raise ValueError(tx("Tahun target harus setelah tahun dasar (T2).", "The target year must be after the base year (T2)."))
    years = list(range(base_year + step, target_year + 1, step))
    if not years or years[-1] != target_year:
        years.append(target_year)
    return years


@dataclass
class MarkovProjection:
    base_year: int
    interval_years: int
    years: list[int]
    areas: np.ndarray            # (len(years), n) luas per kelas (satuan sama dengan base_areas)
    base_areas: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def to_dict(self, codes: Sequence[int], names: Sequence[str]) -> dict:
        return {
            "base_year": self.base_year,
            "interval_years": self.interval_years,
            "years": self.years,
            "classes": [{"code": int(c), "name": n} for c, n in zip(codes, names)],
            "base_areas": self.base_areas.tolist(),
            "areas": self.areas.tolist(),
            "warnings": self.warnings,
        }


def project_areas(base_areas: np.ndarray, P: np.ndarray, base_year: int,
                  interval_years: int, years: Sequence[int]) -> MarkovProjection:
    """Proyeksi luas setiap kelas ke tahun-tahun target (dihitung langsung dari T2)."""
    if interval_years <= 0:
        raise ValueError(tx("Selang T1->T2 harus > 0 tahun.", "The T1->T2 interval must be > 0 years."))
    out = []
    warnings: list[str] = []
    S0 = np.asarray(base_areas, dtype=float)
    for y in years:
        r = (y - base_year) / float(interval_years)
        Pr, w = fractional_power(P, r)
        for msg in w:
            if msg not in warnings:
                warnings.append(msg)
        out.append(S0 @ Pr)
    return MarkovProjection(base_year, interval_years, list(years), np.array(out), S0, warnings)


# ------------------------------------------------------------------ ringkasan
@dataclass
class ChangeSummary:
    persistence: np.ndarray
    gains: np.ndarray
    losses: np.ndarray
    net: np.ndarray
    swap: np.ndarray
    total_change: float
    total: float

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


def change_summary(area_matrix: np.ndarray) -> ChangeSummary:
    """Gain, loss, net change, dan swap per kelas (Pontius dkk., 2004)."""
    M = np.asarray(area_matrix, dtype=float)
    pers = np.diag(M).copy()
    gains = M.sum(axis=0) - pers
    losses = M.sum(axis=1) - pers
    return ChangeSummary(
        persistence=pers,
        gains=gains,
        losses=losses,
        net=gains - losses,
        swap=2 * np.minimum(gains, losses),
        total_change=float(M.sum() - pers.sum()),
        total=float(M.sum()),
    )
