"""Matriks konversi antarkelas: izin 0 atau 1 untuk setiap pasangan kelas.

1 = boleh berubah, 0 = dilarang. Baris = kelas asal, kolom = kelas tujuan. Disimpan di proyek sebagai

    {"codes": [2, 4, 5], "E": [[1, 1, 1], [1, 1, 1], [0, 0, 1]]}

Jumlah perubahan tetap berasal dari rantai Markov. Perubahan yang dilarang peluangnya menjadi 0, dan
peluang itu ditambahkan ke peluang tetap kelas asalnya.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

Pair = tuple[int, int]


def bans_from_config(cfg: Optional[dict]) -> set[Pair]:
    """Pasangan (asal, tujuan) yang dilarang.

    Membaca juga proyek v0.8-v0.9 yang menyimpan peluang ("edits"): peluang 0 adalah larangan, peluang lain
    diabaikan (lihat ``dropped_edits``). Angka di antara 0 dan 1 dari proyek v0.7 dibaca sebagai 1.
    """
    cfg = cfg or {}
    if "edits" in cfg:
        return {(int(e["from"]), int(e["to"])) for e in cfg["edits"] or [] if e["from"] != e["to"] and float(e["p"]) <= 0}
    codes, E = [int(c) for c in cfg.get("codes", [])], cfg.get("E") or []
    return {(a, b) for i, a in enumerate(codes) for j, b in enumerate(codes)
            if i != j and i < len(E) and j < len(E[i]) and float(E[i][j]) <= 0}


def dropped_edits(cfg: Optional[dict]) -> int:
    """Banyaknya peluang yang diedit manual di v0.8-v0.9 dan tidak dipakai lagi."""
    return sum(float(e["p"]) > 0 for e in (cfg or {}).get("edits") or [])


def to_config(codes: Sequence[int], banned: Iterable[Pair]) -> dict:
    codes = [int(c) for c in codes]
    return {"codes": codes, "E": allowed_mask(codes, banned).astype(int).tolist()}


def bans(cfg: Optional[dict]) -> list[list[int]]:
    """Larangan terurut, dipakai pada sidik parameter model."""
    return sorted([a, b] for a, b in bans_from_config(cfg))


def allowed_mask(codes: Sequence[int], banned: Iterable[Pair]) -> np.ndarray:
    codes = [int(c) for c in codes]
    ok = np.ones((len(codes), len(codes)), dtype=bool)
    for a, b in banned:
        if a in codes and b in codes and a != b:
            ok[codes.index(a), codes.index(b)] = False
    return ok


def apply_bans(P: np.ndarray, codes: Sequence[int], banned: Iterable[Pair]) -> np.ndarray:
    """Matriks transisi dengan larangan: peluangnya 0 dan diagonal menyerap selisihnya."""
    P, ok = np.asarray(P, dtype=float), allowed_mask(codes, banned)
    Q = np.where(ok, P, 0.0)
    for i in np.flatnonzero(~ok.all(axis=1)):
        Q[i, i] = max(0.0, 1 - (Q[i].sum() - Q[i, i]))
    return Q


def scale_changes(P: np.ndarray, scale: float) -> np.ndarray:
    """Kalikan semua peluang pindah kelas dengan ``scale`` (0-1); sisanya diserap diagonal."""
    if scale == 1:
        return P
    Q = np.array(P, dtype=float) * float(np.clip(scale, 0, 1))
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, 1 - Q.sum(1))
    return Q
