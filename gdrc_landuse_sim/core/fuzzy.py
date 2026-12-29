"""Standarisasi fuzzy faktor pendorong ke rentang 0-1 (Eastman, 2009; alur LanduseSim).

Fungsi 'sigmoid' dan 'J-shaped' memakai bentuk yang sama dengan modul FUZZY IDRISI:
sigmoid = cos^2, J-shaped = 1 / (1 + ((x - b) / (b - a))^2) dengan keanggotaan 0,5 di titik a.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .text import tx

FUNCTIONS = ("linear_dec", "linear_inc", "sigmoid_dec", "sigmoid_inc", "jshaped_dec", "jshaped_inc")


def function_label(key: str) -> str:
    return {
        "linear_dec": tx("Linear menurun", "Linear decreasing"),
        "linear_inc": tx("Linear menaik", "Linear increasing"),
        "sigmoid_dec": tx("Sigmoid menurun", "Sigmoid decreasing"),
        "sigmoid_inc": tx("Sigmoid menaik", "Sigmoid increasing"),
        "jshaped_dec": tx("J-shaped menurun", "J-shaped decreasing"),
        "jshaped_inc": tx("J-shaped menaik", "J-shaped increasing"),
    }.get(key, key)


def auto_points(x: np.ndarray) -> tuple[float, float]:
    """Titik kontrol bawaan: persentil 1 dan 99 (tahan terhadap pencilan)."""
    v = x[np.isfinite(x)]
    if v.size == 0:
        return 0.0, 1.0
    a, b = np.percentile(v, [1, 99])
    if b <= a:
        a, b = float(v.min()), float(v.max())
    if b <= a:
        b = a + 1.0
    return float(a), float(b)


def membership(x: np.ndarray, func: str = "linear_dec", a: Optional[float] = None,
               b: Optional[float] = None) -> np.ndarray:
    """Keanggotaan fuzzy. ``a`` < ``b`` adalah titik kontrol; None = otomatis dari data."""
    if func not in FUNCTIONS:
        raise ValueError(tx(f"Fungsi fuzzy tidak dikenal: {func}", f"Unknown fuzzy function: {func}"))
    x = np.asarray(x, dtype=np.float32)
    if a is None or b is None:
        a0, b0 = auto_points(x)
        a = a0 if a is None else a
        b = b0 if b is None else b
    if b <= a:
        raise ValueError(tx("Titik kontrol fuzzy harus a < b.", "Fuzzy control points must satisfy a < b."))
    kind, direction = func.split("_")
    z = (x - np.float32(a)) / np.float32(b - a)
    if kind == "linear":
        inc = np.clip(z, 0, 1)
    elif kind == "sigmoid":
        inc = np.cos((1 - np.clip(z, 0, 1)) * np.float32(np.pi / 2)) ** 2
    if kind == "jshaped":
        d = np.maximum(1 - z, 0) if direction == "inc" else np.maximum(z, 0)
        return (1.0 / (1.0 + d * d)).astype(np.float32)
    return (inc if direction == "inc" else 1 - inc).astype(np.float32)
