"""Metrik lanskap: Patch Density, Edge Density, dan Shannon Diversity (McGarigal & Marks, 1995)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


def landscape_metrics(idx: np.ndarray, n: int, pixel_w_m: float, pixel_h_m: float, names: Sequence[str]) -> dict:
    """PD (patch/100 ha), ED (m/ha), SHDI, LPI (%), per kelas dan lanskap. Tetangga 8 arah."""
    valid = idx >= 0
    N = int(valid.sum())
    area_ha = N * pixel_w_m * pixel_h_m / 10000.0
    if not N:
        return {}
    # tepi: batas antara dua sel valid yang berbeda kelas; batas wilayah studi tidak dihitung
    v = valid[:, 1:] & valid[:, :-1] & (idx[:, 1:] != idx[:, :-1])
    h = valid[1:] & valid[:-1] & (idx[1:] != idx[:-1])
    edge_total = v.sum() * pixel_h_m + h.sum() * pixel_w_m
    out = {"area_ha": area_ha, "ed": float(edge_total / area_ha), "classes": []}
    p = np.bincount(idx[valid], minlength=n) / N
    out["shdi"] = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    patches = 0
    lpi = 0.0
    for k in range(n):
        m = idx == k
        cells = int(m.sum())
        if not cells:
            out["classes"].append({"class": names[k], "np": 0, "pd": 0.0, "ed": 0.0, "lpi": 0.0, "mps_ha": 0.0})
            continue
        ek = ((v & (m[:, 1:] | m[:, :-1])).sum() * pixel_h_m + (h & (m[1:] | m[:-1])).sum() * pixel_w_m)
        if _ndi is not None:
            lab, num = _ndi.label(m, structure=np.ones((3, 3), dtype=int))
            big = int(np.bincount(lab.ravel())[1:].max())
        else:
            num, big = 0, 0
        patches += num
        lpi = max(lpi, 100 * big / N)
        out["classes"].append({"class": names[k], "np": int(num), "pd": float(num / area_ha * 100), "ed": float(ek / area_ha),
                               "lpi": float(100 * big / N), "mps_ha": float(cells * pixel_w_m * pixel_h_m / 1e4 / max(num, 1))})
    out["np"] = patches
    out["pd"] = float(patches / area_ha * 100)
    out["lpi"] = float(lpi)
    return out
