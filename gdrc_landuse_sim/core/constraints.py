"""Pembatas perubahan: kawasan hard/soft dan matriks elastisitas antarkelas (spesifikasi 3.4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np

from .raster_io import RasterGrid
from .spatial import zone_raster
from .text import tx


@dataclass
class ConstraintSpec:
    """Kawasan yang membatasi konversi.

    ``value`` = C: 0 berarti sel tidak boleh berubah (hard), 0-1 menekan peluang konversi (soft).
    ``to_classes`` kosong = berlaku untuk perubahan ke kelas apa pun.
    ``zones`` kosong = seluruh layer; bila diisi hanya nilai zona itu yang dibatasi.
    """

    name: str
    path: str = ""
    value: float = 0.0
    to_classes: list = field(default_factory=list)
    zone_field: str = ""
    zones: list = field(default_factory=list)

    @property
    def hard(self) -> bool:
        return self.value <= 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ConstraintSpec":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def constraint_mask(spec: ConstraintSpec, grid: RasterGrid) -> np.ndarray:
    z, vals = zone_raster(spec.path, spec.zone_field or None, grid)
    if not spec.zones:
        return z >= 0
    keep = [i for i, v in enumerate(vals) if v in {str(x) for x in spec.zones}]
    return np.isin(z, keep)


def build_constraints(specs: Sequence[ConstraintSpec], grid: RasterGrid, cells: np.ndarray, codes: Sequence[int],
                      masks: Optional[dict] = None) -> tuple[Optional[np.ndarray], list[dict]]:
    """Matriks C (n_sel, n_kelas) hasil kali semua pembatas, dan ringkasan luas sel terdampak."""
    if not specs:
        return None, []
    C = np.ones((cells.size, len(codes)), dtype=np.float32)
    info = []
    for s in specs:
        m = masks[s.name] if masks and s.name in masks else constraint_mask(s, grid)
        flat = m.ravel()[cells]
        if not 0 <= s.value <= 1:
            raise ValueError(tx(f"Nilai pembatas '{s.name}' harus 0-1.", f"Constraint '{s.name}' must be between 0 and 1."))
        ks = [codes.index(int(c)) for c in s.to_classes if int(c) in codes] if s.to_classes else range(len(codes))
        for k in ks:
            C[flat, k] *= s.value
        info.append({"name": s.name, "value": s.value, "cells": int(flat.sum()), "to_classes": list(s.to_classes)})
    return C, info
