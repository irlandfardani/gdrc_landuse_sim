"""Evaluasi hasil terhadap RTRW dan Kawasan Rawan Bencana (spesifikasi 8)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field as _field
from typing import Optional, Sequence

import numpy as np

from .raster_io import RasterGrid
from .spatial import zone_raster


@dataclass
class ZoningSpec:
    """Peta RTRW dan tabel padanan zona -> kelas tutupan lahan yang sesuai.

    rules: {nilai zona: {"classes": [kode], "protected": bool}}. Zona tanpa aturan tidak dinilai.
    """

    path: str = ""
    field: str = ""
    rules: dict = _field(default_factory=dict)
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ZoningSpec":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    @property
    def ready(self) -> bool:
        return bool(self.path) and any(r.get("classes") for r in self.rules.values())


@dataclass
class HazardSpec:
    """Kawasan Rawan Bencana. ``classes`` kosong = seluruh fitur layer dianggap rawan."""

    path: str = ""
    field: str = ""
    classes: list = _field(default_factory=list)
    name: str = "KRB"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HazardSpec":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


class Zoning:
    """Zonasi yang sudah dirasterisasi pada sel valid."""

    def __init__(self, spec: ZoningSpec, grid: RasterGrid, cells: np.ndarray, codes: Sequence[int]) -> None:
        z, vals = zone_raster(spec.path, spec.field or None, grid)
        self.zone = z.ravel()[cells]
        self.values = vals
        n = len(codes)
        self.rule = np.zeros((len(vals) + 1, n), dtype=bool)
        self.rated = np.zeros(len(vals) + 1, dtype=bool)
        self.protected = np.zeros(len(vals) + 1, dtype=bool)
        for i, v in enumerate(vals):
            r = spec.rules.get(v)
            if not r or not r.get("classes"):
                continue
            self.rated[i] = True
            self.protected[i] = bool(r.get("protected"))
            for c in r["classes"]:
                if int(c) in codes:
                    self.rule[i, list(codes).index(int(c))] = True

    def allowed(self) -> np.ndarray:
        """(n_sel, n_kelas) kelas yang sesuai peruntukan; sel tanpa aturan = semua boleh."""
        out = self.rule[self.zone]
        out[~self.rated[self.zone]] = True
        return out

    def rated_cells(self) -> np.ndarray:
        return self.rated[self.zone]


def evaluate_plan(zoning: Optional[Zoning], hazard: Optional[np.ndarray], start: np.ndarray, end: np.ndarray,
                  built: Optional[int], names: Sequence[str], pixel_area_m2: float) -> dict:
    """Kesesuaian peruntukan peta akhir dan paparan kelas terbangun di zona rawan.

    Raster hasil: 0 tidak dinilai, 1 sesuai, 2 penyimpangan, 3 terbangun baru di zona rawan.
    """
    ha = pixel_area_m2 / 10000.0
    code = np.zeros(end.size, dtype=np.uint8)
    out: dict = {"zones": [], "hazard": {}}
    if zoning is not None:
        ok_end = zoning.rule[zoning.zone, end]
        ok_start = zoning.rule[zoning.zone, start]
        rated = zoning.rated_cells()
        code[rated & ok_end] = 1
        code[rated & ~ok_end] = 2
        tot = rated.sum()
        out["rated_ha"] = float(tot * ha)
        out["conform_start"] = float((rated & ok_start).sum() / tot) if tot else None
        out["conform_end"] = float((rated & ok_end).sum() / tot) if tot else None
        out["new_deviation_ha"] = float((rated & ok_start & ~ok_end).sum() * ha)
        for i, v in enumerate(zoning.values):
            if not zoning.rated[i]:
                continue
            m = zoning.zone == i
            if not m.any():
                continue
            out["zones"].append({
                "zone": v, "protected": bool(zoning.protected[i]), "area_ha": float(m.sum() * ha),
                "conform_start": float(ok_start[m].mean()), "conform_end": float(ok_end[m].mean()),
                "deviation_ha": float((m & ~ok_end).sum() * ha),
                "new_deviation_ha": float((m & ok_start & ~ok_end).sum() * ha),
                "built_start_ha": float((m & (start == built)).sum() * ha) if built is not None else None,
                "built_end_ha": float((m & (end == built)).sum() * ha) if built is not None else None})
    if hazard is not None and built is not None:
        b0, b1 = hazard & (start == built), hazard & (end == built)
        new = b1 & ~b0
        code[new] = 3
        out["hazard"] = {"area_ha": float(hazard.sum() * ha), "built_start_ha": float(b0.sum() * ha),
                         "built_end_ha": float(b1.sum() * ha), "new_built_ha": float(new.sum() * ha),
                         "class": names[built]}
    out["code"] = code
    return out
