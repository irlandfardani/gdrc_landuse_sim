"""Skenario kebijakan (spesifikasi 7).

Nilai skenario adalah asumsi pengguna untuk studi kasusnya. Preset hanya menyediakan struktur;
contoh angka dari spesifikasi v2.0 tersedia melalui ``example_values``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from .ca_engine import DemandPlan
from .demand import targets_to_cells
from .raster_io import RasterGrid
from .spatial import euclidean_distance, rasterize_mask
from .text import tx

PRESET_KEYS = ("bau", "moderate", "optimistic", "pessimistic")


def preset_label(key: str) -> str:
    return {"bau": "Business as Usual", "moderate": tx("Moderat", "Moderate"), "optimistic": tx("Optimis", "Optimistic"),
            "pessimistic": tx("Pesimis", "Pessimistic")}.get(key, key)


@dataclass
class Attractor:
    """Pusat pertumbuhan/rencana infrastruktur: W dikali 1 + strength . max(0, 1 - d/radius)."""

    name: str
    path: str
    to_class: int
    start_year: int
    radius_m: float = 5000.0
    strength: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "Attractor":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Scenario:
    name: str
    key: str = "custom"
    demand_mode: str = "trend"                    # trend | target | hybrid
    targets_ha: dict = field(default_factory=dict)  # kode kelas -> ha pada tahun target
    multipliers: list = field(default_factory=list)  # [{from,to,value}], pengali peluang transisi Markov
    start_year: Optional[int] = None              # M berlaku setelah tahun ini
    elasticity_scale: float = 1.0                 # mengalikan semua peluang pindah kelas (0-1)
    rtrw_bonus: float = 0.0                       # W dikali 1 + bonus pada zona RTRW yang sesuai
    rtrw_strict: bool = False                     # konversi di luar peruntukan dilarang
    protect_constraints: bool = True              # pembatas kawasan diterapkan
    attractors: list = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        s = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        s.targets_ha = {int(k): v for k, v in (s.targets_ha or {}).items()}
        return s

    # ----------------------------------------------------------------
    def multiplier_matrix(self, codes: Sequence[int]) -> Optional[np.ndarray]:
        n = len(codes)
        M = np.ones((n, n))
        used = False
        for m in self.multipliers:
            v = float(m["value"])
            if v < 0:
                raise ValueError(tx("Pengganda skenario tidak boleh negatif.", "Scenario multipliers cannot be negative."))
            fr = range(n) if m.get("from") in (None, "", "*") else [codes.index(int(m["from"]))] if int(m["from"]) in codes else []
            to = range(n) if m.get("to") in (None, "", "*") else [codes.index(int(m["to"]))] if int(m["to"]) in codes else []
            for i in fr:
                for k in to:
                    if i != k:
                        M[i, k] *= v
                        used = used or v != 1
        return M if used else None

    def demand_plan(self, codes: Sequence[int], pixel_area_m2: float) -> DemandPlan:
        t = targets_to_cells(self.targets_ha, codes, pixel_area_m2) if self.demand_mode != "trend" else {}
        if self.demand_mode != "trend" and not t:
            raise ValueError(tx(f"Skenario '{self.name}' memakai target luas, tetapi belum ada target yang diisi.",
                                f"Scenario '{self.name}' uses area targets but none was entered."))
        return DemandPlan(self.demand_mode, t, self.multiplier_matrix(codes), self.start_year)

    @property
    def is_neutral(self) -> bool:
        return (self.demand_mode == "trend" and all(float(m["value"]) == 1 for m in self.multipliers)
                and self.elasticity_scale == 1 and self.rtrw_bonus == 0 and not self.rtrw_strict
                and self.protect_constraints and not self.attractors)


def preset(key: str) -> Scenario:
    """Skenario bawaan, semuanya netral sampai pengguna mengisi nilainya."""
    notes = {
        "bau": tx("Laju perubahan historis berlanjut.", "The historical rate of change continues."),
        "moderate": tx("Pengendalian sedang. Isi pengganda dan bobot RTRW sesuai kasus.", "Moderate control. Enter multipliers and the spatial-plan weight for your case."),
        "optimistic": tx("RTRW dan kawasan lindung ditegakkan. Isi nilai sesuai kasus.", "Spatial plan and protected areas are enforced. Enter values for your case."),
        "pessimistic": tx("Konversi lebih cepat, pengendalian lemah. Isi nilai sesuai kasus.", "Faster conversion, weak control. Enter values for your case."),
    }
    return Scenario(preset_label(key), key, note=notes[key])


def example_values(s: Scenario, built: int, farm: Sequence[int], forest: Sequence[int]) -> Scenario:
    """Contoh angka dari spesifikasi v2.0. Hanya ilustrasi, wajib disesuaikan dengan studi kasus."""
    out = Scenario.from_dict(s.to_dict())

    def pairs(farm_v, forest_v):
        return ([{"from": int(c), "to": int(built), "value": farm_v} for c in farm]
                + [{"from": int(c), "to": int(built), "value": forest_v} for c in forest])
    if s.key == "moderate":
        out.multipliers, out.rtrw_bonus = pairs(0.75, 0.5), 0.5
    elif s.key == "optimistic":
        out.multipliers, out.rtrw_bonus, out.rtrw_strict = pairs(0.4, 0.1), 1.0, True
    elif s.key == "pessimistic":
        out.multipliers, out.protect_constraints = pairs(1.5, 1.3), False
    return out


def weight_function(sc: Scenario, grid: RasterGrid, cells: np.ndarray, codes: Sequence[int],
                    allowed: Optional[np.ndarray]) -> Callable[[int], Optional[np.ndarray]]:
    """Fungsi W(tahun). ``allowed`` (n_sel, n_kelas) True bila kelas sesuai peruntukan RTRW, NaN-safe."""
    base = None
    if allowed is not None and (sc.rtrw_bonus or sc.rtrw_strict):
        base = np.where(allowed, np.float32(1 + sc.rtrw_bonus), np.float32(0 if sc.rtrw_strict else 1)).astype(np.float32)
    fields = []
    u = grid.linear_unit_to_m
    for a in sc.attractors:
        a = a if isinstance(a, Attractor) else Attractor.from_dict(a)
        if int(a.to_class) not in codes:
            raise ValueError(tx(f"Kelas penarik '{a.name}' tidak ada di legenda.", f"Class of attractor '{a.name}' is not in the legend."))
        d = euclidean_distance(rasterize_mask(a.path, grid), grid.pixel_width * u, grid.pixel_height * u).ravel()[cells]
        fields.append((int(a.start_year), codes.index(int(a.to_class)),
                       (1 + a.strength * np.clip(1 - d / max(a.radius_m, 1e-6), 0, 1)).astype(np.float32)))
    if base is None and not fields:
        return lambda year: None

    def w(year: int) -> Optional[np.ndarray]:
        act = [f for f in fields if year > f[0]]
        if not act:
            return base
        W = np.ones((cells.size, len(codes)), dtype=np.float32) if base is None else base.copy()
        for _, k, v in act:
            W[:, k] *= v
        return W
    return w
