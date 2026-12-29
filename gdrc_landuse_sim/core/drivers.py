"""Faktor pendorong statis dan dinamis (spesifikasi 3.3).

Statis: dihitung sekali. Dinamis (jarak ke kelas, kepadatan kelas tetangga): dihitung ulang dari
peta terbaru pada setiap langkah waktu.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from . import fuzzy, osm
from .raster_io import RasterGrid
from .spatial import dem_derivative, distance_to_features, euclidean_distance, neighbourhood_share, warp_array
from .text import tx

STATIC_KINDS = ("raster", "distance", "slope", "aspect", "roughness")
DYNAMIC_KINDS = ("class_distance", "class_density")


def kind_label(kind: str) -> str:
    return {
        "raster": tx("Nilai raster", "Raster value"),
        "distance": tx("Jarak ke fitur", "Distance to features"),
        "slope": tx("Kemiringan dari DEM", "Slope from DEM"),
        "aspect": tx("Aspek dari DEM", "Aspect from DEM"),
        "roughness": tx("Kekasaran dari DEM", "Roughness from DEM"),
        "class_distance": tx("Jarak ke kelas (dinamis)", "Distance to class (dynamic)"),
        "class_density": tx("Kepadatan kelas (dinamis)", "Class density (dynamic)"),
    }.get(kind, kind)


@dataclass
class DriverSpec:
    name: str
    kind: str = "raster"
    path: str = ""
    class_code: Optional[int] = None      # untuk driver dinamis
    window: int = 9                       # untuk class_density
    func: str = "linear_dec"
    a: Optional[float] = None
    b: Optional[float] = None
    source: str = ""                      # keterangan sumber data untuk laporan

    @property
    def dynamic(self) -> bool:
        return self.kind in DYNAMIC_KINDS

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DriverSpec":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class DriverStack:
    """Matriks nilai driver untuk sel yang valid saja (hemat memori)."""

    def __init__(self, specs: Sequence[DriverSpec], grid: RasterGrid, valid: np.ndarray, codes: Sequence[int],
                 progress: Optional[Callable[[float, str], None]] = None) -> None:
        names = [s.name for s in specs]
        if len(names) != len(set(names)):
            raise ValueError(tx("Nama faktor pendorong tidak boleh sama.", "Driving factor names must be unique."))
        self.specs = list(specs)
        self.grid = grid
        self.valid = valid
        self.codes = list(codes)
        self.cells = np.flatnonzero(valid.ravel())
        self.warnings: list[str] = []
        self._static: dict[str, np.ndarray] = {}
        self._points: dict[str, tuple[float, float]] = {}
        for i, s in enumerate(self.specs):
            if s.dynamic:
                if s.class_code not in self.codes:
                    raise ValueError(tx(f"Driver '{s.name}': kelas {s.class_code} tidak ada di legenda.",
                                        f"Driver '{s.name}': class {s.class_code} is not in the legend."))
                continue
            if progress:
                progress(i / max(len(self.specs), 1), tx(f"Menyiapkan faktor {s.name}", f"Preparing factor {s.name}"))
            self._static[s.name] = self._fill(s, self._load(s))

    # ------------------------------------------------------------ statis
    def _load(self, s: DriverSpec) -> np.ndarray:
        if not s.path:
            raise ValueError(tx(f"Driver '{s.name}' belum punya layer sumber.", f"Driver '{s.name}' has no source layer."))
        if s.kind == "raster":
            return warp_array(s.path, self.grid, categorical=False)
        if s.kind == "distance":
            note = osm.check_coverage(s.path, self.grid)
            d = distance_to_features(s.path, self.grid)
            near = float(d.ravel()[self.cells].min()) if self.cells.size else 0.0
            if near > 5 * self.grid.pixel_width * self.grid.linear_unit_to_m:
                self.warnings.append(tx(f"Driver '{s.name}': tidak ada fitur di dalam wilayah studi; yang terdekat berjarak {near / 1000:.1f} km.",
                                        f"Driver '{s.name}': no features inside the study area; the nearest one is {near / 1000:.1f} km away."))
            if note:
                self.warnings.append(note)
            return d
        return dem_derivative(s.path, self.grid, s.kind)

    def _fill(self, s: DriverSpec, arr: np.ndarray) -> np.ndarray:
        v = arr.ravel()[self.cells].astype(np.float32)
        bad = ~np.isfinite(v)
        share = bad.mean() if v.size else 0
        if share > 0.5:
            raise ValueError(tx(f"Driver '{s.name}' hanya menutupi {100 * (1 - share):.0f}% wilayah studi.",
                                f"Driver '{s.name}' covers only {100 * (1 - share):.0f}% of the study area."))
        if share > 0:
            v[bad] = np.median(v[~bad])
            if share > 0.001:
                self.warnings.append(tx(f"Driver '{s.name}': {100 * share:.1f}% sel kosong diisi nilai median.",
                                        f"Driver '{s.name}': {100 * share:.1f}% empty cells were filled with the median."))
        return v

    # ------------------------------------------------------------ dinamis
    def _dynamic(self, s: DriverSpec, idx_map: np.ndarray) -> np.ndarray:
        mask = idx_map == self.codes.index(s.class_code)
        u = self.grid.linear_unit_to_m
        if s.kind == "class_distance":
            d = euclidean_distance(mask, self.grid.pixel_width * u, self.grid.pixel_height * u)
            if not np.isfinite(d).any():
                d = np.full(mask.shape, np.hypot(*mask.shape) * self.grid.pixel_width * u, dtype=np.float32)
            return d.ravel()[self.cells]
        return neighbourhood_share(mask, s.window).ravel()[self.cells]

    # ------------------------------------------------------------ akses
    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    @property
    def has_dynamic(self) -> bool:
        return any(s.dynamic for s in self.specs)

    def __len__(self) -> int:
        return len(self.specs)

    def matrix(self, idx_map: np.ndarray) -> np.ndarray:
        """Nilai mentah (n_sel, n_driver)."""
        X = np.empty((self.cells.size, len(self.specs)), dtype=np.float32)
        for j, s in enumerate(self.specs):
            X[:, j] = self._dynamic(s, idx_map) if s.dynamic else self._static[s.name]
        return X

    def memberships(self, idx_map: np.ndarray, X: Optional[np.ndarray] = None) -> np.ndarray:
        """Keanggotaan fuzzy (n_sel, n_driver). Titik kontrol otomatis dikunci dari pemanggilan pertama."""
        X = self.matrix(idx_map) if X is None else X
        M = np.empty_like(X)
        for j, s in enumerate(self.specs):
            if s.name not in self._points:
                a0, b0 = fuzzy.auto_points(X[:, j])
                a, b = (a0 if s.a is None else s.a), (b0 if s.b is None else s.b)
                if b <= a:
                    b = a + 1.0
                self._points[s.name] = (a, b)
            a, b = self._points[s.name]
            M[:, j] = fuzzy.membership(X[:, j], s.func, a, b)
        return M

    def describe(self, X: np.ndarray) -> list[dict]:
        out = []
        for j, s in enumerate(self.specs):
            v = X[:, j]
            a, b = self._points.get(s.name, (s.a, s.b))
            out.append({"name": s.name, "kind": s.kind, "dynamic": s.dynamic, "source": s.source or s.path,
                        "func": s.func, "a": a, "b": b, "min": float(v.min()), "mean": float(v.mean()),
                        "max": float(v.max())})
        return out


def default_dynamic_drivers(codes: Sequence[int], names: Sequence[str]) -> list[DriverSpec]:
    """Driver dinamis bawaan: jarak ke setiap kelas."""
    return [DriverSpec(tx(f"Jarak ke {n}", f"Distance to {n}"), "class_distance", class_code=int(c))
            for c, n in zip(codes, names)]
