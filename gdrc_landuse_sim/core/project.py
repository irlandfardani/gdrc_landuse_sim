"""Konfigurasi proyek (.gdrcproj, JSON) — menyimpan input dan parameter agar dapat dibuka ulang."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from . import conversion
from .text import tx

PROJECT_EXT = ".gdrcproj"
ROLES = ("T0", "T1", "T2")


@dataclass
class LulcInput:
    path: str = ""
    year: int = 0

    @property
    def filled(self) -> bool:
        return bool(self.path)


@dataclass
class ProjectConfig:
    plugin_version: str = ""
    name: str = ""
    lulc: dict = field(default_factory=lambda: {r: asdict(LulcInput()) for r in ROLES})
    legend: dict = field(default_factory=lambda: {"classes": []})
    output_dir: str = ""
    target_epsg: Optional[int] = None
    resolution: Optional[float] = None
    target_year: Optional[int] = None
    step_years: int = 5
    lang: str = "en"
    last_run_dir: str = ""
    # --- v0.2 ke atas
    drivers: list = field(default_factory=list)          # [DriverSpec.to_dict()]
    weights: dict = field(default_factory=dict)          # {nama driver: {kode kelas: bobot}}
    constraints: list = field(default_factory=list)      # [ConstraintSpec.to_dict()]
    elasticity: dict = field(default_factory=dict)       # matriks konversi 0/1, lihat conversion.py
    potential: str = "none"                              # none | mce | ml
    ml: dict = field(default_factory=dict)               # MLParams
    ca: dict = field(default_factory=dict)               # CAParams
    built_code: Optional[int] = None                     # kelas terbangun (KRB, perbandingan)
    scenarios: list = field(default_factory=list)        # [Scenario.to_dict() + {"run": bool}]
    zoning: dict = field(default_factory=dict)           # ZoningSpec
    hazard: dict = field(default_factory=dict)           # HazardSpec
    thresholds: dict = field(default_factory=dict)       # ambang kalibrasi
    monte_carlo: dict = field(default_factory=lambda: {"runs": 0, "alpha": 0.5})
    standalone_ml: bool = False                          # Mode B
    calibration: dict = field(default_factory=dict)      # hasil kalibrasi terakhir
    last_simulation_dir: str = ""
    aoi_geojson: str = ""
    report: dict = field(default_factory=dict)           # judul, wilayah, penulis, dll.

    # ---------------------------------------------------------- akses
    def input(self, role: str) -> LulcInput:
        d = self.lulc.get(role) or {}
        return LulcInput(d.get("path", ""), int(d.get("year", 0) or 0))

    def set_input(self, role: str, path: str, year: int) -> None:
        self.lulc[role] = {"path": path or "", "year": int(year or 0)}

    def filled_roles(self) -> list[str]:
        return [r for r in ROLES if self.input(r).filled]

    def validate_inputs(self) -> list[str]:
        """Pesan galat (bahasa Indonesia) bila input belum lengkap/konsisten."""
        errors = []
        for r in ("T1", "T2"):
            if not self.input(r).filled:
                errors.append(tx(f"Peta tutupan lahan {r} wajib diisi.", f"Land cover map {r} is required."))
        roles = self.filled_roles()
        years = [self.input(r).year for r in roles]
        if any(y <= 0 for y in years):
            errors.append(tx("Tahun setiap peta harus diisi.", "Every map needs a year."))
        elif any(b <= a for a, b in zip(years, years[1:])):
            errors.append(tx("Tahun harus berurutan naik: T0 < T1 < T2.", "Years must increase: T0 < T1 < T2."))
        paths = [self.input(r).path for r in roles]
        if len(set(paths)) != len(paths):
            errors.append(tx("Peta T0/T1/T2 tidak boleh berkas yang sama.", "T0/T1/T2 must be different files."))
        for r in roles:
            if not Path(self.input(r).path).exists():
                errors.append(tx(f"Berkas {r} tidak ditemukan: ", f"File {r} not found: ") + self.input(r).path)
        if not self.output_dir:
            errors.append(tx("Folder keluaran belum dipilih.", "No output folder selected."))
        return errors

    def model_signature(self) -> str:
        """Sidik parameter yang memengaruhi model. Bila berubah, kalibrasi lama tidak berlaku lagi."""
        import hashlib
        keep = {"lulc": self.lulc, "legend": self.legend, "epsg": self.target_epsg, "res": self.resolution, "step": self.step_years,
                "constraints": self.constraints, "bans": conversion.bans(self.elasticity), "potential": self.potential, "ca": self.ca}
        if self.potential != "none":
            keep["drivers"] = self.drivers
        if self.potential == "mce":
            keep["weights"] = {d["name"]: self.weights.get(d["name"], {}) for d in self.drivers}
        if self.potential == "ml":
            keep["ml"] = self.ml
        return hashlib.sha1(json.dumps(keep, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]

    def gate(self) -> str:
        """Status gerbang kalibrasi: 'none', 'stale', 'review', 'passed', atau 'accepted'."""
        c = self.calibration or {}
        if not c.get("run_dir"):
            return "none"
        if c.get("signature") != self.model_signature():
            return "stale"
        return c.get("decision") or "review"

    # ---------------------------------------------------------- simpan/buka
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ProjectConfig":
        known = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        for r in ROLES:
            cfg.lulc.setdefault(r, asdict(LulcInput()))
        return cfg

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.suffix != PROJECT_EXT:
            path = path.with_suffix(PROJECT_EXT)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ProjectConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
