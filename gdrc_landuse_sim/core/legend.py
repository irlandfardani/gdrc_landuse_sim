"""Legenda kelas tutupan lahan: kode, nama, dan warna.

Legenda dipakai di seluruh alur (tabel, grafik, simbologi QGIS, laporan),
sehingga satu sumber kebenaran untuk kode kelas.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .text import tx

# Palet cadangan (dapat dibedakan dengan baik, ramah cetak)
FALLBACK_PALETTE = [
    "#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#98df8a",
    "#ff9896", "#ffbb78", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7",
    "#dbdb8d", "#9edae5",
]

# Tebakan warna berdasarkan kata kunci nama kelas (Indonesia & Inggris)
KEYWORD_COLORS = [
    (r"bakau|mangrove", "#00a884"),
    (r"tambak|fishpond|aquaculture", "#73dfff"),
    (r"air|water|sungai|danau|waduk|laut|river|lake", "#419bdf"),
    (r"hutan|forest|tree|pepohonan", "#2e7d32"),
    (r"perkebunan|kebun|plantation|campuran|mixed", "#9bbb59"),
    (r"sawah|padi|paddy|rice", "#f2d64b"),
    (r"pertanian|tegalan|ladang|crop|agri", "#e49635"),
    (r"semak|belukar|shrub|scrub|rumput|grass|range", "#c8d97a"),
    (r"terbangun|permukiman|pemukiman|built|urban|settle|kota|industri", "#c4281b"),
    (r"kosong|terbuka|bare|tanah", "#a59b8f"),
    (r"awan|cloud", "#9e9e9e"),
]


@dataclass
class LandClass:
    """Satu kelas tutupan lahan.

    ``source_codes``: kode asli di raster yang dipetakan ke ``code`` (reklasifikasi).
    Kosong berarti nilai raster sama dengan ``code``.
    ``include``: False berarti kelas tidak dimodelkan (mis. awan, salju); selnya dikeluarkan
    dari perhitungan seperti NoData.
    """

    code: int
    name: str
    color: str = "#7f7f7f"
    source_codes: list = field(default_factory=list)
    include: bool = True

    @property
    def raw_codes(self) -> list[int]:
        return [int(c) for c in self.source_codes] if self.source_codes else [self.code]

    def __post_init__(self) -> None:
        self.code = int(self.code)
        self.source_codes = [int(c) for c in (self.source_codes or [])]
        self.include = bool(self.include)
        self.name = str(self.name).strip() or f"Class {self.code}"
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(self.color)):
            raise ValueError(tx(f"Warna kelas {self.code} tidak valid: ", f"Invalid colour for class {self.code}: ") + repr(self.color))
        self.color = self.color.lower()


# ------------------------------------------------------------------ preset
# Preset untuk produk LULC global yang umum dipakai (lihat spesifikasi 3.2).
# (kode urut, [kode asli raster], nama ID, nama EN, warna, dimodelkan?)
# Kode dibuat berurutan 1..N; kelas yang bukan tutupan lahan (awan, salju/es) diletakkan
# di akhir dan TIDAK dimodelkan secara bawaan.
PRESETS: dict[str, dict] = {
    # Esri 10m Annual LULC dengan nilai yang sudah di-remap 1-9 (mis. koleksi GEE sat-io), warna sesuai tabel GDRC
    "esri_lulc": {
        "label": {"id": "Esri 10m Annual Land Cover (nilai remap 1\u20139)",
                  "en": "Esri 10m Annual Land Cover (remapped values 1\u20139)"},
        "classes": [
            (1, [], "Badan Air", "Water", "#1a5bab", True),
            (2, [], "Pepohonan", "Trees", "#358221", True),
            (3, [], "Vegetasi Tergenang", "Flooded Vegetation", "#87d19e", True),
            (4, [], "Pertanian", "Crops", "#ffdb5c", True),
            (5, [], "Lahan Terbangun", "Built Area", "#ed022a", True),
            (6, [], "Lahan Terbuka", "Bare Ground", "#ede9e4", True),
            (7, [], "Salju/Es", "Snow/Ice", "#f2faff", False),
            (8, [], "Awan", "Clouds", "#c8c8c8", False),
            (9, [], "Padang Rumput/Semak", "Rangeland", "#c6ad8d", True),
        ],
    },
    # Berkas asli Esri (nilai 1,2,4,5,7,8,9,10,11) dipetakan ke skema remap 1-9 yang sama
    "esri_lulc_raw": {
        "label": {"id": "Esri 10m Annual Land Cover (nilai asli Esri 1\u201311)",
                  "en": "Esri 10m Annual Land Cover (original Esri values 1\u201311)"},
        "classes": [
            (1, [1], "Badan Air", "Water", "#1a5bab", True),
            (2, [2], "Pepohonan", "Trees", "#358221", True),
            (3, [4], "Vegetasi Tergenang", "Flooded Vegetation", "#87d19e", True),
            (4, [5], "Pertanian", "Crops", "#ffdb5c", True),
            (5, [7], "Lahan Terbangun", "Built Area", "#ed022a", True),
            (6, [8], "Lahan Terbuka", "Bare Ground", "#ede9e4", True),
            (7, [9], "Salju/Es", "Snow/Ice", "#f2faff", False),
            (8, [10], "Awan", "Clouds", "#c8c8c8", False),
            (9, [11], "Padang Rumput/Semak", "Rangeland", "#c6ad8d", True),
        ],
    },
    "esri_lulc_2020": {
        "label": {"id": "Esri 2020 Land Cover (v1, 10 kelas)", "en": "Esri 2020 Land Cover (v1, 10 classes)"},
        "classes": [
            (1, [1], "Badan Air", "Water", "#419bdf", True),
            (2, [2], "Pepohonan", "Trees", "#397d49", True),
            (3, [3], "Rumput", "Grass", "#88b053", True),
            (4, [4], "Vegetasi Tergenang", "Flooded Vegetation", "#7a87c6", True),
            (5, [5], "Pertanian", "Crops", "#e49635", True),
            (6, [6], "Semak Belukar", "Scrub/Shrub", "#dfc35a", True),
            (7, [7], "Lahan Terbangun", "Built Area", "#c4281b", True),
            (8, [8], "Lahan Terbuka", "Bare Ground", "#a59b8f", True),
            (9, [9], "Salju/Es", "Snow/Ice", "#b39fe1", False),
            (10, [10], "Awan", "Clouds", "#616161", False),
        ],
    },
    "dynamic_world": {
        "label": {"id": "Google Dynamic World V1", "en": "Google Dynamic World V1"},
        "classes": [
            (1, [0], "Badan Air", "Water", "#419bdf", True),
            (2, [1], "Pepohonan", "Trees", "#397d49", True),
            (3, [2], "Rumput", "Grass", "#88b053", True),
            (4, [3], "Vegetasi Tergenang", "Flooded Vegetation", "#7a87c6", True),
            (5, [4], "Pertanian", "Crops", "#e49635", True),
            (6, [5], "Semak Belukar", "Shrub & Scrub", "#dfc35a", True),
            (7, [6], "Lahan Terbangun", "Built", "#c4281b", True),
            (8, [7], "Lahan Terbuka", "Bare", "#a59b8f", True),
            (9, [8], "Salju/Es", "Snow & Ice", "#b39fe1", False),
        ],
    },
    "esa_worldcover": {
        "label": {"id": "ESA WorldCover 10m", "en": "ESA WorldCover 10m"},
        "classes": [
            (1, [10], "Tutupan Pohon", "Tree cover", "#006400", True),
            (2, [20], "Semak Belukar", "Shrubland", "#ffbb22", True),
            (3, [30], "Padang Rumput", "Grassland", "#ffff4c", True),
            (4, [40], "Lahan Pertanian", "Cropland", "#f096ff", True),
            (5, [50], "Lahan Terbangun", "Built-up", "#fa0000", True),
            (6, [60], "Lahan Terbuka/Jarang Vegetasi", "Bare / sparse vegetation", "#b4b4b4", True),
            (7, [80], "Badan Air Permanen", "Permanent water bodies", "#0064c8", True),
            (8, [90], "Lahan Basah Herba", "Herbaceous wetland", "#0096a0", True),
            (9, [95], "Mangrove", "Mangroves", "#00cf75", True),
            (10, [100], "Lumut & Liken", "Moss and lichen", "#fae6a0", True),
            (11, [70], "Salju/Es", "Snow and ice", "#f0f0f0", False),
        ],
    },
}

# Kata kunci kelas non-tutupan lahan yang bawaannya tidak dimodelkan
NON_LAND_RE = r"\b(awan|cloud|clouds|salju|snow|es|ice)\b"


def guess_color(name: str, index: int = 0) -> str:
    """Tebak warna dari nama kelas; jika tidak ada yang cocok pakai palet cadangan."""
    low = name.lower()
    for pattern, color in KEYWORD_COLORS:
        if re.search(pattern, low):
            return color
    return FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)]


@dataclass
class Legend:
    """Kumpulan kelas, terurut menurut kode."""

    classes: list[LandClass] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.classes = sorted(self.classes, key=lambda c: c.code)
        codes = [c.code for c in self.classes]
        if len(codes) != len(set(codes)):
            raise ValueError(tx("Kode kelas pada legenda tidak boleh ganda.", "Legend class codes must be unique."))
        raw = [r for c in self.classes for r in c.raw_codes]
        if len(raw) != len(set(raw)):
            dup = sorted({r for r in raw if raw.count(r) > 1})
            raise ValueError(tx("Kode asli raster dipetakan ke lebih dari satu kelas: ",
                                "Source raster codes are mapped to more than one class: ") + ", ".join(map(str, dup)))

    # ---------------------------------------------------------- konstruktor
    @classmethod
    def from_codes(cls, codes: Iterable[int], lang: str = "en") -> "Legend":
        """Legenda bawaan dari daftar kode (nama 'Kelas N', warna palet)."""
        word = "Kelas" if lang == "id" else "Class"
        return cls([LandClass(int(c), f"{word} {int(c)}", FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)])
                    for i, c in enumerate(sorted(set(int(x) for x in codes)))])

    @classmethod
    def from_preset(cls, key: str, lang: str = "en", only_codes: Iterable[int] | None = None) -> "Legend":
        """Legenda preset. ``only_codes`` = nilai asli yang ditemukan di raster (kelas lain dibuang)."""
        preset = PRESETS[key]
        keep = set(int(c) for c in only_codes) if only_codes is not None else None
        items = []
        for code, src, name_id, name_en, color, include in preset["classes"]:
            if keep is None or keep.intersection(src or [code]):
                items.append(LandClass(code, name_id if lang == "id" else name_en, color, list(src), include))
        # kode tetap sesuai preset (tidak dinomori ulang) agar sama dengan nilai data
        return cls(items)

    @classmethod
    def from_dict(cls, data: dict) -> "Legend":
        return cls([LandClass(**c) for c in data.get("classes", [])])

    @classmethod
    def load_json(cls, path: str | Path) -> "Legend":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---------------------------------------------------------- akses
    @property
    def codes(self) -> list[int]:
        return [c.code for c in self.classes]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def colors(self) -> list[str]:
        return [c.color for c in self.classes]

    def __len__(self) -> int:
        return len(self.classes)

    def index_of(self, code: int) -> int:
        return self.codes.index(int(code))

    def name_of(self, code: int) -> str:
        for c in self.classes:
            if c.code == int(code):
                return c.name
        return tx(f"Kelas {code}", f"Class {code}")

    def merged_with_codes(self, codes: Iterable[int], lang: str = "en") -> "Legend":
        """Tambahkan nilai raster yang belum tercakup kelas mana pun, tanpa mengubah kelas lama."""
        word = "Kelas" if lang == "id" else "Class"
        out = list(self.classes)
        covered = {r for c in out for r in c.raw_codes}
        used_codes = {c.code for c in out}
        for raw in sorted(set(int(x) for x in codes)):
            if raw in covered:
                continue
            code = raw if raw not in used_codes else max(used_codes | {0}) + 1
            src = [] if code == raw else [raw]
            out.append(LandClass(code, f"{word} {raw}", FALLBACK_PALETTE[len(out) % len(FALLBACK_PALETTE)], src))
            covered.add(raw)
            used_codes.add(code)
        return Legend(out)

    def included(self) -> "Legend":
        """Hanya kelas yang dimodelkan."""
        return Legend([c for c in self.classes if c.include])

    def excluded(self) -> list[LandClass]:
        return [c for c in self.classes if not c.include]

    def remap(self, array: np.ndarray) -> np.ndarray:
        """Nilai asli raster -> kode kelas legenda; nilai yang tidak dipetakan -> -1."""
        arr = np.asarray(array)
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.where(np.isfinite(arr), arr, -1)
        arr = arr.astype(np.int64, copy=False)
        pairs = [(r, c.code) for c in self.classes for r in c.raw_codes]
        if not pairs:
            return np.full(arr.shape, -1, dtype=np.int64)
        size = max(r for r, _ in pairs) + 1
        lut = np.full(size, -1, dtype=np.int64)
        for r, code in pairs:
            if r >= 0:
                lut[r] = code
        out = np.full(arr.shape, -1, dtype=np.int64)
        ok = (arr >= 0) & (arr < size)
        out[ok] = lut[arr[ok]]
        return out

    # ---------------------------------------------------------- simpan
    def to_dict(self) -> dict:
        return {"classes": [asdict(c) for c in self.classes]}

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
