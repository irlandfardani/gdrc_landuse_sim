"""Spatial Alignment Engine: memeriksa dan menyamakan grid raster (spesifikasi 4.1).

Grid acuan bawaan adalah peta T2. Bila CRS acuan geografis (derajat), raster
diproyeksikan ke UTM agar luas piksel dalam meter persegi benar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from osgeo import gdal, osr

from .raster_io import RasterGrid, read_grid, read_info, same_crs
from .text import tx

gdal.UseExceptions()

STANDARD_RESOLUTIONS_M = [5, 10, 15, 20, 25, 30, 50, 60, 90, 100, 150, 200, 250, 500, 1000]


@dataclass
class LayerCheck:
    role: str                  # "T0", "T1", "T2", atau nama faktor
    path: str
    grid: RasterGrid
    nodata: Optional[float]
    dtype: str
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_row(self) -> dict:
        return {
            "role": self.role,
            "path": self.path,
            "crs": self.grid.crs_label,
            "resolution": f"{self.grid.pixel_width:g} x {self.grid.pixel_height:g}",
            "size": f"{self.grid.width} x {self.grid.height}",
            "nodata": "-" if self.nodata is None else f"{self.nodata:g}",
            "dtype": self.dtype,
            "status": "OK" if self.ok else "; ".join(self.issues),
        }


@dataclass
class AlignmentReport:
    reference_role: str
    layers: list[LayerCheck]
    warnings: list[str] = field(default_factory=list)

    @property
    def aligned(self) -> bool:
        return all(layer.ok for layer in self.layers)

    def to_dict(self) -> dict:
        return {
            "reference": self.reference_role,
            "aligned": self.aligned,
            "warnings": self.warnings,
            "layers": [layer.to_row() for layer in self.layers],
        }


def check_alignment(inputs: dict[str, str], reference_role: str = "T2") -> AlignmentReport:
    """Bandingkan setiap raster dengan grid acuan."""
    if reference_role not in inputs:
        raise ValueError(tx(f"Raster acuan {reference_role} belum diisi.", f"Reference raster {reference_role} is missing."))
    infos = {role: read_info(path) for role, path in inputs.items()}
    ref = infos[reference_role]["grid"]
    checks: list[LayerCheck] = []
    warnings: list[str] = []
    for role, info in infos.items():
        g: RasterGrid = info["grid"]
        issues = []
        if info["bands"] > 1:
            warnings.append(tx(f"{role}: raster memiliki {info['bands']} band; hanya band 1 yang dipakai.", f"{role}: raster has {info['bands']} bands; only band 1 is used."))
        if not g.crs_wkt:
            issues.append(tx("tanpa CRS", "no CRS"))
        elif not same_crs(g.crs_wkt, ref.crs_wkt):
            issues.append(tx("CRS berbeda", "different CRS"))
        if abs(g.pixel_width - ref.pixel_width) > 1e-9 * max(1, ref.pixel_width) or \
                abs(g.pixel_height - ref.pixel_height) > 1e-9 * max(1, ref.pixel_height):
            issues.append(tx("resolusi berbeda", "different resolution"))
        if (g.width, g.height) != (ref.width, ref.height) or any(
                abs(a - b) > 1e-6 * max(1.0, abs(a)) for a, b in zip(g.geotransform, ref.geotransform)):
            issues.append(tx("extent/ukuran berbeda", "different extent/size"))
        checks.append(LayerCheck(role, info["path"], g, info["nodata"], info["dtype"], issues))
    if ref.is_geographic:
        warnings.append(tx(
            "CRS acuan geografis (derajat). Luas piksel hanya pendekatan; grid kerja akan diproyeksikan ke UTM.",
            "Reference CRS is geographic (degrees). Pixel area is approximate; the working grid will be projected to UTM."))
    return AlignmentReport(reference_role, checks, warnings)


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    zone = min(max(zone, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


def suggest_resolution_m(pixel_deg: float, lat: float) -> float:
    meters = pixel_deg * 111320.0 * max(math.cos(math.radians(lat)), 0.1)
    return min(STANDARD_RESOLUTIONS_M, key=lambda r: abs(r - meters))


@dataclass
class TargetGrid:
    """Grid kerja akhir hasil harmonisasi."""

    grid: RasterGrid
    epsg: Optional[int]
    reprojected: bool
    note: str = ""


def plan_target_grid(
    reference_path: str,
    target_epsg: Optional[int] = None,
    resolution: Optional[float] = None,
) -> tuple[Optional[int], Optional[float], list[str]]:
    """Tentukan CRS & resolusi kerja. Kembalikan (epsg, resolusi, catatan)."""
    ref = read_grid(reference_path)
    notes: list[str] = []
    if target_epsg is None and ref.is_geographic:
        lon, lat = ref.center_lonlat()
        target_epsg = utm_epsg_for(lon, lat)
        notes.append(tx(f"CRS acuan geografis; grid kerja otomatis diproyeksikan ke EPSG:{target_epsg} (UTM).", f"Reference CRS is geographic; working grid automatically projected to EPSG:{target_epsg} (UTM)."))
        if not resolution:
            resolution = suggest_resolution_m(ref.pixel_width, lat)
            notes.append(tx(f"Resolusi kerja otomatis {resolution:g} m.", f"Automatic working resolution {resolution:g} m."))
    if target_epsg is not None:
        tgt = osr.SpatialReference()
        tgt.ImportFromEPSG(int(target_epsg))
        if same_crs(tgt.ExportToWkt(), ref.crs_wkt):
            target_epsg = None  # tidak perlu reproyeksi
    return target_epsg, (resolution or None), notes


def _choose_alg(src_res_in_target_units: float, dst_res: float, categorical: bool) -> str:
    """Kategorik: 'mode' bila diperkasar (>1,5x), selain itu 'near'. Kontinu: 'bilinear'."""
    if not categorical:
        return "bilinear"
    return "mode" if dst_res > 1.5 * max(src_res_in_target_units, 1e-12) else "near"


def _target_units_res(src: RasterGrid, target_epsg: Optional[int]) -> float:
    """Resolusi sumber dinyatakan dalam satuan CRS target."""
    if target_epsg is None:
        return src.pixel_width
    tgt = osr.SpatialReference()
    tgt.ImportFromEPSG(int(target_epsg))
    if src.is_geographic and tgt.IsProjected():
        lon, lat = src.center_lonlat()
        return src.pixel_width * 111320.0 * max(math.cos(math.radians(lat)), 0.1)
    if src.is_projected and tgt.IsGeographic():
        return src.pixel_width / 111320.0
    return src.pixel_width


def build_reference(
    reference_path: str,
    out_path: str,
    target_epsg: Optional[int],
    resolution: Optional[float],
    dst_nodata: Optional[float],
    categorical: bool = True,
) -> RasterGrid:
    """Warp raster acuan ke CRS/resolusi kerja (dengan targetAlignedPixels)."""
    src = read_grid(reference_path)
    res = resolution or None
    kwargs = dict(format="GTiff", creationOptions=["COMPRESS=LZW", "TILED=YES"], multithread=True)
    if target_epsg is not None:
        kwargs["dstSRS"] = f"EPSG:{int(target_epsg)}"
    if res:
        kwargs.update(xRes=res, yRes=res, targetAlignedPixels=True)
    if dst_nodata is not None:
        kwargs["dstNodata"] = dst_nodata
    src_res = _target_units_res(src, target_epsg)
    kwargs["resampleAlg"] = _choose_alg(src_res, res if res else src_res, categorical)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    gdal.Warp(str(out_path), str(reference_path), options=gdal.WarpOptions(**kwargs))
    return read_grid(out_path)


def warp_to_grid(
    src_path: str,
    grid: RasterGrid,
    out_path: str,
    categorical: bool = True,
    dst_nodata: Optional[float] = None,
) -> str:
    """Warp raster ke grid acuan yang persis sama (CRS, extent, ukuran)."""
    src = read_grid(src_path)
    xmin, ymin, xmax, ymax = grid.extent
    alg = _choose_alg(_approx_res_in(src, grid), grid.pixel_width, categorical)
    opts = gdal.WarpOptions(
        format="GTiff",
        outputBounds=(xmin, ymin, xmax, ymax),
        width=grid.width,
        height=grid.height,
        dstSRS=grid.crs_wkt,
        resampleAlg=alg,
        dstNodata=dst_nodata,
        creationOptions=["COMPRESS=LZW", "TILED=YES"],
        multithread=True,
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    gdal.Warp(str(out_path), str(src_path), options=opts)
    return str(out_path)


def _approx_res_in(src: RasterGrid, target: RasterGrid) -> float:
    """Perkiraan resolusi raster sumber dalam satuan grid target (untuk memilih resampling)."""
    if src.is_geographic and target.is_projected:
        lon, lat = src.center_lonlat()
        return src.pixel_width * 111320.0 * max(math.cos(math.radians(lat)), 0.1)
    if src.is_projected and target.is_geographic:
        return src.pixel_width / 111320.0
    return src.pixel_width


def harmonize(
    inputs: dict[str, str],
    out_dir: str,
    reference_role: str = "T2",
    target_epsg: Optional[int] = None,
    resolution: Optional[float] = None,
    dst_nodata: Optional[float] = None,
    categorical_roles: Optional[set[str]] = None,
    progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[dict[str, str], TargetGrid, list[str]]:
    """Samakan semua raster ke grid kerja.

    Mengembalikan (path per peran, grid kerja, catatan). Raster yang sudah selaras
    dan tidak perlu diubah dipakai langsung (tidak disalin).
    """
    progress = progress or (lambda p, m: None)
    categorical_roles = categorical_roles if categorical_roles is not None else set(inputs)
    epsg, res, notes = plan_target_grid(inputs[reference_role], target_epsg, resolution)
    ref_grid0 = read_grid(inputs[reference_role])
    need_ref_warp = epsg is not None or (res is not None and abs(res - ref_grid0.pixel_width) > 1e-9)
    out: dict[str, str] = {}
    out_dir_p = Path(out_dir)
    if need_ref_warp:
        progress(0.0, tx(f"Membangun grid kerja dari {reference_role}", f"Building working grid from {reference_role}"))
        ref_out = out_dir_p / f"{reference_role}_harmonized.tif"
        grid = build_reference(inputs[reference_role], str(ref_out), epsg, res, dst_nodata,
                               reference_role in categorical_roles)
        out[reference_role] = str(ref_out)
    else:
        grid = ref_grid0
        out[reference_role] = inputs[reference_role]
    others = [r for r in inputs if r != reference_role]
    for i, role in enumerate(others):
        progress((i + 1) / (len(others) + 1), tx(f"Harmonisasi {role}", f"Harmonizing {role}"))
        g = read_grid(inputs[role])
        if g.same_as(grid):
            out[role] = inputs[role]
            continue
        dst = out_dir_p / f"{role}_harmonized.tif"
        warp_to_grid(inputs[role], grid, str(dst), role in categorical_roles, dst_nodata)
        out[role] = str(dst)
        notes.append(tx(f"{role} diharmonisasi ke grid kerja.", f"{role} harmonized to the working grid."))
    progress(1.0, tx("Harmonisasi selesai", "Harmonization finished"))
    return out, TargetGrid(grid, epsg, need_ref_warp), notes
