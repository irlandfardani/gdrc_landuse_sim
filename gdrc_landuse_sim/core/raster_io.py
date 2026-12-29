"""Baca/tulis raster dengan GDAL dan deskripsi grid raster."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from osgeo import gdal, osr

from .legend import Legend, hex_to_rgb
from .text import tx

gdal.UseExceptions()


@dataclass
class RasterGrid:
    """Deskripsi grid: transformasi, CRS, dan ukuran."""

    geotransform: tuple
    crs_wkt: str
    width: int
    height: int

    @property
    def pixel_width(self) -> float:
        return abs(self.geotransform[1])

    @property
    def pixel_height(self) -> float:
        return abs(self.geotransform[5])

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax)."""
        gt = self.geotransform
        x0, y0 = gt[0], gt[3]
        x1 = x0 + gt[1] * self.width
        y1 = y0 + gt[5] * self.height
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    @property
    def is_projected(self) -> bool:
        srs = self.srs
        return bool(srs is not None and srs.IsProjected())

    @property
    def is_geographic(self) -> bool:
        srs = self.srs
        return bool(srs is not None and srs.IsGeographic())

    @property
    def srs(self) -> Optional[osr.SpatialReference]:
        if not self.crs_wkt:
            return None
        srs = osr.SpatialReference()
        srs.ImportFromWkt(self.crs_wkt)
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        return srs

    @property
    def crs_label(self) -> str:
        srs = self.srs
        if srs is None:
            return tx("(tanpa CRS)", "(no CRS)")
        srs.AutoIdentifyEPSG()
        code = srs.GetAuthorityCode(None)
        name = srs.GetName() or ""
        return f"EPSG:{code} {name}".strip() if code else name or tx("(CRS tidak dikenal)", "(unknown CRS)")

    @property
    def linear_unit_to_m(self) -> float:
        srs = self.srs
        if srs is not None and srs.IsProjected():
            return float(srs.GetLinearUnits() or 1.0)
        return 1.0

    def pixel_area_m2(self) -> float:
        """Luas satu piksel dalam m².

        Untuk CRS geografis, luas didekati pada lintang tengah extent dan sebaiknya
        raster diharmonisasi ke CRS terproyeksi (UTM) lebih dulu.
        """
        if self.is_projected:
            u = self.linear_unit_to_m
            return self.pixel_width * u * self.pixel_height * u
        if self.is_geographic:
            xmin, ymin, xmax, ymax = self.extent
            lat = math.radians((ymin + ymax) / 2.0)
            m_per_deg_lat = 111132.954 - 559.822 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat)
            m_per_deg_lon = 111412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat)
            return self.pixel_width * m_per_deg_lon * self.pixel_height * m_per_deg_lat
        return self.pixel_width * self.pixel_height

    def center_lonlat(self) -> tuple[float, float]:
        xmin, ymin, xmax, ymax = self.extent
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        srs = self.srs
        if srs is None or srs.IsGeographic():
            return cx, cy
        wgs = osr.SpatialReference()
        wgs.ImportFromEPSG(4326)
        wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        tr = osr.CoordinateTransformation(srs, wgs)
        lon, lat, _ = tr.TransformPoint(cx, cy)
        return lon, lat

    def lonlat_bounds(self) -> Optional[tuple[float, float, float, float]]:
        """(lon min, lat min, lon maks, lat maks) WGS 84; None bila raster tanpa CRS."""
        srs = self.srs
        if srs is None:
            return None
        wgs = osr.SpatialReference()
        wgs.ImportFromEPSG(4326)
        wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        return tuple(osr.CoordinateTransformation(srs, wgs).TransformBounds(*self.extent, 21))

    def same_as(self, other: "RasterGrid", tol: float = 1e-6) -> bool:
        if (self.width, self.height) != (other.width, other.height):
            return False
        if not all(abs(a - b) <= tol * max(1.0, abs(a)) for a, b in zip(self.geotransform, other.geotransform)):
            return False
        return same_crs(self.crs_wkt, other.crs_wkt)

    def to_dict(self) -> dict:
        return {
            "geotransform": list(self.geotransform),
            "crs": self.crs_label,
            "width": self.width,
            "height": self.height,
            "pixel_width": self.pixel_width,
            "pixel_height": self.pixel_height,
            "extent": list(self.extent),
        }


@dataclass
class RasterData:
    array: np.ndarray
    grid: RasterGrid
    nodata: Optional[float]

    def valid_mask(self) -> np.ndarray:
        if self.nodata is None:
            return np.ones(self.array.shape, dtype=bool)
        if isinstance(self.nodata, float) and math.isnan(self.nodata):
            return ~np.isnan(self.array)
        return self.array != self.nodata


def bbox_coverage(outer: Sequence[float], inner: Sequence[float]) -> float:
    """Bagian (0-1) kotak ``inner`` yang tertutup kotak ``outer``; keduanya (xmin, ymin, xmax, ymax)."""
    w = min(outer[2], inner[2]) - max(outer[0], inner[0])
    h = min(outer[3], inner[3]) - max(outer[1], inner[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0


def same_crs(wkt_a: str, wkt_b: str) -> bool:
    if not wkt_a and not wkt_b:
        return True
    if not wkt_a or not wkt_b:
        return False
    a, b = osr.SpatialReference(), osr.SpatialReference()
    a.ImportFromWkt(wkt_a)
    b.ImportFromWkt(wkt_b)
    return bool(a.IsSame(b))


def read_grid(path: str | Path) -> RasterGrid:
    ds = gdal.Open(str(path))
    try:
        return RasterGrid(tuple(ds.GetGeoTransform()), ds.GetProjection() or "", ds.RasterXSize, ds.RasterYSize)
    finally:
        ds = None


def read_info(path: str | Path) -> dict:
    """Ringkasan raster untuk laporan keselarasan."""
    ds = gdal.Open(str(path))
    try:
        band = ds.GetRasterBand(1)
        grid = RasterGrid(tuple(ds.GetGeoTransform()), ds.GetProjection() or "", ds.RasterXSize, ds.RasterYSize)
        return {
            "path": str(path),
            "grid": grid,
            "nodata": band.GetNoDataValue(),
            "dtype": gdal.GetDataTypeName(band.DataType),
            "bands": ds.RasterCount,
        }
    finally:
        ds = None


def read_raster(path: str | Path, band: int = 1) -> RasterData:
    ds = gdal.Open(str(path))
    try:
        b = ds.GetRasterBand(band)
        arr = b.ReadAsArray()
        grid = RasterGrid(tuple(ds.GetGeoTransform()), ds.GetProjection() or "", ds.RasterXSize, ds.RasterYSize)
        return RasterData(arr, grid, b.GetNoDataValue())
    finally:
        ds = None


def unique_values(path: str | Path, band: int = 1, max_values: int = 512, block_rows: int = 1024) -> list[int]:
    """Nilai unik raster kategorik (dibaca per blok agar hemat memori), tanpa NoData."""
    ds = gdal.Open(str(path))
    try:
        b = ds.GetRasterBand(band)
        nodata = b.GetNoDataValue()
        found: set[int] = set()
        for y0 in range(0, ds.RasterYSize, block_rows):
            rows = min(block_rows, ds.RasterYSize - y0)
            arr = b.ReadAsArray(0, y0, ds.RasterXSize, rows)
            vals = np.unique(arr)
            if nodata is not None:
                vals = vals[vals != nodata]
            if np.issubdtype(vals.dtype, np.floating):
                vals = vals[np.isfinite(vals)]
                if np.any(vals != np.round(vals)):
                    raise ValueError(tx(
                        f"Raster {Path(path).name} berisi nilai pecahan; peta tutupan lahan harus berupa kode kelas bulat.",
                        f"Raster {Path(path).name} contains fractional values; a land cover map must hold integer class codes."))
            found.update(int(v) for v in vals)
            if len(found) > max_values:
                raise ValueError(tx(
                    f"Raster {Path(path).name} memiliki lebih dari {max_values} nilai unik; "
                    "kemungkinan bukan peta kategorik (tutupan lahan).",
                    f"Raster {Path(path).name} has more than {max_values} unique values; "
                    "it is probably not a categorical (land cover) map."))
        return sorted(found)
    finally:
        ds = None


def choose_dtype_nodata(codes: list[int]) -> tuple[int, int]:
    """Pilih tipe data GDAL dan nilai NoData yang tidak bentrok dengan kode kelas."""
    mx = max(codes) if codes else 0
    mn = min(codes) if codes else 0
    if mn >= 0 and mx <= 254:
        return gdal.GDT_Byte, 255
    if mn >= 0 and mx <= 65534:
        return gdal.GDT_UInt16, 65535
    return gdal.GDT_Int32, -2147483648


def write_raster(
    path: str | Path,
    array: np.ndarray,
    grid: RasterGrid,
    nodata: Optional[float] = None,
    gdal_type: Optional[int] = None,
    legend: Optional[Legend] = None,
    description: str = "",
) -> Path:
    """Tulis GeoTIFF (LZW). Bila legenda diberikan, tabel warna & nama kategori disematkan."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if gdal_type is None:
        gdal_type = gdal_array_type(array.dtype)
    drv = gdal.GetDriverByName("GTiff")
    opts = ["COMPRESS=LZW", "TILED=YES"]
    if array.size > 2**31:
        opts.append("BIGTIFF=YES")
    ds = drv.Create(str(path), grid.width, grid.height, 1, gdal_type, options=opts)
    try:
        ds.SetGeoTransform(grid.geotransform)
        if grid.crs_wkt:
            ds.SetProjection(grid.crs_wkt)
        band = ds.GetRasterBand(1)
        if nodata is not None:
            band.SetNoDataValue(float(nodata))
        if description:
            band.SetDescription(description)
        # Tabel warna harus diset sebelum data ditulis (batasan GeoTIFF)
        if legend is not None and gdal_type == gdal.GDT_Byte and len(legend):
            ct = gdal.ColorTable()
            names = [""] * 256
            for c in legend.classes:
                if 0 <= c.code <= 255:
                    r, g, b = hex_to_rgb(c.color)
                    ct.SetColorEntry(c.code, (r, g, b, 255))
                    names[c.code] = c.name
            band.SetRasterColorTable(ct)
            band.SetRasterColorInterpretation(gdal.GCI_PaletteIndex)
            band.SetRasterCategoryNames(names)
        band.WriteArray(array)
        band.FlushCache()
    finally:
        ds = None
    return path


def gdal_array_type(dtype: np.dtype) -> int:
    mapping = {
        np.dtype("uint8"): gdal.GDT_Byte,
        np.dtype("uint16"): gdal.GDT_UInt16,
        np.dtype("int16"): gdal.GDT_Int16,
        np.dtype("uint32"): gdal.GDT_UInt32,
        np.dtype("int32"): gdal.GDT_Int32,
        np.dtype("float32"): gdal.GDT_Float32,
        np.dtype("float64"): gdal.GDT_Float64,
    }
    return mapping.get(np.dtype(dtype), gdal.GDT_Float32)
