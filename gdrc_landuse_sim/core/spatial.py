"""Operasi raster dasar: jarak Euclidean, filter ketetanggaan, rasterisasi vektor, turunan DEM."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from osgeo import gdal, ogr, osr

from .harmonize import warp_to_grid
from .raster_io import RasterGrid
from .text import tx

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None

gdal.UseExceptions()
ogr.UseExceptions()

RASTER_EXT = {".tif", ".tiff", ".img", ".asc", ".vrt", ".jp2", ".adf"}


def is_raster_path(path: str) -> bool:
    return Path(str(path).split("|")[0]).suffix.lower() in RASTER_EXT


def euclidean_distance(mask: np.ndarray, pixel_w: float, pixel_h: float) -> np.ndarray:
    """Jarak (satuan peta) setiap sel ke sel True terdekat. Tanpa fitur -> tak hingga."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    if _ndi is not None:
        return _ndi.distance_transform_edt(~mask, sampling=(pixel_h, pixel_w)).astype(np.float32)
    drv = gdal.GetDriverByName("MEM")
    h, w = mask.shape
    src = drv.Create("", w, h, 1, gdal.GDT_Byte)
    src.SetGeoTransform((0, pixel_w, 0, 0, 0, -pixel_h))
    src.GetRasterBand(1).WriteArray(mask.astype(np.uint8))
    dst = drv.Create("", w, h, 1, gdal.GDT_Float32)
    gdal.ComputeProximity(src.GetRasterBand(1), dst.GetRasterBand(1), ["VALUES=1", "DISTUNITS=GEO"])
    return dst.GetRasterBand(1).ReadAsArray()


def neighbourhood_share(mask: np.ndarray, size: int = 5, shape: str = "moore") -> np.ndarray:
    """Proporsi sel True di jendela N x N (tanpa sel pusat), 0-1. Tepi peta dianggap kosong."""
    if size < 3 or size % 2 == 0:
        raise ValueError(tx("Ukuran filter harus ganjil dan >= 3.", "Filter size must be odd and >= 3."))
    m = mask.astype(np.float32)
    r = size // 2
    if shape == "vonneumann":
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        ker = (np.abs(yy) + np.abs(xx) <= r).astype(np.float32)
        ker[r, r] = 0
        if _ndi is not None:
            return _ndi.convolve(m, ker / ker.sum(), mode="constant")
        out = np.zeros_like(m)
        pad = np.pad(m, r)
        for dy, dx in zip(*np.nonzero(ker)):
            out += pad[dy:dy + m.shape[0], dx:dx + m.shape[1]]
        return out / ker.sum()
    pad = np.pad(m, ((r + 1, r), (r + 1, r)))
    cs = pad.cumsum(0, dtype=np.float64).cumsum(1)
    tot = cs[size:, size:] - cs[:-size, size:] - cs[size:, :-size] + cs[:-size, :-size]
    return ((tot - m) / (size * size - 1)).astype(np.float32)


def _padded(grid: RasterGrid, pad: int) -> RasterGrid:
    gt = list(grid.geotransform)
    gt[0] -= pad * gt[1]
    gt[3] -= pad * gt[5]
    return RasterGrid(tuple(gt), grid.crs_wkt, grid.width + 2 * pad, grid.height + 2 * pad)


def _open_vector(path: str):
    """Buka vektor; mendukung sufiks QGIS '|layername=...' dan '|subset=...'."""
    parts = str(path).split("|")
    layername, subset = None, None
    for p in parts[1:]:
        if p.lower().startswith("layername="):
            layername = p.split("=", 1)[1]
        elif p.lower().startswith("subset="):
            subset = p.split("=", 1)[1]
    ds = gdal.OpenEx(parts[0], gdal.OF_VECTOR)
    lyr = ds.GetLayerByName(layername) if layername else ds.GetLayer(0)
    if lyr is None:
        raise ValueError(tx(f"Layer vektor tidak ditemukan: {path}", f"Vector layer not found: {path}"))
    if subset:
        lyr.SetAttributeFilter(subset)
    return ds, lyr


def _to_grid_crs(ds, lyr, grid: RasterGrid):
    """Salin layer ke memori dalam CRS grid."""
    srs = lyr.GetSpatialRef()
    if srs is None and not grid.crs_wkt:
        return ds, lyr
    if srs is None:
        raise ValueError(tx(f"Layer {lyr.GetName()} tidak memiliki CRS.", f"Layer {lyr.GetName()} has no CRS."))
    dst = osr.SpatialReference()
    dst.ImportFromWkt(grid.crs_wkt)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = None if srs.IsSame(dst) else osr.CoordinateTransformation(srs, dst)
    mem = ogr.GetDriverByName("Memory").CreateDataSource("m")
    out = mem.CreateLayer("l", dst, ogr.wkbUnknown)
    defn = lyr.GetLayerDefn()
    for i in range(defn.GetFieldCount()):
        out.CreateField(defn.GetFieldDefn(i))
    out.CreateField(ogr.FieldDefn("_zid", ogr.OFTInteger))
    lyr.ResetReading()
    for f in lyr:
        g = f.GetGeometryRef()
        if g is None:
            continue
        g = g.Clone()
        if tr is not None:
            g.Transform(tr)
        nf = ogr.Feature(out.GetLayerDefn())
        nf.SetFrom(f)
        nf.SetGeometry(g)
        out.CreateFeature(nf)
    return mem, out


def rasterize_mask(path: str, grid: RasterGrid, pad: int = 0, all_touched: bool = True) -> np.ndarray:
    """Mask fitur (vektor apa pun, atau raster bernilai bukan nol) pada grid, dengan bantalan tepi."""
    g = _padded(grid, pad) if pad else grid
    if is_raster_path(path):
        arr = warp_array(path, g, categorical=True)
        return np.isfinite(arr) & (arr != 0)
    ds, lyr = _open_vector(path)
    _mem, l2 = _to_grid_crs(ds, lyr, g)
    out = gdal.GetDriverByName("MEM").Create("", g.width, g.height, 1, gdal.GDT_Byte)
    out.SetGeoTransform(g.geotransform)
    out.SetProjection(g.crs_wkt)
    gdal.RasterizeLayer(out, [1], l2, burn_values=[1], options=["ALL_TOUCHED=TRUE"] if all_touched else [])
    return out.GetRasterBand(1).ReadAsArray().astype(bool)


def warp_array(path: str, grid: RasterGrid, categorical: bool) -> np.ndarray:
    """Baca raster ke grid; NoData -> NaN (float32)."""
    p = str(path).split("|")[0]
    tmp = f"/vsimem/gdrc_warp_{abs(hash((p, grid.geotransform, grid.width, categorical)))}.tif"
    src = gdal.Open(p)
    band = src.GetRasterBand(1)
    nod = band.GetNoDataValue()
    src = None
    try:
        warp_to_grid(p, grid, tmp, categorical, dst_nodata=nod if nod is not None else None)
        ds = gdal.Open(tmp)
        b = ds.GetRasterBand(1)
        arr = b.ReadAsArray().astype(np.float32)
        ds = None
        if nod is not None:
            arr[arr == np.float32(nod)] = np.nan
        else:  # sel di luar cakupan raster sumber: warp mengisi 0, tandai lewat mask alpha
            arr = np.where(_coverage(p, grid), arr, np.nan)
        return arr
    finally:
        gdal.Unlink(tmp)


def _coverage(path: str, grid: RasterGrid) -> np.ndarray:
    ds = gdal.Warp("", path, options=gdal.WarpOptions(
        format="MEM", outputBounds=(grid.extent[0], grid.extent[1], grid.extent[2], grid.extent[3]),
        width=grid.width, height=grid.height, dstSRS=grid.crs_wkt, dstAlpha=True, resampleAlg="near"))
    return ds.GetRasterBand(ds.RasterCount).ReadAsArray() > 0


def distance_to_features(path: str, grid: RasterGrid) -> np.ndarray:
    """Jarak Euclidean ke fitur (m). Fitur di luar batas peta ikut diperhitungkan, sejauh apa pun letaknya."""
    pad = min(200, max(grid.width, grid.height) // 5)
    mask = rasterize_mask(path, grid, pad)
    u = grid.linear_unit_to_m
    d = euclidean_distance(mask, grid.pixel_width * u, grid.pixel_height * u)
    d = d[pad:pad + grid.height, pad:pad + grid.width] if pad else d
    ext = None if is_raster_path(path) else _vector_extent(path, grid)
    if ext is None:
        if not mask.any():
            raise ValueError(tx(f"Layer {Path(str(path).split('|')[0]).name} tidak berisi fitur.",
                                f"Layer {Path(str(path).split('|')[0]).name} contains no features."))
        return d
    g = _padded(grid, pad).extent
    if ext[0] >= g[0] and ext[1] >= g[1] and ext[2] <= g[2] and ext[3] <= g[3]:
        return d
    # jarak dari grid berbantalan hanya pasti sejauh jarak sel ke tepi bantalan; selebihnya periksa fitur yang lebih jauh
    r, c = np.arange(grid.height, dtype=np.float32), np.arange(grid.width, dtype=np.float32)
    edge = np.minimum((np.minimum(r, r[::-1]) + pad)[:, None] * grid.pixel_height * u, (np.minimum(c, c[::-1]) + pad)[None, :] * grid.pixel_width * u)
    unsure = d > edge
    if unsure.any():
        far = _far_distance(path, grid, ext, float(d.max()) / u)
        d[unsure] = np.minimum(d, far)[unsure]
    return d


def _vector_extent(path: str, grid: RasterGrid) -> Optional[tuple]:
    """(xmin, ymin, xmax, ymax) fitur dalam CRS grid, atau None bila layer kosong."""
    ds, lyr = _open_vector(path)
    _mem, l2 = _to_grid_crs(ds, lyr, grid)
    if l2.GetFeatureCount() == 0:
        return None
    e = l2.GetExtent()
    return e[0], e[2], e[1], e[3]


def _far_distance(path: str, grid: RasterGrid, ext: tuple, radius: float, cells: int = 3000) -> np.ndarray:
    """Jarak (m) ke fitur di sekitar peta memakai grid kasar. ``radius`` (satuan peta) membatasi area cari."""
    x0, y0, x1, y1 = grid.extent
    for _ in range(3):
        m = radius if np.isfinite(radius) else np.inf
        a, b = max(min(ext[0], x0), x0 - m), max(min(ext[1], y0), y0 - m)
        c, e = min(max(ext[2], x1), x1 + m), min(max(ext[3], y1), y1 + m)
        s = max((c - a) / cells, (e - b) / cells, grid.pixel_width)
        g = RasterGrid((a - 2 * s, s, 0.0, e + 2 * s, 0.0, -s), grid.crs_wkt, int(np.ceil((c - a) / s)) + 4, int(np.ceil((e - b) / s)) + 4)
        d = euclidean_distance(rasterize_mask(path, g), s, s)
        gt = grid.geotransform
        fx = (gt[0] + (np.arange(grid.width) + 0.5) * gt[1] - g.geotransform[0]) / s - 0.5
        fy = (g.geotransform[3] - (gt[3] + (np.arange(grid.height) + 0.5) * gt[5])) / s - 0.5
        i, j = np.floor(fy).astype(int), np.floor(fx).astype(int)
        wy, wx = (fy - i)[:, None].astype(np.float32), (fx - j)[None, :].astype(np.float32)
        out = ((1 - wy) * ((1 - wx) * d[np.ix_(i, j)] + wx * d[np.ix_(i, j + 1)])
               + wy * ((1 - wx) * d[np.ix_(i + 1, j)] + wx * d[np.ix_(i + 1, j + 1)]))
        need = float(out.max()) + 3 * s
        if np.isfinite(radius) or s <= grid.pixel_width:
            break
        radius = need            # putaran pertama tanpa batas: ulangi pada area yang lebih sempit agar lebih teliti
    return (out * grid.linear_unit_to_m).astype(np.float32)


def dem_derivative(path: str, grid: RasterGrid, kind: str) -> np.ndarray:
    """slope (derajat), aspect (derajat), roughness, atau hillshade dari DEM."""
    dem = warp_array(path, grid, categorical=False)
    h, w = dem.shape
    src = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Float32)
    src.SetGeoTransform(grid.geotransform)
    src.SetProjection(grid.crs_wkt)
    b = src.GetRasterBand(1)
    b.SetNoDataValue(-9999)
    b.WriteArray(np.where(np.isfinite(dem), dem, -9999))
    opts = dict(format="MEM", computeEdges=True)
    if kind == "slope":
        opts["slopeFormat"] = "degree"
    out = gdal.DEMProcessing("", src, kind, **opts)
    a = out.GetRasterBand(1).ReadAsArray().astype(np.float32)
    nd = out.GetRasterBand(1).GetNoDataValue()
    if nd is not None:
        a[a == np.float32(nd)] = 0.0 if kind == "aspect" else np.nan   # aspek pada lahan datar = 0
    a[~np.isfinite(dem)] = np.nan
    return a


def zone_values(path: str, field: Optional[str] = None, limit: int = 500) -> list[str]:
    """Nilai zona unik dari kolom vektor atau raster kategorik."""
    if is_raster_path(path):
        from .raster_io import unique_values
        return [str(v) for v in unique_values(str(path).split("|")[0])]
    ds, lyr = _open_vector(path)
    if not field:
        return ["1"]
    vals = set()
    for f in lyr:
        v = f.GetField(field)
        vals.add("" if v is None else str(v))
        if len(vals) > limit:
            raise ValueError(tx(f"Kolom {field} memiliki lebih dari {limit} nilai unik.", f"Field {field} has more than {limit} unique values."))
    return sorted(vals)


def vector_fields(path: str) -> list[str]:
    if is_raster_path(path):
        return []
    ds, lyr = _open_vector(path)
    d = lyr.GetLayerDefn()
    return [d.GetFieldDefn(i).GetName() for i in range(d.GetFieldCount())]


def zone_raster(path: str, field: Optional[str], grid: RasterGrid) -> tuple[np.ndarray, list[str]]:
    """Raster indeks zona (-1 = di luar zona) dan daftar nilainya."""
    if is_raster_path(path):
        arr = warp_array(path, grid, categorical=True)
        vals = zone_values(path)
        out = np.full(arr.shape, -1, dtype=np.int32)
        for i, v in enumerate(vals):
            out[arr == np.float32(float(v))] = i
        return out, vals
    ds, lyr = _open_vector(path)
    _mem, l2 = _to_grid_crs(ds, lyr, grid)
    vals = zone_values(path, field)
    lut = {v: i for i, v in enumerate(vals)}
    l2.ResetReading()
    for f in l2:
        v = f.GetField(field) if field else "1"
        f.SetField("_zid", lut["" if v is None else str(v)] + 1)
        l2.SetFeature(f)
    out = gdal.GetDriverByName("MEM").Create("", grid.width, grid.height, 1, gdal.GDT_Int32)
    out.SetGeoTransform(grid.geotransform)
    out.SetProjection(grid.crs_wkt)
    gdal.RasterizeLayer(out, [1], l2, options=["ATTRIBUTE=_zid"])
    return out.GetRasterBand(1).ReadAsArray() - 1, vals
