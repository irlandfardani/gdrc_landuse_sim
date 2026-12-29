"""Pengunduh data Google Earth Engine memakai proyek Google Cloud milik pengguna.

Data diambil per ubin dengan ``ee.data.computePixels`` langsung ke GeoTIFF lokal, tanpa Google Drive.
Pustaka ``earthengine-api`` hanya dimuat saat fitur ini dipakai.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from osgeo import gdal, osr

from .raster_io import RasterGrid, read_grid
from .text import tx

SCOPES = ["https://www.googleapis.com/auth/earthengine", "https://www.googleapis.com/auth/cloud-platform"]
SIGNIN_TIMEOUT = 300


@dataclass
class Dataset:
    key: str
    title: str
    asset: str
    group: str                    # lulc | driver
    categorical: bool
    first_year: Optional[int]     # None = tidak bergantung tahun
    last_year: Optional[int]
    legend: str = ""              # preset legenda
    driver_kind: str = "raster"
    func: str = "linear_inc"
    source: str = ""              # sitasi singkat
    note: str = ""


# Diverifikasi dengan katalog Earth Engine, Desember 2026
DATASETS = [
    Dataset("esri_lulc", "Esri Land Cover 10 m", "projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS", "lulc", True, 2017, 2025, "esri_lulc",  # pragma: allowlist secret (public dataset ID)
            source="Karra et al. (2021)"),
    Dataset("dynamic_world", "Dynamic World 10 m", "GOOGLE/DYNAMICWORLD/V1", "lulc", True, 2016, None, "dynamic_world", source="Brown et al. (2022)"),
    Dataset("worldcover", "ESA WorldCover 10 m", "ESA/WorldCover/v100 | v200", "lulc", True, 2020, 2021, "esa_worldcover", source="Zanaga et al. (2021, 2022)",
            note="v100 (2020) and v200 (2021) use different algorithms; do not read their difference as land change."),
    Dataset("open_buildings", "Open Buildings 2.5D Temporal (building presence)", "GOOGLE/Research/open-buildings-temporal/v1", "driver", False, 2016, 2023, source="Google Research Open Buildings"),  # pragma: allowlist secret (public dataset ID)
    Dataset("dem", "Copernicus DEM GLO-30", "COPERNICUS/DEM/GLO30_2024_1", "driver", False, None, None, driver_kind="slope", func="linear_dec", source="Copernicus DEM GLO-30 (ESA)"),
    Dataset("population", "WorldPop population 100 m (R2025A)", "WorldPop/GP/100m/R2025A/v1/pop", "driver", False, 2015, 2030, source="Bondarenko et al. (2025), WorldPop"),
    Dataset("viirs", "VIIRS night-time lights (annual)", "NOAA/VIIRS/DNB/ANNUAL_V22 | V21", "driver", False, 2013, None, source="Elvidge et al. (2021)"),
    Dataset("water", "JRC surface water occurrence", "JRC/GSW1_4/GlobalSurfaceWater", "driver", False, None, None, func="linear_dec", source="Pekel et al. (2016)"),
]
BY_KEY = {d.key: d for d in DATASETS}


def _ee():
    try:
        import ee
        return ee
    except Exception as exc:
        raise RuntimeError(tx(f"Pustaka earthengine-api belum dapat dimuat ({type(exc).__name__}: {exc}). Pasang lewat Bantuan > Tentang.",
                              f"The earthengine-api library cannot be loaded ({type(exc).__name__}: {exc}). Install it from Help > About.")) from exc


def connect(project: str) -> None:
    """Buka sesi Earth Engine. Melempar PermissionError bila perlu masuk (sign in)."""
    ee = _ee()
    if not project.strip():
        raise ValueError(tx("Isi ID proyek Google Cloud Anda.", "Enter your Google Cloud project ID."))
    try:
        ee.Initialize(project=project.strip())
        ee.Number(1).getInfo()
    except Exception as exc:
        msg = str(exc)
        if "uthenticate" in msg or "credentials" in msg.lower() or "invalid_grant" in msg:
            raise PermissionError(tx("Belum masuk ke Google. Klik 'Masuk ke Google'.", "Not signed in to Google. Click 'Sign in to Google'.")) from exc
        raise RuntimeError(tx(f"Earth Engine menolak proyek '{project}': {msg}", f"Earth Engine refused project '{project}': {msg}")) from exc


def sign_in() -> None:
    """Buka peramban untuk persetujuan Google. Kredensial disimpan pustaka ee, bukan plugin."""
    ee = _ee()
    try:
        from ee import oauth
        flow = oauth.Flow("localhost:0", SCOPES)
        flow.server.server.timeout = SIGNIN_TIMEOUT      # agar tidak menunggu selamanya bila peramban ditutup
        import webbrowser
        webbrowser.open_new(flow.auth_url)
        code = flow.server.fetch_code()
        store = oauth._obtain_and_write_token
    except (AttributeError, TypeError):                   # struktur internal pustaka berubah
        ee.Authenticate(auth_mode="localhost", scopes=SCOPES, force=True)
        return
    if not code:
        raise RuntimeError(tx("Persetujuan Google dibatalkan atau melewati batas 5 menit.", "Google sign-in was cancelled or took longer than 5 minutes."))
    store(code, flow.code_verifier, flow.scopes, flow.server.url)


def image_for(key: str, year: Optional[int], region):
    """Susun ee.Image satu band untuk dataset dan tahun; region = ee.Geometry."""
    ee = _ee()
    d = BY_KEY[key]
    a, b = (f"{year}-01-01", f"{year + 1}-01-01") if year else ("", "")

    def coll(asset, date=True):
        c = ee.ImageCollection(asset).filterBounds(region)
        c = c.filterDate(a, b) if date else c
        if c.size().getInfo() == 0:
            raise ValueError(tx(f"{d.title}: tidak ada data {year or ''} di wilayah ini.", f"{d.title}: no data {year or ''} in this area."))
        return c
    if key == "esri_lulc":
        return coll(d.asset).mosaic().remap([1, 2, 4, 5, 7, 8, 9, 10, 11], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    if key == "dynamic_world":
        return coll(d.asset).select("label").mode()
    if key == "worldcover":
        if year not in (2020, 2021):
            raise ValueError(tx("WorldCover hanya tersedia untuk 2020 dan 2021.", "WorldCover is available for 2020 and 2021 only."))
        return ee.ImageCollection("ESA/WorldCover/v100" if year == 2020 else "ESA/WorldCover/v200").first().select("Map")
    if key == "open_buildings":
        return coll(d.asset).select("building_presence").mosaic().resample("bilinear")
    if key == "dem":
        c = coll(d.asset, date=False).select("DEM")
        return c.mosaic().setDefaultProjection(c.first().projection()).resample("bilinear")
    if key == "population":
        c = ee.ImageCollection(d.asset).filterBounds(region).filter(ee.Filter.eq("year", year))
        if c.size().getInfo() == 0:
            raise ValueError(tx(f"WorldPop {year} tidak tersedia di wilayah ini.", f"WorldPop {year} is not available in this area."))
        return c.select("population").mosaic()
    if key == "viirs":
        for asset in ("NOAA/VIIRS/DNB/ANNUAL_V22", "NOAA/VIIRS/DNB/ANNUAL_V21"):
            c = ee.ImageCollection(asset).filterDate(a, b)
            if c.size().getInfo():
                return c.first().select("average_masked").resample("bilinear")
        raise ValueError(tx(f"VIIRS tahunan belum tersedia untuk {year}.", f"Annual VIIRS is not available for {year}."))
    if key == "water":
        return ee.Image(d.asset).select("occurrence").unmask(0)
    raise KeyError(key)


def grid_for_bbox(bbox: tuple[float, float, float, float], epsg: int, res: float) -> RasterGrid:
    """Grid sejajar kelipatan resolusi yang menutup bbox (lon/lat) pada CRS metrik."""
    src, dst = osr.SpatialReference(), osr.SpatialReference()
    src.ImportFromEPSG(4326)
    dst.ImportFromEPSG(int(epsg))
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    x0, y0, x1, y1 = osr.CoordinateTransformation(src, dst).TransformBounds(*bbox, 21)
    x0, y0 = np.floor(x0 / res) * res, np.floor(y0 / res) * res
    x1, y1 = np.ceil(x1 / res) * res, np.ceil(y1 / res) * res
    return RasterGrid((float(x0), float(res), 0.0, float(y1), 0.0, -float(res)), dst.ExportToWkt(), int(round((x1 - x0) / res)), int(round((y1 - y0) / res)))


def _split(x: int, y: int, w: int, h: int) -> list[tuple[int, int, int, int]]:
    a, b = (w // 2 if w > 64 else w), (h // 2 if h > 64 else h)      # ubin tipis dibelah memanjang saja
    return [t for t in ((x, y, a, b), (x + a, y, w - a, b), (x, y + b, a, h - b), (x + a, y + b, w - a, h - b)) if t[2] > 0 and t[3] > 0]


def download(key: str, year: Optional[int], aoi: dict, grid: RasterGrid, out_path: str, clip: bool = True,
             progress: Optional[Callable[[float, str], None]] = None, cancel: Callable[[], bool] = lambda: False,
             workers: int = 4) -> str:
    """Unduh satu dataset ke GeoTIFF pada ``grid``. ``aoi``: geometri GeoJSON lon/lat."""
    ee = _ee()
    d = BY_KEY[key]
    say = progress or (lambda f, m: None)
    region = ee.Geometry(aoi)
    img = image_for(key, year, region)
    if clip:
        img = img.clip(region)
    nod = 255 if d.categorical else -9999.0
    img = img.unmask(nod, False)
    img = img.toByte() if d.categorical else img.toFloat()
    srs = grid.srs
    code = srs.GetAuthorityCode(None)
    if not code:
        raise ValueError(tx("CRS keluaran harus memiliki kode EPSG.", "The output CRS must have an EPSG code."))
    side = 2048 if d.categorical else 1024
    jobs = [(x, y, min(side, grid.width - x), min(side, grid.height - y)) for y in range(0, grid.height, side) for x in range(0, grid.width, side)]
    gt = grid.geotransform

    def fetch(t, depth=0):
        x, y, w, h = t
        req = {"expression": img, "fileFormat": "GEO_TIFF",
               "grid": {"dimensions": {"width": w, "height": h}, "crsCode": f"EPSG:{code}",
                        "affineTransform": {"scaleX": gt[1], "shearX": 0, "translateX": gt[0] + x * gt[1],
                                            "shearY": 0, "scaleY": gt[5], "translateY": gt[3] + y * gt[5]}}}
        for attempt in range(5):
            if cancel():
                return []
            try:
                return [(t, ee.data.computePixels(req))]
            except Exception as exc:
                msg = str(exc).lower()
                if ("memory" in msg or "too large" in msg or "timed out" in msg or "deadline" in msg) and max(w, h) > 64 and depth < 4:
                    return [r for s in _split(*t) for r in fetch(s, depth + 1)]
                if attempt < 4 and ("too many" in msg or "429" in msg or "quota" in msg or "unavailable" in msg or "internal" in msg or "503" in msg):
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"{d.title}: {exc}") from exc
        return []

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.tif")
    gtype = gdal.GDT_Byte if d.categorical else gdal.GDT_Float32
    ds = gdal.GetDriverByName("GTiff").Create(str(tmp), grid.width, grid.height, 1, gtype, options=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"])
    ds.SetGeoTransform(gt)
    ds.SetProjection(grid.crs_wkt)
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(nod)
    band.SetDescription(f"{d.title} {year or ''}".strip())
    done = 0
    try:
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(fetch, j) for j in jobs]
            try:
                for f in as_completed(futs):
                    for (x, y, w, h), raw in f.result():
                        band.WriteArray(_decode(raw, w, h, gtype), x, y)
                    done += 1
                    say(done / len(jobs), tx(f"{d.title} {year or ''}: ubin {done}/{len(jobs)}", f"{d.title} {year or ''}: tile {done}/{len(jobs)}"))
                    if cancel():
                        break
            finally:
                for f in futs:
                    f.cancel()
        band.FlushCache()
    finally:
        band = ds = None
    if cancel():
        tmp.unlink(missing_ok=True)
        return ""
    tmp.replace(out)
    return str(out)


def _decode(raw: bytes, w: int, h: int, gtype: int) -> np.ndarray:
    name = f"/vsimem/gdrc_tile_{id(raw)}.tif"
    gdal.FileFromMemBuffer(name, raw)
    try:
        t = gdal.Open(name)
        a = t.GetRasterBand(1).ReadAsArray()
        t = None
    finally:
        gdal.Unlink(name)
    if a.shape != (h, w):
        raise RuntimeError(f"tile size {a.shape} != {(h, w)}")
    return a.astype(np.uint8 if gtype == gdal.GDT_Byte else np.float32)


def grid_from_reference(path: str) -> RasterGrid:
    return read_grid(path)


def estimate(grid: RasterGrid, dataset: Dataset) -> tuple[int, float]:
    """(jumlah ubin, ukuran tak terkompresi MB)."""
    side = 2048 if dataset.categorical else 1024
    n = int(np.ceil(grid.width / side) * np.ceil(grid.height / side))
    return n, grid.width * grid.height * (1 if dataset.categorical else 4) / 1e6
