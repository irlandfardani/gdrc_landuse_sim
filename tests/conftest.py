import sys
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_raster(path, array, epsg=32748, origin=(700000.0, 9250000.0), res=30.0, nodata=None, gdal_type=gdal.GDT_Byte):
    drv = gdal.GetDriverByName("GTiff")
    h, w = array.shape
    ds = drv.Create(str(path), w, h, 1, gdal_type)
    ds.SetGeoTransform((origin[0], res, 0, origin[1], 0, -res))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ds.SetProjection(srs.ExportToWkt())
    b = ds.GetRasterBand(1)
    if nodata is not None:
        b.SetNoDataValue(nodata)
    b.WriteArray(array)
    ds = None
    return str(path)


def synthetic_series(seed=0, h=120, w=160):
    """Tiga peta (T0, T1, T2): 1=air, 2=hutan, 3=sawah, 4=terbangun. Kota tumbuh dari pusat."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy - h / 2, xx - w / 2)
    base = np.full((h, w), 3, np.uint8)
    base[xx < 25] = 2                       # hutan di barat
    base[(yy > h - 12)] = 1                 # laut di selatan
    maps = []
    for radius in (15, 25, 38):
        m = base.copy()
        urban = (dist + rng.normal(0, 3, (h, w))) < radius
        m[urban & (m != 1)] = 4
        maps.append(m)
    return maps


@pytest.fixture
def series(tmp_path):
    maps = synthetic_series()
    paths = {}
    for role, m in zip(("T0", "T1", "T2"), maps):
        m = m.copy()
        m[0:3, 0:3] = 255  # NoData kecil di pojok
        paths[role] = make_raster(tmp_path / f"{role}.tif", m, nodata=255)
    return paths, maps


def make_vector(path, geoms, epsg=32748, layer="data"):
    """GeoPackage dari [(wkt, {kolom: nilai teks})]."""
    from osgeo import ogr
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    lyr = ds.CreateLayer(layer, srs, ogr.wkbUnknown)
    fields = sorted({k for _, a in geoms for k in a})
    for f in fields:
        lyr.CreateField(ogr.FieldDefn(f, ogr.OFTString))
    for wkt, attrs in geoms:
        ft = ogr.Feature(lyr.GetLayerDefn())
        ft.SetGeometry(ogr.CreateGeometryFromWkt(wkt))
        for k, v in attrs.items():
            ft.SetField(k, v)
        lyr.CreateFeature(ft)
    ds = None
    return str(path)


def rect(x0, y0, x1, y1):
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


@pytest.fixture
def planning_layers(tmp_path):
    """Jalan, DEM, kawasan lindung, RTRW, dan KRB buatan untuk seri sintetis (160x120 sel, 30 m)."""
    ox, oy = 700000.0, 9250000.0
    W, H = 160 * 30, 120 * 30
    yy, xx = np.mgrid[0:120, 0:160]
    dem = (np.hypot(yy - 20, xx - 10) * 3).astype(np.float32)
    return {
        "roads": make_vector(tmp_path / "roads.gpkg", [(f"LINESTRING({ox} {oy - H / 2},{ox + W} {oy - H / 2})", {"kelas": "arteri"})]),
        "dem": make_raster(tmp_path / "dem.tif", dem, nodata=-9999, gdal_type=gdal.GDT_Float32),
        "protected": make_vector(tmp_path / "lindung.gpkg", [(rect(ox, oy - H, ox + 60 * 30, oy), {"nama": "Hutan Lindung"})]),
        "rtrw": make_vector(tmp_path / "rtrw.gpkg", [
            (rect(ox, oy - H, ox + 60 * 30, oy), {"zona": "Lindung"}),
            (rect(ox + 60 * 30, oy - H, ox + 110 * 30, oy), {"zona": "Permukiman"}),
            (rect(ox + 110 * 30, oy - H, ox + W, oy), {"zona": "Pertanian"})]),
        "krb": make_vector(tmp_path / "krb.gpkg", [(rect(ox + 70 * 30, oy - 40 * 30, ox + 90 * 30, oy), {"kelas": "KRB III"})]),
    }
