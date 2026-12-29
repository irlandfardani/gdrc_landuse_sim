"""Pengunduh OpenStreetMap lewat Overpass API ke GeoPackage (EPSG:4326).

Semua lapisan diambil dalam satu permintaan, dengan User-Agent yang jelas, sesuai kebijakan Overpass.
Bila server menjawab 429/406, plugin berhenti dan meminta pengguna menunggu; tidak mencoba ulang sendiri.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Callable, Optional, Sequence

from osgeo import gdal, ogr, osr

from . import http_client
from .raster_io import RasterGrid, bbox_coverage
from .text import tx

ENDPOINT = "https://overpass-api.de/api/interpreter"
BBOX_KEY = "GDRC_BBOX"    # metadata layer: area yang diminta ke Overpass (lon/lat)
MAX_DEG2 = 6.0            # ~270 km x 270 km; lebih dari ini Overpass publik sering menolak

# kunci: (judul id, judul en, filter Overpass, jenis geometri keluaran)
LAYERS = {
    "roads": ("Jalan utama", "Main roads", ['way["highway"~"^(motorway|trunk|primary|secondary|tertiary)(_link)?$"]'], "line"),
    "roads_arterial": ("Jalan arteri dan tol", "Motorways and arterials", ['way["highway"~"^(motorway|trunk|primary)(_link)?$"]'], "line"),
    "railways": ("Rel kereta", "Railways", ['way["railway"~"^(rail|light_rail|subway|narrow_gauge)$"]'], "line"),
    "rivers": ("Sungai", "Rivers", ['way["waterway"~"^(river|canal)$"]'], "line"),
    "airports": ("Bandara", "Airports", ['nwr["aeroway"="aerodrome"]'], "point"),
    "stations": ("Stasiun dan terminal", "Rail and bus stations", ['nwr["railway"="station"]', 'nwr["amenity"="bus_station"]'], "point"),
    "towns": ("Pusat kota", "City and town centres", ['node["place"~"^(city|town)$"]'], "point"),
    "facilities": ("Fasilitas umum", "Public facilities", ['nwr["amenity"~"^(school|university|college|hospital|marketplace|townhall)$"]'], "point"),
}


def layer_title(key: str) -> str:
    return tx(LAYERS[key][0], LAYERS[key][1])


def build_query(keys: Sequence[str], bbox: tuple[float, float, float, float], timeout: int = 180) -> str:
    """bbox = (min lon, min lat, max lon, max lat)."""
    b = f"({bbox[1]:.6f},{bbox[0]:.6f},{bbox[3]:.6f},{bbox[2]:.6f})"
    lines = "".join(f"{q}{b};" for k in keys if LAYERS[k][3] == "line" for q in LAYERS[k][2])
    pts = "".join(f"{q}{b};" for k in keys if LAYERS[k][3] == "point" for q in LAYERS[k][2])
    out = f"[out:json][timeout:{timeout}];"
    if lines:
        out += f"({lines});out geom;"
    if pts:
        out += f"({pts});out center;"
    return out


def _match(key: str, el: dict) -> bool:
    t = el.get("tags", {})
    hw = t.get("highway", "").replace("_link", "")
    return {
        "roads": hw in ("motorway", "trunk", "primary", "secondary", "tertiary"),
        "roads_arterial": hw in ("motorway", "trunk", "primary"),
        "railways": t.get("railway") in ("rail", "light_rail", "subway", "narrow_gauge"),
        "rivers": t.get("waterway") in ("river", "canal"),
        "airports": t.get("aeroway") == "aerodrome",
        "stations": t.get("railway") == "station" or t.get("amenity") == "bus_station",
        "towns": t.get("place") in ("city", "town"),
        "facilities": t.get("amenity") in ("school", "university", "college", "hospital", "marketplace", "townhall"),
    }[key]


def file_key(path: str) -> Optional[str]:
    """Kunci lapisan bila ``path`` adalah berkas unduhan plugin (osm_roads.gpkg, osm_roads_2.gpkg), selain itu None."""
    m = re.fullmatch(r"osm_([a-z_]+?)(?:_\d+)?\.gpkg", Path(str(path).split("|")[0].replace("\\", "/")).name)
    return m.group(1) if m and m.group(1) in LAYERS else None


def _free_path(folder: Path, stem: str) -> Path:
    """Path tujuan yang bisa ditulis. Di Windows, berkas yang sedang dibuka QGIS tidak dapat dihapus,
    jadi unduhan ulang ditulis ke nama bernomor (osm_roads_2.gpkg)."""
    for i in range(1, 100):
        p = folder / (f"{stem}.gpkg" if i == 1 else f"{stem}_{i}.gpkg")
        try:
            for q in (p, Path(f"{p}-wal"), Path(f"{p}-shm")):
                if q.exists():
                    q.unlink()
            return p
        except OSError:
            continue
    raise RuntimeError(tx(f"Berkas di {folder} sedang dipakai. Tutup layer OSM lama lalu coba lagi.", f"The files in {folder} are in use. Remove the old OSM layers and try again."))


def check_coverage(path: str, grid: RasterGrid) -> Optional[str]:
    """Pastikan data OSM unduhan plugin memang diambil untuk wilayah peta yang dimodelkan.

    Data dari wilayah lain tidak boleh lolos: jarak ke fiturnya tetap dapat dihitung, tetapi salah.
    Mengembalikan peringatan, atau None. Berkas lain (bukan unduhan plugin) tidak diperiksa.
    """
    p = str(path).split("|")[0]
    target = grid.lonlat_bounds() if file_key(p) else None
    if target is None:
        return None
    ds = gdal.OpenEx(p, gdal.OF_VECTOR)
    lyr = ds.GetLayer(0)
    text = lyr.GetMetadataItem(BBOX_KEY)
    if text:
        share = bbox_coverage([float(v) for v in text.split(",")], target)
        if share >= 0.95:
            return None
    else:                        # unduhan v0.7.0 belum mencatat areanya: diperkirakan dari sebaran fitur
        e = lyr.GetExtent() if lyr.GetFeatureCount() else (0, 0, 0, 0)
        share = bbox_coverage((e[0], e[2], e[1], e[3]), target)
        if share >= 0.10:
            return tx(f"Area unduhan {Path(p).name} tidak tercatat. Unduh ulang dari OpenStreetMap agar cakupannya pasti.",
                      f"The download area of {Path(p).name} is not recorded. Download it from OpenStreetMap again to make sure it covers the map.")
    raise ValueError(tx(f"Data OSM {Path(p).name} diunduh untuk wilayah lain: hanya menutupi sekitar {100 * share:.0f}% peta tutupan lahan. "
                        "Buka Tab 2, klik 'Unduh dari OSM / GEE', lalu unduh ulang lapisan itu. Area unduhan otomatis mengikuti peta di Tab 1.",
                        f"The OSM data {Path(p).name} was downloaded for a different area: it covers only about {100 * share:.0f}% of the land cover map. "
                        "Open Tab 2, click 'Download from OSM / GEE' and download the layer again. The download area now follows the map on Tab 1."))


def write_gpkg(data: dict, keys: Sequence[str], out_dir: str, bbox: Optional[Sequence[float]] = None) -> dict[str, tuple[str, int]]:
    """Tulis satu GeoPackage per lapisan. Mengembalikan {kunci: (path, jumlah fitur)}.

    ``bbox``: area yang diminta, dicatat di metadata layer untuk ``check_coverage``.
    """
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    drv = ogr.GetDriverByName("GPKG")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = {}
    for k in keys:
        line = LAYERS[k][3] == "line"
        p = _free_path(Path(out_dir), f"osm_{k}")
        ds = drv.CreateDataSource(str(p))
        lyr = ds.CreateLayer(f"osm_{k}", srs, ogr.wkbLineString if line else ogr.wkbPoint)
        for f in ("osm_id", "kind", "name"):
            lyr.CreateField(ogr.FieldDefn(f, ogr.OFTString))
        if bbox is not None:
            lyr.SetMetadataItem(BBOX_KEY, ",".join(f"{v:.6f}" for v in bbox))
        n = 0
        lyr.StartTransaction()
        for el in data.get("elements", []):
            if not _match(k, el):
                continue
            t = el.get("tags", {})
            if line:
                pts = [q for q in el.get("geometry") or [] if q]
                if el.get("type") != "way" or len(pts) < 2:
                    continue
                g = ogr.Geometry(ogr.wkbLineString)
                for q in pts:
                    g.AddPoint_2D(q["lon"], q["lat"])
            else:
                c = el if "lat" in el else el.get("center")
                if not c:
                    continue
                g = ogr.Geometry(ogr.wkbPoint)
                g.AddPoint_2D(c["lon"], c["lat"])
            ft = ogr.Feature(lyr.GetLayerDefn())
            ft.SetGeometry(g)
            ft.SetField("osm_id", f"{el.get('type')}/{el.get('id')}")
            ft.SetField("kind", next((t[x] for x in ("highway", "railway", "waterway", "aeroway", "place", "amenity") if x in t), ""))
            ft.SetField("name", t.get("name", ""))
            lyr.CreateFeature(ft)
            n += 1
        lyr.CommitTransaction()
        ds = None
        out[k] = (str(p), n)
    return out


def download(keys: Sequence[str], bbox: tuple[float, float, float, float], out_dir: str, endpoint: str = ENDPOINT,
             buffer: float = 0.1, progress: Optional[Callable[[float, str], None]] = None) -> dict[str, tuple[str, int]]:
    """Unduh lapisan pada bbox yang diperluas (agar fitur di luar batas tetap memengaruhi jarak)."""
    say = progress or (lambda f, m: None)
    dx, dy = (bbox[2] - bbox[0]) * buffer, (bbox[3] - bbox[1]) * buffer
    bb = (bbox[0] - dx, bbox[1] - dy, bbox[2] + dx, bbox[3] + dy)
    if (bb[2] - bb[0]) * (bb[3] - bb[1]) > MAX_DEG2:
        raise ValueError(tx("Wilayah terlalu luas untuk Overpass publik. Perkecil AOI atau pakai unduhan Geofabrik.",
                            "The area is too large for the public Overpass server. Use a smaller AOI or a Geofabrik extract."))
    say(0.1, tx("Meminta data OpenStreetMap", "Requesting OpenStreetMap data"))
    body = urllib.parse.urlencode({"data": build_query(keys, bb)}).encode()
    try:
        raw = http_client.request(endpoint, body, {"Accept": "application/json, */*", "Content-Type": "application/x-www-form-urlencoded"}, 240)
    except http_client.HttpError as exc:
        if exc.status in (406, 429, 504):
            raise RuntimeError(tx(f"Server Overpass sedang menolak permintaan (HTTP {exc.status}). Tunggu setidaknya 30 detik sebelum mencoba lagi, atau perkecil wilayah.",
                                  f"The Overpass server is refusing requests (HTTP {exc.status}). Wait at least 30 seconds before trying again, or use a smaller area.")) from exc
        raise RuntimeError(tx(f"Gagal menghubungi Overpass: {exc}", f"Could not reach Overpass: {exc}")) from exc
    data = json.loads(raw)
    if data.get("remark") and not data.get("elements"):
        raise RuntimeError(f"Overpass: {data['remark']}")
    say(0.8, tx("Menulis GeoPackage", "Writing GeoPackages"))
    return write_gpkg(data, keys, out_dir, bb)
