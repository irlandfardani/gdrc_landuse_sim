"""Tes v0.6-v0.7: OSM, GEE (server tiruan), AI, pemeriksa angka, laporan."""
import json
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, ogr

from gdrc_landuse_sim.core import ai, gee, http_client, osm, report, simulation
from gdrc_landuse_sim.core.scenarios import example_values, preset
from test_simulation import project  # noqa: F401  (fixture)

FAKE_OSM = {"elements": [
    {"type": "way", "id": 1, "tags": {"highway": "primary", "name": "Jl. A"}, "geometry": [{"lat": -6.9, "lon": 107.6}, {"lat": -6.91, "lon": 107.61}]},
    {"type": "way", "id": 2, "tags": {"highway": "tertiary"}, "geometry": [{"lat": -6.9, "lon": 107.6}, {"lat": -6.92, "lon": 107.6}]},
    {"type": "way", "id": 3, "tags": {"waterway": "river"}, "geometry": [{"lat": -6.9, "lon": 107.6}, None, {"lat": -6.92, "lon": 107.6}]},
    {"type": "node", "id": 4, "lat": -6.9, "lon": 107.6, "tags": {"place": "city", "name": "Bandung"}},
    {"type": "relation", "id": 5, "center": {"lat": -6.9, "lon": 107.58}, "tags": {"aeroway": "aerodrome"}}]}


def test_osm_single_request_and_layers(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(http_client, "request", lambda url, data=None, headers=None, timeout=0: calls.append(data) or json.dumps(FAKE_OSM).encode())
    out = osm.download(["roads", "roads_arterial", "rivers", "towns", "airports"], (107.5, -7.0, 107.7, -6.8), str(tmp_path))
    assert len(calls) == 1
    assert {k: v[1] for k, v in out.items()} == {"roads": 2, "roads_arterial": 1, "rivers": 1, "towns": 1, "airports": 1}
    ds = ogr.Open(out["roads"][0])
    assert ds.GetLayer(0).GetGeomType() == ogr.wkbLineString and ds.GetLayer(0).GetFeature(1).GetField("name") == "Jl. A"


def test_osm_refusal_is_not_retried(monkeypatch, tmp_path):
    n = []

    def refuse(*a, **k):
        n.append(1)
        raise http_client.HttpError(429, "busy")
    monkeypatch.setattr(http_client, "request", refuse)
    with pytest.raises(RuntimeError, match="30 seconds"):
        osm.download(["roads"], (107.5, -7.0, 107.7, -6.8), str(tmp_path))
    assert len(n) == 1
    with pytest.raises(ValueError):
        osm.download(["roads"], (100, -8, 110, 0), str(tmp_path))


def _grid(lon, lat, km=6, res=30):
    """Grid UTM 48S berpusat di (lon, lat)."""
    return gee.grid_for_bbox((lon - km / 222, lat - km / 222, lon + km / 222, lat + km / 222), 32748, res)


def test_osm_from_another_area_is_rejected(monkeypatch, tmp_path):
    """Kasus Jatisrono: OSM diunduh untuk wilayah tetangga; jalan dulu lolos dengan jarak keliru, fasilitas gagal tanpa petunjuk."""
    from gdrc_landuse_sim.core.drivers import DriverSpec, DriverStack
    monkeypatch.setattr(http_client, "request", lambda *a, **k: json.dumps(FAKE_OSM).encode())
    p = osm.download(["roads"], (107.5, -7.0, 107.7, -6.8), str(tmp_path))["roads"][0]
    near, far = _grid(107.6, -6.9), _grid(107.78, -6.9)
    assert osm.check_coverage(p, near) is None
    with pytest.raises(ValueError, match="different area"):
        DriverStack([DriverSpec("r", "distance", p)], far, np.ones((far.height, far.width), bool), [1])
    # unduhan v0.7.0 tanpa catatan area: dinilai dari sebaran fitur
    old = osm.write_gpkg(FAKE_OSM, ["roads"], str(tmp_path / "old"))["roads"][0]
    with pytest.raises(ValueError, match="different area"):
        osm.check_coverage(old, far)
    assert "not recorded" in osm.check_coverage(old, _grid(107.605, -6.91, 2, 10))
    # berkas milik pengguna sendiri tidak diperiksa
    own = tmp_path / "jalan.gpkg"
    own.write_bytes(Path(p).read_bytes())
    assert osm.check_coverage(str(own), far) is None


def test_osm_download_when_file_is_open_in_qgis(monkeypatch, tmp_path):
    """Windows menolak menghapus GeoPackage yang sedang dibuka QGIS."""
    monkeypatch.setattr(http_client, "request", lambda *a, **k: json.dumps(FAKE_OSM).encode())
    args = (["roads"], (107.5, -7.0, 107.7, -6.8), str(tmp_path))
    first = osm.download(*args)["roads"][0]
    assert osm.download(*args)["roads"][0] == first
    unlink = Path.unlink

    def locked(self, *a, **k):
        if self.name == "osm_roads.gpkg":
            raise PermissionError(13, "in use")
        return unlink(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", locked)
    p, n = osm.download(*args)["roads"]
    assert Path(p).name == "osm_roads_2.gpkg" and n == 2 and osm.file_key(p) == "roads"
    assert osm.file_key(r"D:\out\downloads\osm_roads_arterial.gpkg|layername=x") == "roads_arterial"
    assert osm.file_key("jalan.gpkg") is None and osm.file_key("osm_lain.gpkg") is None


def test_distance_to_features_beyond_the_map(tmp_path):
    """Fitur di luar bantalan tetap dihitung, dan hasilnya sama dengan jarak eksak."""
    from conftest import make_vector
    from gdrc_landuse_sim.core.raster_io import RasterGrid
    from gdrc_landuse_sim.core.spatial import distance_to_features
    from osgeo import osr
    s = osr.SpatialReference()
    s.ImportFromEPSG(32748)
    g = RasterGrid((700000.0, 10.0, 0, 9250000.0, 0, -10.0), s.ExportToWkt(), 300, 200)
    X, Y = np.meshgrid(700005 + 10 * np.arange(300), 9249995 - 10 * np.arange(200))

    def exact(*pts):
        return np.min([np.hypot(X - x, Y - y) for x, y in pts], axis=0)
    far = make_vector(tmp_path / "far.gpkg", [("POINT(712000 9241000)", {})])
    assert np.abs(distance_to_features(far, g) - exact((712000, 9241000))).max() < 15
    # satu titik di dalam bantalan, satu lagi di luarnya tetapi lebih dekat untuk sebagian sel
    mix = make_vector(tmp_path / "mix.gpkg", [("POINT(699500 9250400)", {}), ("POINT(704000 9247500)", {}), ("POINT(900000 9100000)", {})])
    assert np.abs(distance_to_features(mix, g) - exact((699500, 9250400), (704000, 9247500))).max() < 15
    with pytest.raises(ValueError, match="no features"):
        distance_to_features(make_vector(tmp_path / "empty.gpkg", []), g)


class FakeImage:
    def __getattr__(self, _):
        return lambda *a, **k: self


def _tile(req):
    g = req["grid"]
    w, h, t = g["dimensions"]["width"], g["dimensions"]["height"], g["affineTransform"]
    ds = gdal.GetDriverByName("GTiff").Create("/vsimem/fake.tif", w, h, 1, gdal.GDT_Byte)
    col0 = round((t["translateX"] - 700000) / t["scaleX"])
    row0 = round((t["translateY"] - 9250000) / t["scaleY"])
    yy, xx = np.mgrid[row0:row0 + h, col0:col0 + w]
    ds.GetRasterBand(1).WriteArray(((yy // 7 + xx // 5) % 9 + 1).astype(np.uint8))
    ds = None
    f = gdal.VSIFOpenL("/vsimem/fake.tif", "rb")
    gdal.VSIFSeekL(f, 0, 2)
    n = gdal.VSIFTellL(f)
    gdal.VSIFSeekL(f, 0, 0)
    b = gdal.VSIFReadL(1, n, f)
    gdal.VSIFCloseL(f)
    return bytes(b)


def test_gee_tiles_are_assembled_and_split_on_memory_error(monkeypatch, tmp_path):
    from osgeo import osr
    from gdrc_landuse_sim.core.raster_io import RasterGrid, read_raster
    s = osr.SpatialReference()
    s.ImportFromEPSG(32748)
    grid = RasterGrid((700000.0, 10.0, 0, 9250000.0, 0, -10.0), s.ExportToWkt(), 2500, 2100)
    log = []

    class FakeData:
        @staticmethod
        def computePixels(req):
            w = req["grid"]["dimensions"]["width"]
            log.append(w)
            if w == 2048:
                raise RuntimeError("User memory limit exceeded.")
            return _tile(req)

    class FakeEE:
        data = FakeData
        Geometry = staticmethod(lambda g: g)
    monkeypatch.setattr(gee, "_ee", lambda: FakeEE)
    monkeypatch.setattr(gee, "image_for", lambda *a: FakeImage())
    p = gee.download("esri_lulc", 2020, {"type": "Polygon"}, grid, str(tmp_path / "x.tif"), workers=1)
    a = read_raster(p).array
    yy, xx = np.mgrid[0:2100, 0:2500]
    assert (a == (yy // 7 + xx // 5) % 9 + 1).all() and log.count(2048) == 2 and 1024 in log


def test_gee_grid_is_aligned():
    g = gee.grid_for_bbox((107.5, -7.0, 107.7, -6.8), 32748, 10)
    assert g.geotransform[0] % 10 == 0 and g.geotransform[3] % 10 == 0
    assert 21000 < g.width * 10 < 23500 and 21000 < g.height * 10 < 23500


@pytest.mark.parametrize("prov,resp", [
    ("anthropic", {"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "halo"}]}),
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "pikir", "thought": True}, {"text": "halo"}]}}]}),
    ("openai", {"output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": "halo"}]}]})])
def test_ai_request_shapes(monkeypatch, prov, resp):
    seen = {}

    def fake(url, data=None, headers=None, timeout=0):
        seen.update(url=url, body=json.loads(data), headers=headers)
        return json.dumps(resp).encode()
    monkeypatch.setattr(ai, "request", fake)
    assert ai.complete(prov, "m-1", "RAHASIA", "sys", "usr") == "halo"
    assert "RAHASIA" not in seen["url"] and "temperature" not in json.dumps(seen["body"])
    assert any("RAHASIA" in v for v in seen["headers"].values())


def test_number_checker():
    data = {"a": 1234.56, "fom": 0.183, "y": [2020, 2030], "neg": -45.7}
    assert ai.check_numbers("Luasnya 1.234,6 ha, FoM 18,3% pada 2020-2030, turun 45,7 ha dalam 3 kelas.", data) == []
    assert ai.check_numbers("Area 1,234.6 ha; FoM 0.18; change -45.7 ha; 18.3 percent.", data) == []
    bad = ai.check_numbers("Penduduk 2.500.000 jiwa, FoM 21%, luas 1.300 ha.", data)
    assert [b["number"] for b in bad] == ["2.500.000", "21%", "1.300"]


def test_ai_sections_parse():
    assert ai.parse_sections('```json\n{"results": "a\n\nb", "implications": "c"}\n```') == {"results": "a\n\nb", "implications": "c"}
    assert ai.parse_sections("teks biasa")["results"] == "teks biasa"
    # JSON terpotong batas panjang: bagian yang sempat ditulis tetap dipakai
    assert ai.parse_sections('{"results": "a\\n\\nb \\"x\\"", "implications": "ter') == {"results": 'a\n\nb "x"', "implications": "ter"}


def test_author_instructions_and_their_numbers():
    base = ai.build_prompt({"a": 1}, "id")
    assert base == ai.build_prompt({"a": 1}, "id", "  \n") and "author_instructions" not in "".join(base)
    system, user = ai.build_prompt({"a": 1}, "id", "Bahas sawah")
    assert system.startswith(base[0]) and "Rules 1 to 4 always hold" in system and user.endswith(base[1]) and "Bahas sawah" in user
    issues = [{"number": n} for n in ("2023", "1.234,5", "77%")]
    bad, own = ai.split_author_numbers(issues, "Perda 2 tahun 2023 dan 1.234,5 jiwa")
    assert [i["number"] for i in bad] == ["77%"] and len(own) == 2


def test_conversion_matrix_in_the_report(project):  # noqa: F811
    """0/1 pada laporan; hasil simulasi v0.9 dengan peluang isian tetap dilaporkan apa adanya."""
    cfg, _, res = project
    cfg.lang = "id"
    ana = json.loads((Path(res.run_dir) / "summary.json").read_text())
    md = Path(report.write_report(cfg, ana, None, None)["md"]).read_text(encoding="utf-8")
    assert "Matriks konversi (0 = dilarang, 1 = boleh)" in md and "| Terbangun | 0 | 0 | 0 | 1 |" in md
    d = report.Doc()
    old = {"conversion": {"P": ana["periods"][-1]["P"], "edits": [{"from": 3, "to": 4, "p_hist": .1, "p": .3}]}}
    report._conversion(d, cfg, ana, old)
    assert len([b for b in d.blocks if b["t"] == "table"]) == 1 and d.blocks[-1]["rows"][2][4].endswith("*")


@pytest.mark.parametrize("lang", ["id", "en"])
def test_full_report(project, lang):  # noqa: F811
    docx = pytest.importorskip("docx")
    cfg, lg, res = project
    cfg.lang = lang
    cfg.potential = "ml"
    cfg.ml = {"algorithm": "rf", "engine": "builtin", "trees": 15, "samples": 3000}
    cfg.monte_carlo = {"runs": 2, "alpha": .5}
    cfg.standalone_ml = True
    cfg.scenarios = [preset("bau").to_dict(), example_values(preset("optimistic"), 4, [3], [2]).to_dict()]
    cfg.report = {"title": "", "region": "Kota Uji", "author": "Penulis Uji", "institution": "GDRC", "lulc_source": "Esri Land Cover"}
    cal = simulation.run_calibration(cfg, res, lg)
    sim = simulation.run_simulation(cfg, res, lg)
    ana = json.loads((Path(res.run_dir) / "summary.json").read_text())
    cal, sim = simulation.load_summary(cal["run_dir"]), simulation.load_summary(sim["run_dir"])
    pay = report.ai_payload(cfg, ana, cal, sim)
    s = json.dumps(pay)
    assert "/tmp" not in s and len(s) < 20000
    nar = {"model": "uji", "sections": {"results": "Paragraf satu.\n\nLuas 987.654 ha.", "implications": "Implikasi."}, "issues": [{"section": "results", "number": "987.654", "context": "Luas 987.654 ha"}]}
    out = report.write_report(cfg, ana, cal, sim, nar, None, "0.7.0")
    md = Path(out["md"]).read_text(encoding="utf-8")
    assert "nan" not in md.lower().replace("keuangan", "").replace("dominan", "").split() and "None" not in md
    for part in ("## A.", "## B.", "## C.", "## D.", "Pontius", "Karra", "Breiman", "987.654"):
        assert part in md
    doc = docx.Document(out["docx"])
    assert len(doc.tables) > 8 and len(doc.inline_shapes) > 8
    assert "Eastman, J. R. (2009)" not in md          # MCE tidak dipakai, jadi tidak disitir


def test_report_without_calibration_or_simulation(project):  # noqa: F811
    cfg, _, res = project
    ana = json.loads((Path(res.run_dir) / "summary.json").read_text())
    md = Path(report.write_report(cfg, ana, None, None)["md"]).read_text(encoding="utf-8")
    assert "has not been validated" in md and "simulation has not been run" in md


def test_only_https_addresses_are_opened(tmp_path):
    secret = tmp_path / "x.txt"
    secret.write_text("isi", encoding="utf-8")
    for url in (secret.as_uri(), "http://example.com/", "ftp://example.com/x", "data:text/plain,abc"):
        with pytest.raises(http_client.HttpError):
            http_client.request(url)
    schemes = set(http_client._opener().handle_open)
    assert "https" in schemes and not schemes & {"http", "file", "ftp", "data"}
