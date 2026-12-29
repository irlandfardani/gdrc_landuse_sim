from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from conftest import make_raster
from gdrc_landuse_sim.core import markov
from gdrc_landuse_sim.core.harmonize import check_alignment, harmonize, utm_epsg_for
from gdrc_landuse_sim.core.legend import Legend, LandClass
from gdrc_landuse_sim.core.project import ProjectConfig
from gdrc_landuse_sim.core.raster_io import read_grid, read_raster, unique_values
from gdrc_landuse_sim.core.runner import AnalysisResult, run_change_analysis, run_markov_projection
from gdrc_landuse_sim.core.text import set_lang


def test_messages_follow_language(tmp_path):
    cfg = ProjectConfig()
    set_lang("id")
    assert any("wajib" in e for e in cfg.validate_inputs())
    set_lang("en")
    assert any("required" in e for e in cfg.validate_inputs())


# ------------------------------------------------------------------ markov
def test_cross_tab_and_matrix():
    a = np.array([[0, 0, 1], [1, 2, 2]])
    b = np.array([[0, 1, 1], [1, 2, 0]])
    ct = markov.cross_tab(a, b, 3)
    assert ct.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    P = markov.transition_matrix(ct)
    assert np.allclose(P.sum(axis=1), 1)
    assert P[0, 0] == pytest.approx(0.5)


def test_empty_row_is_identity():
    P = markov.transition_matrix(np.array([[3, 1, 0], [0, 0, 0], [0, 2, 2]]))
    assert P[1].tolist() == [0, 1, 0]


def test_fractional_power_roundtrip():
    P = np.array([[0.9, 0.05, 0.05], [0.0, 0.95, 0.05], [0.0, 0.0, 1.0]])
    H, warn = markov.fractional_power(P, 0.5)
    assert markov.is_stochastic(H)
    assert np.allclose(H @ H, P, atol=1e-8)
    assert warn == []
    P3, _ = markov.fractional_power(P, 3)
    assert np.allclose(P3, np.linalg.matrix_power(P, 3))


def test_non_embeddable_warns_and_stays_stochastic():
    # matriks dengan nilai eigen negatif -> akar tidak stokastik
    P = np.array([[0.1, 0.9], [0.9, 0.1]])
    H, warn = markov.fractional_power(P, 0.5)
    assert markov.is_stochastic(H)
    assert warn


def test_projection_conserves_total_and_time_steps():
    assert markov.build_time_steps(2024, 2045, 5) == [2029, 2034, 2039, 2044, 2045]
    P = np.array([[0.95, 0.05], [0.0, 1.0]])
    proj = markov.project_areas(np.array([100.0, 50.0]), P, 2020, 10, [2030, 2040, 2025])
    assert np.allclose(proj.areas.sum(axis=1), 150.0)
    assert proj.areas[0, 0] == pytest.approx(95.0)
    assert proj.areas[1, 0] == pytest.approx(100 * 0.95 ** 2)
    assert proj.areas[2, 0] == pytest.approx(100 * 0.95 ** 0.5)


def test_change_summary():
    M = np.array([[10.0, 2.0], [1.0, 5.0]])
    s = markov.change_summary(M)
    assert s.gains.tolist() == [1.0, 2.0]
    assert s.losses.tolist() == [2.0, 1.0]
    assert s.net.tolist() == [-1.0, 1.0]
    assert s.swap.tolist() == [2.0, 2.0]
    assert s.total_change == 3.0


def test_to_index_handles_unknown_and_float():
    arr = np.array([[1, 7, 255], [3, 1, 3]], dtype=np.uint8)
    idx = markov.to_index(arr, [1, 3])
    assert idx.tolist() == [[0, -1, -1], [1, 0, 1]]
    farr = np.array([[1.0, np.nan], [3.0, -9999.0]])
    assert markov.to_index(farr, [1, 3]).tolist() == [[0, -1], [1, -1]]


# ------------------------------------------------------------------ legenda & proyek
def test_legend_roundtrip(tmp_path):
    lg = Legend.from_preset("esri_lulc_raw", "en", only_codes=[1, 2, 7])
    assert lg.names == ["Water", "Trees", "Built Area"]
    assert lg.codes == [1, 2, 5]                       # skema remap Esri 1-9
    assert [c.raw_codes for c in lg.classes] == [[1], [2], [7]]
    lg2 = lg.merged_with_codes([1, 2, 7, 12])
    assert lg2.codes == [1, 2, 5, 12]
    p = tmp_path / "lg.json"
    lg2.save_json(p)
    assert Legend.load_json(p).to_dict() == lg2.to_dict()
    with pytest.raises(ValueError):
        Legend([LandClass(1, "a", "#000000"), LandClass(1, "b", "#ffffff")])
    with pytest.raises(ValueError):
        Legend([LandClass(1, "a", "#000000", [5]), LandClass(2, "b", "#ffffff", [5])])


def test_esri_preset_matches_gdrc_table():
    full = Legend.from_preset("esri_lulc", "en")
    assert full.codes == list(range(1, 10))
    assert full.names == ["Water", "Trees", "Flooded Vegetation", "Crops", "Built Area", "Bare Ground",
                          "Snow/Ice", "Clouds", "Rangeland"]
    assert full.colors == ["#1a5bab", "#358221", "#87d19e", "#ffdb5c", "#ed022a", "#ede9e4", "#f2faff",
                           "#c8c8c8", "#c6ad8d"]
    assert [c.name for c in full.excluded()] == ["Snow/Ice", "Clouds"]
    assert full.included().codes == [1, 2, 3, 4, 5, 6, 9]
    raw = Legend.from_preset("esri_lulc_raw", "en")
    assert raw.codes == full.codes and raw.colors == full.colors
    assert raw.remap(np.array([[1, 2, 4, 5], [7, 8, 9, 10], [11, 255, 3, 0]])).tolist() == \
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, -1, -1, -1]]
    assert Legend.from_preset("esri_lulc_2020").codes == list(range(1, 11))


def test_analysis_with_esri_codes_excludes_clouds(tmp_path, series):
    _, maps = series
    cfg = ProjectConfig(output_dir=str(tmp_path / "out"))
    esri_raw = {1: 1, 2: 2, 3: 5, 4: 7}               # sintetis -> kode asli Esri
    for r, y, m in zip(("T1", "T2"), (2018, 2023), maps[1:]):
        a = np.vectorize(lambda v: esri_raw.get(int(v), 255))(m).astype(np.uint8)
        if r == "T1":
            a[40:50, 60:80] = 10                       # awan
        cfg.set_input(r, make_raster(tmp_path / f"esri_{y}.tif", a, nodata=255), y)
    legend = Legend.from_preset("esri_lulc_raw", "en", only_codes=[1, 2, 5, 7, 10])
    res = run_change_analysis(cfg, legend)
    assert res.names == ["Water", "Trees", "Crops", "Built Area"]
    assert res.codes == [1, 2, 4, 5]
    assert res.excluded_classes[0]["name"] == "Clouds"
    assert res.excluded_classes[0]["ha"] == pytest.approx(200 * 0.09)
    out = read_raster(res.harmonized["T1"]).array
    assert set(np.unique(out)) <= {1, 2, 4, 5, 255}
    assert (out[40:50, 60:80] == 255).all()            # awan dikeluarkan
    assert not res.unknown_codes


def test_project_validation(tmp_path, series):
    paths, _ = series
    cfg = ProjectConfig()
    assert cfg.validate_inputs()
    cfg.set_input("T1", paths["T1"], 2015)
    cfg.set_input("T2", paths["T2"], 2010)
    cfg.output_dir = str(tmp_path)
    assert any("increase" in e for e in cfg.validate_inputs())
    cfg.set_input("T2", paths["T2"], 2020)
    assert cfg.validate_inputs() == []
    f = cfg.save(tmp_path / "p")
    assert f.suffix == ".gdrcproj"
    assert ProjectConfig.load(f).input("T2").year == 2020


# ------------------------------------------------------------------ raster & harmonisasi
def test_unique_values(series):
    paths, _ = series
    assert unique_values(paths["T2"]) == [1, 2, 3, 4]


def test_alignment_and_harmonize_resolution(tmp_path, series):
    paths, maps = series
    # T1 dibuat 10 m (lebih halus) -> harus diharmonisasi ke 30 m dengan 'mode'
    fine = np.kron(maps[1], np.ones((3, 3), dtype=np.uint8))
    p_fine = make_raster(tmp_path / "T1_fine.tif", fine, res=10.0, nodata=255)
    inputs = {"T1": p_fine, "T2": paths["T2"]}
    rep = check_alignment(inputs, "T2")
    assert not rep.aligned
    out, tgrid, notes = harmonize(inputs, str(tmp_path / "h"), "T2", dst_nodata=255)
    g1, g2 = read_grid(out["T1"]), read_grid(out["T2"])
    assert g1.same_as(g2)
    assert out["T2"] == paths["T2"]
    arr = read_raster(out["T1"]).array
    assert (arr[5:-5, 5:-5] == maps[1][5:-5, 5:-5]).mean() > 0.99


def test_harmonize_geographic_to_utm(tmp_path):
    arr = np.ones((50, 60), np.uint8)
    arr[:, 30:] = 2
    p1 = make_raster(tmp_path / "g1.tif", arr, epsg=4326, origin=(107.5, -6.8), res=0.00027, nodata=0)
    p2 = make_raster(tmp_path / "g2.tif", arr, epsg=4326, origin=(107.5, -6.8), res=0.00027, nodata=0)
    out, tgrid, notes = harmonize({"T1": p1, "T2": p2}, str(tmp_path / "h"), dst_nodata=255)
    assert tgrid.epsg == utm_epsg_for(107.5, -6.8) == 32748
    assert read_grid(out["T2"]).is_projected
    assert read_grid(out["T1"]).same_as(read_grid(out["T2"]))
    assert any("UTM" in n for n in notes)


# ------------------------------------------------------------------ alur penuh
def test_run_change_analysis(tmp_path, series):
    paths, maps = series
    cfg = ProjectConfig(output_dir=str(tmp_path / "out"))
    for r, y in zip(("T0", "T1", "T2"), (2010, 2015, 2020)):
        cfg.set_input(r, paths[r], y)
    legend = Legend([LandClass(1, "Badan Air", "#419bdf"), LandClass(2, "Hutan", "#2e7d32"),
                     LandClass(3, "Sawah", "#f2d64b"), LandClass(4, "Lahan Terbangun", "#c4281b")])
    seen = []
    res = run_change_analysis(cfg, legend, progress=lambda p, m: seen.append(p))
    assert seen[-1] == 100
    assert res.years == [2010, 2015, 2020]
    assert len(res.periods) == 2
    areas = np.array(res.areas_ha)
    assert np.allclose(areas.sum(axis=1), areas.sum(axis=1)[0])       # total konstan
    assert areas[2, 3] > areas[1, 3] > areas[0, 3]                   # terbangun naik
    # luas = jumlah piksel valid * 0.09 ha
    valid = (maps[2] != 255)
    valid[0:3, 0:3] = False
    assert areas[2].sum() == pytest.approx(valid.sum() * 0.09)
    for f in res.tables + res.charts:
        assert Path(f).exists(), f
    assert (Path(res.run_dir) / "summary.json").exists()
    loaded = AnalysisResult.load(res.run_dir)
    assert loaded.codes == [1, 2, 3, 4]
    # raster berlegenda
    ds = gdal.Open(res.harmonized["T2"])
    assert ds.GetRasterBand(1).GetRasterColorTable() is not None
    # proyeksi
    pr = run_markov_projection(loaded, legend, 2035, 5)
    assert pr.years == [2025, 2030, 2035]
    pa = np.array(pr.areas_ha)
    assert np.allclose(pa.sum(axis=1), areas[-1].sum())
    assert pa[-1, 3] > areas[-1, 3]
    for f in pr.tables + pr.charts:
        assert Path(f).exists()


def test_unknown_codes_warning(tmp_path, series):
    paths, _ = series
    cfg = ProjectConfig(output_dir=str(tmp_path / "out"))
    cfg.set_input("T1", paths["T1"], 2015)
    cfg.set_input("T2", paths["T2"], 2020)
    legend = Legend([LandClass(2, "Hutan", "#2e7d32"), LandClass(3, "Sawah", "#f2d64b"),
                     LandClass(4, "Terbangun", "#c4281b")])
    res = run_change_analysis(cfg, legend)
    assert res.unknown_codes == [1]
    assert any("not in the legend" in w for w in res.warnings)
