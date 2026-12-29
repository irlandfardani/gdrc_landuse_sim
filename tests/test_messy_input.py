"""Masukan yang tidak ideal: kode Esri mentah, awan, NoData, CRS geografis, ukuran berbeda, hanya dua peta."""
import numpy as np
import pytest

from conftest import make_raster, make_vector, rect, synthetic_series
from gdrc_landuse_sim.core import simulation
from gdrc_landuse_sim.core.legend import Legend
from gdrc_landuse_sim.core.project import ProjectConfig
from gdrc_landuse_sim.core.raster_io import read_raster
from gdrc_landuse_sim.core.runner import run_change_analysis

RAW = np.array([0, 1, 2, 5, 7])          # air, pohon, tanaman, terbangun pada kode Esri asli


def test_raw_esri_geographic_two_maps(tmp_path):
    maps = synthetic_series(h=150, w=190)
    res = 0.00027
    paths = []
    for i, m in enumerate(maps[1:]):
        e = RAW[m].astype(np.uint8)
        e[40:46, 100:110] = 10            # awan
        e[:4, :4] = 0                     # NoData
        if i == 1:
            e = np.pad(e, 6, constant_values=0)      # cakupan T2 lebih besar
        o = (107.6 - (6 * res if i else 0), -6.9 + (6 * res if i else 0))
        paths.append(make_raster(tmp_path / f"e{i}.tif", e, epsg=4326, origin=o, res=res, nodata=0))
    cfg = ProjectConfig(output_dir=str(tmp_path / "out"), target_year=2027, step_years=3, lang="id")
    cfg.set_input("T1", paths[0], 2017)
    cfg.set_input("T2", paths[1], 2021)
    full = Legend.from_preset("esri_lulc_raw", "id", only_codes={1, 2, 5, 7, 10})
    cfg.legend = full.to_dict()
    r = run_change_analysis(cfg, full)
    lg = full.included()
    assert 8 not in r.codes and r.codes == sorted(r.codes)
    lon0, lat0 = 107.6, -6.9
    # pembatas memakai CRS berbeda (geografis) dari grid kerja (UTM)
    p = make_vector(tmp_path / "l.gpkg", [(rect(lon0 + 0.030, lat0 - 0.05, lon0 + 0.06, lat0 + 0.01), {"n": "LP2B"})], epsg=4326)
    cfg.constraints = [{"name": "LP2B", "path": p, "value": 0.0}]
    built = simulation.guess_built(r.codes, r.names)
    assert built == 5
    cfg.drivers = [{"name": "jarak", "kind": "class_distance", "class_code": built, "func": "jshaped_dec"}]
    cfg.potential = "mce"
    cfg.weights = {"jarak": {str(built): 1.0}}
    cfg.ca = {"method": "roulette", "alpha": 0.2}
    cal = simulation.run_calibration(cfg, r, lg)
    assert cal["design"] == "holdout" and "Validasi terbatas" in cal["design_note"] and cal["metrics"]["fom"] > 0.1
    sim = simulation.run_simulation(cfg, r, lg)
    assert sim["years"] == [2024, 2027]
    out = read_raster(sim["scenarios"][0]["maps"]["2027"])
    base = read_raster(r.harmonized["T2"])
    assert (out.array == out.nodata).sum() == (base.array == base.nodata).sum()      # awan dan NoData tidak diisi
    assert set(np.unique(out.array)) - {out.nodata} <= set(r.codes)
    from gdrc_landuse_sim.core.constraints import ConstraintSpec, constraint_mask
    m = constraint_mask(ConstraintSpec("x", p), out.grid) & (base.array != base.nodata)
    assert m.sum() > 500 and (out.array[m] == base.array[m]).all()


def test_no_change_and_missing_files_give_clear_errors(tmp_path):
    m = synthetic_series()[0]
    cfg = ProjectConfig(output_dir=str(tmp_path / "out"), target_year=2030)
    for role, y, n in (("T1", 2015, "a"), ("T2", 2020, "b")):
        cfg.set_input(role, make_raster(tmp_path / f"{n}.tif", m, nodata=255), y)
    lg = Legend.from_codes([1, 2, 3, 4])
    r = run_change_analysis(cfg, lg)
    cal = simulation.run_calibration(cfg, r, lg)                 # peta identik: metrik perubahan tidak terdefinisi
    s = simulation.load_summary(cal["run_dir"])
    assert s["metrics"]["fom"] is None and not s["passed"] and s["metrics"]["oa"] == pytest.approx(1)
    sim = simulation.run_simulation(cfg, r, lg)
    assert np.allclose(sim["scenarios"][0]["areas_ha"][-1], r.areas_ha[-1])
    cfg.drivers = [{"name": "x", "kind": "raster", "path": str(tmp_path / "tidak_ada.tif")}]
    cfg.potential = "ml"
    with pytest.raises(Exception, match="tidak_ada"):
        simulation.run_simulation(cfg, r, lg)
