"""Uji GUI v0.2-v0.7 di QGIS offscreen: faktor -> kalibrasi -> gerbang -> simulasi -> laporan -> buka ulang."""
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qgis")
from qgis.core import QgsApplication, QgsGeometry, QgsProject, QgsRasterLayer, QgsRectangle, QgsVectorLayer  # noqa: E402
from qgis.PyQt.QtCore import Qt  # noqa: E402

from conftest import make_raster, synthetic_series  # noqa: E402
from test_plugin_qgis import _wait_tasks, iface  # noqa: E402,F401


def shot(dock, name, tab=None, h=1500):
    d = os.environ.get("GDRC_SHOT_DIR")
    if not d:
        return
    if tab is not None:
        dock.tabs.setCurrentIndex(tab)
    dock.resize(500, h)
    dock.widget().resize(500, h)
    for _ in range(15):
        QgsApplication.processEvents()
    dock.widget().grab().save(str(Path(d) / f"{name}.png"))


@pytest.fixture
def ready(tmp_path, planning_layers, iface, monkeypatch):  # noqa: F811
    from gdrc_landuse_sim import classFactory
    from gdrc_landuse_sim.i18n import save_lang_to_settings
    from gdrc_landuse_sim.ui import dock as dock_mod
    save_lang_to_settings("en")
    # dialog galat modal akan menggantung tes: ubah menjadi kegagalan
    monkeypatch.setattr(dock_mod, "exec_dialog", lambda d: pytest.fail(d.text() if hasattr(d, "text") else str(d)))
    QgsProject.instance().clear()
    plugin = classFactory(iface)
    plugin.initGui()
    plugin.run()
    dock = plugin.dock
    iface.mainWindow().show()              # tata letak Qt hanya dihitung ulang pada jendela yang tampil
    dock.show()
    for role, y, m in zip(("T0", "T1", "T2"), (2010, 2015, 2020), synthetic_series()):
        lyr = QgsRasterLayer(make_raster(tmp_path / f"lulc_{y}.tif", m, nodata=255), f"lulc_{y}")
        QgsProject.instance().addMapLayer(lyr)
        dock.tab_data.combos[role].setLayer(lyr)
    for r, n in enumerate(("Water", "Forest", "Paddy field", "Built-up")):
        dock.tab_data.legend_table.item(r, 1).setText(n)
    dock.tab_data.out_dir.setFilePath(str(tmp_path / "out"))
    yield plugin, planning_layers, tmp_path
    if plugin.dock is not None:
        plugin.unload()


def test_whole_workflow(ready):
    from gdrc_landuse_sim.core.drivers import DriverSpec
    from gdrc_landuse_sim.core.project import ProjectConfig
    from gdrc_landuse_sim.core.scenarios import preset
    from gdrc_landuse_sim.ui.factor_dialogs import AhpDialog, ConstraintDialog, DriverDialog
    from gdrc_landuse_sim.ui.scenario_dialog import ScenarioDialog
    plugin, layers, tmp = ready
    dock = plugin.dock
    f, m, s = dock.tab_factors, dock.tab_model, dock.tab_sim
    assert [n for _, n in dock.classes()] == ["Water", "Forest", "Paddy field", "Built-up"]
    assert f.built.currentText() == "Built-up" and f.tbl_e.rowCount() == 4      # kelas terbangun ditebak dari nama
    assert not m.btn_cal.isEnabled() and not s.btn_run.isEnabled()
    dock.start_analysis()
    _wait_tasks()
    assert dock.state.result is not None and m.btn_cal.isEnabled() and not s.btn_run.isEnabled()

    # ---- faktor, lewat dialog
    dlg = DriverDialog(dock.classes(), None, "", dock)
    dlg.layer.set_path(layers["roads"])
    assert dlg.name.text() == "Distance to roads"
    dlg.accept()
    f.add_specs([dlg.spec()])
    f.add_specs([DriverSpec("Slope", "slope", layers["dem"], func="sigmoid_dec")])
    f.add_from_maps()
    assert f.tbl_d.rowCount() == 7 and m.tbl_w.rowCount() == 7
    f._irreversible()
    assert f.elasticity() == {"codes": [1, 2, 3, 4], "E": [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 1]]}
    dc = ConstraintDialog(dock.classes(), None, "", dock)
    dc.layer.set_path(layers["protected"])
    dc.accept()
    f.cons.append(dc.spec())
    assert f.cons[0].hard and f.cons[0].name == "lindung"
    f.z_layer.set_path(layers["rtrw"])
    f.z_field.setCurrentIndex(f.z_field.findData("zona"))
    f.read_zones()
    z = f.zone_rules()
    assert z["Lindung"]["protected"] and 4 not in z["Lindung"]["classes"] and 4 in z["Permukiman"]["classes"] and 4 not in z["Pertanian"]["classes"]
    f.h_layer.set_path(layers["krb"])
    f._refresh()
    f.run_diagnostics()
    _wait_tasks()
    assert f.tbl_diag.rowCount() == 7
    shot(dock, "w_tab2", 1, 2300)

    # ---- MCE: saran bobot dan AHP
    m.rb["mce"].setChecked(True)
    dock.run_suggest_weights()
    _wait_tasks()
    assert m.weights()["Distance to Built-up"]["4"] > 0
    a = AhpDialog(["a", "b", "c"], "Built-up", dock)
    a.combos[(0, 1)].setCurrentIndex(a.combos[(0, 1)].findData(3.0))
    assert a.cr > 0 and a.weights[0] > a.weights[1]
    shot(dock, "w_tab3_mce", 2, 1900)

    # ---- kalibrasi ML dan gerbang
    m.rb["ml"].setChecked(True)
    m.trees.setValue(15)
    m.samples.setValue(3000)
    m.engine.setCurrentIndex(m.engine.findData("builtin"))
    m.grid.setChecked(True)
    dock.run_calibration()
    _wait_tasks()
    assert dock.state.calibration is not None
    assert dock.collect_config().gate() == "review" and not s.btn_run.isEnabled()
    assert m.window.currentData() == dock.state.calibration["params"]["window"]        # hasil pencarian dipakai
    shot(dock, "w_tab3_cal", 2, 2900)
    dock.accept_calibration("passed" if dock.state.calibration["passed"] else "accepted")
    assert s.btn_run.isEnabled()
    m.nw.setValue(0.55)                                                                 # ubah parameter -> terkunci lagi
    dock.gate_changed()
    assert not s.btn_run.isEnabled() and dock.collect_config().gate() == "stale"
    m.nw.setValue(dock.state.calibration["params"]["neighbourhood_weight"])
    dock.gate_changed()
    assert s.btn_run.isEnabled()

    # ---- skenario
    s.target.setValue(2030)
    s.add(preset("optimistic"))
    s.load_example()
    assert not s.scenarios[1][0].is_neutral
    d = ScenarioDialog(s.scenarios[0][0], dock.classes(), {4: 400.0}, 2020, 2030, True, True, "", dock)
    d.rb["hybrid"].setChecked(True)
    d.tbl_t.item(3, 2).setText("800")
    d.name.setText("Target 800 ha")
    d._add_a({"name": "Toll gate", "path": layers["krb"], "to_class": 4, "start_year": 2024, "radius_m": 900, "strength": 2})
    d._add_m({"from": 3, "to": 4, "value": 1.2})
    d.accept()
    assert d.sc.targets_ha == {4: 800.0} and d.sc.attractors[0]["to_class"] == 4 and d.sc.multipliers[0]["value"] == pytest.approx(1.2)
    s.add(d.sc)
    s.mc.setValue(2)
    s.mode_b.setChecked(True)
    dock.run_simulation()
    _wait_tasks(300)
    sim = dock.state.simulation
    assert sim is not None and [x["name"] for x in sim["scenarios"]] == ["Business as Usual", "Optimistic", "Target 800 ha"]
    assert sim["scenarios"][2]["areas_ha"][-1][3] == pytest.approx(800, abs=1)
    names = [x.name() for x in QgsProject.instance().mapLayers().values()]
    assert "Business as Usual 2030" in names and any("Built-up probability" in n for n in names)
    shot(dock, "w_tab4", 3, 2300)
    r = dock.tab_results
    assert r.combo.count() == 3 and r.gif_combo.count() == 3
    shot(dock, "w_tab5", 4, 1500)

    # ---- laporan dengan AI tiruan
    from gdrc_landuse_sim.core import ai
    seen = {}

    def fake(prov, model, key, system, user, max_tokens=0, timeout=0, info=None):
        seen.update(key=key, user=user)
        return json.dumps({"results": "Built-up covers 800 ha in 2030. A made-up figure is 123.456 ha.", "implications": "Growth is conditional."})
    old, ai.complete = ai.complete, fake
    rep = dock.tab_report
    rep.f["region"].setText("Test City")
    rep.use_ai.setChecked(True)
    rep.key.setText("k-test")
    dock.create_report()
    _wait_tasks()
    ai.complete = old
    md = Path(rep.files["md"]).read_text(encoding="utf-8")
    assert "Test City" in md and "Target 800 ha" in md and rep.tbl.rowCount() == 1 and rep.tbl.item(0, 0).text() == "123.456"
    assert str(tmp) not in seen["user"]
    shot(dock, "w_tab6", 5, 1200)

    wide = {dock.tabs.tabText(i): dock.tabs.widget(i).widget().minimumSizeHint().width() for i in range(6)}
    assert max(wide.values()) <= 440, wide

    # ---- simpan, buka ulang, ganti bahasa
    cfg = dock.collect_config()
    p = cfg.save(tmp / "uji")
    txt = p.read_text(encoding="utf-8")
    assert "k-test" not in txt
    cfg2 = ProjectConfig.load(p)
    assert cfg2.gate() in ("passed", "accepted") and len(cfg2.scenarios) == 3
    dock.state.config = cfg2
    dock.lang_buttons["id"].click()
    for _ in range(10):
        QgsApplication.processEvents()
    d2 = plugin.dock
    assert d2 is not dock and d2.tab_factors.tbl_d.rowCount() == 7 and d2.tab_sim.btn_run.isEnabled()
    assert d2.tab_factors.zone_rules() == z and d2.tab_factors.cons[0].name == "lindung"
    shot(d2, "w_tab4_id", 3, 1500)
    from gdrc_landuse_sim.i18n import set_lang
    set_lang("en")


def test_fetch_dialog(ready, monkeypatch):
    from gdrc_landuse_sim.core import gee, osm
    from gdrc_landuse_sim.ui import fetch_dialog as fd
    plugin, layers, tmp = ready
    dock = plugin.dock
    dock.open_fetcher("lulc")
    d = dock._fetch
    assert fd.parse_years("2017, 2020-2022") == [2017, 2020, 2021, 2022]
    with pytest.raises(ValueError):
        fd.parse_years("20x")
    from qgis.core import QgsCoordinateReferenceSystem
    d.set_aoi(QgsGeometry.fromRect(QgsRectangle(700000, 9246400, 704800, 9250000)), QgsCoordinateReferenceSystem("EPSG:32748"))
    assert "17.3 km" in d.area.text() and "32748" in d.area.text()
    for r, ds in enumerate(gee.DATASETS):
        d.tbl.item(r, 0).setCheckState(Qt.CheckState.Checked if ds.key in ("esri_lulc", "dem") else Qt.CheckState.Unchecked)
    d.tbl.item(0, 2).setText("2017, 2020, 2023")
    assert d.jobs() == [("esri_lulc", 2017), ("esri_lulc", 2020), ("esri_lulc", 2023), ("dem", None)]
    d.tbl.item(0, 2).setText("2009")
    with pytest.raises(ValueError):
        d.jobs()
    d.tbl.item(0, 2).setText("2017, 2020, 2023")
    maps = synthetic_series()
    monkeypatch.setattr(gee, "connect", lambda p: None)
    monkeypatch.setattr(gee, "download", lambda k, y, aoi, grid, p, *a, **kw: make_raster(Path(p).parent.mkdir(parents=True, exist_ok=True) or p, maps[{2017: 0, 2020: 1, 2023: 2}.get(y, 0)], nodata=255))
    d.project.setText("ee-test")
    d._run_gee()
    _wait_tasks()
    t1 = dock.tab_data
    assert [t1.years[r].value() for r in ("T0", "T1", "T2")] == [2017, 2020, 2023] and t1.preset.currentData() == "esri_lulc"
    assert dock.tab_factors.drivers[0].kind == "slope" and dock.tab_report.f["lulc_source"].text().startswith("Esri")
    monkeypatch.setattr(osm, "download", lambda keys, bbox, folder, progress=None: {"roads": (layers["roads"], 3), "airports": ("", 0)})
    d._run_osm()
    _wait_tasks()
    assert dock.tab_factors.drivers[-1].source == "OpenStreetMap" and "Airports" in d.msg.text()
    if os.environ.get("GDRC_SHOT_DIR"):
        d.grab().save(str(Path(os.environ["GDRC_SHOT_DIR"]) / "w_fetch.png"))
    d.close()


@pytest.mark.parametrize("lang", ["en", "id"])
def test_pages_fit_the_dock(ready, lang):
    """Tidak ada halaman yang memaksa panel lebih lebar daripada 440 px."""
    from gdrc_landuse_sim.i18n import save_lang_to_settings
    plugin, *_ = ready
    if lang == "id":
        plugin.dock.lang_buttons["id"].click()
        for _ in range(10):
            QgsApplication.processEvents()
    d = plugin.dock
    for k in ("mce", "ml"):
        d.tab_model.rb[k].setChecked(True)
        d.tab_report.use_ai.setChecked(True)
        QgsApplication.processEvents()
        wide = {d.tabs.tabText(i): d.tabs.widget(i).widget().minimumSizeHint().width() for i in range(6)}
        assert max(wide.values()) <= 440, wide
    save_lang_to_settings("en")


def test_dialog_shots(ready):
    from gdrc_landuse_sim.core.scenarios import example_values, preset
    from gdrc_landuse_sim.ui.dialogs import AboutDialog
    from gdrc_landuse_sim.ui.factor_dialogs import AhpDialog, ConstraintDialog, DriverDialog
    from gdrc_landuse_sim.ui.scenario_dialog import ScenarioDialog
    plugin, layers, _ = ready
    d = plugin.dock
    a = DriverDialog(d.classes(), None, "", d)
    a.layer.set_path(layers["roads"])
    b = ConstraintDialog(d.classes(), None, "", d)
    b.layer.set_path(layers["rtrw"])
    b.field.setCurrentIndex(b.field.findData("zona"))
    assert b.zones.count() == 3
    c = AhpDialog(["Distance to roads", "Slope", "Density"], "Built-up", d)
    s = ScenarioDialog(example_values(preset("moderate"), 4, [3], [2]), d.classes(), {1: 158.4, 4: 411.1}, 2020, 2030, True, True, "", d)
    out = os.environ.get("GDRC_SHOT_DIR")
    for n, w in (("d_driver", a), ("d_cons", b), ("d_ahp", c), ("d_scen", s), ("d_about", AboutDialog("", d))):
        w.show()
        QgsApplication.processEvents()
        if out:
            w.grab().save(str(Path(out) / f"{n}.png"))
        w.close()


def test_aoi_tool_and_memory_layer_export(ready):
    from gdrc_landuse_sim.qgis_utils import layer_source_for_core
    from gdrc_landuse_sim.ui.aoi_tool import AoiPolygonTool
    from qgis.core import QgsFeature, QgsPointXY
    plugin, _, tmp = ready
    tool = AoiPolygonTool(plugin.iface.mapCanvas())
    got = []
    tool.finished.connect(got.append)
    tool.points = [QgsPointXY(0, 0), QgsPointXY(10, 0), QgsPointXY(10, 10)]
    tool._draw(QgsPointXY(1, 5))
    tool._close()
    assert got and got[0].area() == 50 and tool.points == []
    mem = QgsVectorLayer("Polygon?crs=EPSG:32748&field=zona:string", "Zona RDTR", "memory")
    ft = QgsFeature(mem.fields())
    ft.setGeometry(QgsGeometry.fromRect(QgsRectangle(0, 0, 5, 5)))
    ft.setAttributes(["A"])
    mem.dataProvider().addFeature(ft)
    p = layer_source_for_core(mem, str(tmp))
    from gdrc_landuse_sim.core.spatial import zone_values
    assert p.endswith(".gpkg") and zone_values(p, "zona") == ["A"]


def test_old_dock_is_silent_after_language_change(ready):
    """Dock lama tidak boleh bereaksi lagi terhadap perubahan layer proyek (dulu menyebabkan crash)."""
    import gc
    from gdrc_landuse_sim.i18n import save_lang_to_settings
    plugin, *_ = ready
    old = plugin.dock
    hits = []
    old.tab_data.combos["T1"].layerChanged.connect(lambda *_: hits.append(1))
    old.lang_buttons["id"].click()
    for _ in range(5):
        QgsApplication.processEvents()
    assert plugin.dock is not old
    del old
    gc.collect()
    QgsProject.instance().clear()
    assert hits == [] and plugin.dock.tab_data.selected_paths() == {}
    save_lang_to_settings("en")


def test_osm_download_follows_the_map(ready, monkeypatch):
    """Wilayah tersimpan dari lokasi lain: OSM tetap diunduh untuk peta di Tab 1, dan faktor lama diperbarui."""
    from gdrc_landuse_sim.core import http_client, osm
    from gdrc_landuse_sim.core.raster_io import bbox_coverage, read_grid
    plugin, _, tmp = ready
    dock = plugin.dock
    b = read_grid(str(tmp / "lulc_2020.tif")).lonlat_bounds()
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    dock.start_analysis()
    _wait_tasks()
    dock.open_fetcher("factors")
    d = dock._fetch
    assert d.map_share() > 0.99 and "covers the whole map" in d.osm_area.text() and dock.state.config.aoi_geojson == ""

    from qgis.core import QgsCoordinateReferenceSystem
    d.set_aoi(QgsGeometry.fromRect(QgsRectangle(b[0] - 0.3, b[1] - 0.3, b[0] - 0.05, b[1] - 0.05)), QgsCoordinateReferenceSystem("EPSG:4326"))
    assert "only 0%" in d.area.text() and "extent of that map" in d.osm_area.text()
    seen = []

    def fake(url, data=None, headers=None, timeout=0):
        from urllib.parse import parse_qs
        q = parse_qs(data.decode())["data"][0]
        lat0, lon0, lat1, lon1 = (float(v) for v in q.split("](" if "](" in q else "(")[-1].split(")")[0].split(","))
        seen.append((lon0, lat0, lon1, lat1))
        el = [{"type": "way", "id": 1, "tags": {"highway": "primary"}, "geometry": [{"lat": cy, "lon": b[0]}, {"lat": cy, "lon": b[2]}]}]
        if len(seen) == 1:
            el.append({"type": "node", "id": 2, "lat": cy, "lon": cx, "tags": {"amenity": "school"}})
        return json.dumps({"elements": el}).encode()
    monkeypatch.setattr(http_client, "request", fake)
    for i in range(d.osm_list.count()):
        d.osm_list.item(i).setCheckState(Qt.CheckState.Checked if d.osm_list.item(i).data(Qt.ItemDataRole.UserRole) in ("roads", "facilities") else Qt.CheckState.Unchecked)
    d._run_osm()
    _wait_tasks()
    f = dock.tab_factors
    assert bbox_coverage(seen[0], b) == 1 and [osm.file_key(s.path) for s in f.drivers] == ["roads", "facilities"]
    dock.run_calibration()
    _wait_tasks()
    assert dock.state.calibration is not None

    # unduh ulang: nama dan bobot pilihan pengguna tetap, lapisan yang kini kosong dihapus, layer lama tidak menumpuk
    f.drivers[0].name = "Jalan utama saya"
    d._run_osm()
    _wait_tasks()
    assert [s.name for s in f.drivers] == ["Jalan utama saya"] and "Old factors removed" in d.msg.text()
    assert sum(lyr.name().startswith("OSM ") for lyr in QgsProject.instance().mapLayers().values()) == 1
    dock.run_calibration()
    _wait_tasks()
    if os.environ.get("GDRC_SHOT_DIR"):
        d.show()
        d.grab().save(str(Path(os.environ["GDRC_SHOT_DIR"]) / "w_osm.png"))
        d._follow_map()
        d.grab().save(str(Path(os.environ["GDRC_SHOT_DIR"]) / "w_osm_ok.png"))
    d.close()


def _state(dock):
    return dock.btn_next.isEnabled(), dock.nav_note.text()


def test_conversion_matrix_zero_and_one(ready):
    """Matriks 0/1 tidak bergantung pada Tab 1; klik dua kali, papan ketik, tombol, dan proyek lama."""
    from gdrc_landuse_sim.core.project import ProjectConfig
    from qgis.PyQt.QtTest import QTest
    plugin, _, tmp = ready
    dock = plugin.dock
    f = dock.tab_factors

    def texts():
        return [[f.tbl_e.item(i, j + 1).text() for j in range(4)] for i in range(4)]
    ones = [["1"] * 4 for _ in range(4)]
    assert texts() == ones and "allowed" in f.e_note.text()
    dock.start_analysis()
    _wait_tasks()
    assert texts() == ones                                           # tidak lagi mengikuti Tab 1
    dock.run_calibration()
    _wait_tasks()
    dock.accept_calibration("accepted")
    dock.tabs.setCurrentIndex(1)
    f.tbl_e.cellDoubleClicked.emit(2, 4)
    assert texts()[2] == ["1", "1", "1", "0"] and f._bans == {(3, 4)} and dock.collect_config().gate() == "stale"
    f.tbl_e.cellDoubleClicked.emit(2, 4)
    assert texts() == ones and dock.collect_config().gate() == "accepted"      # kembali seperti saat kalibrasi
    f.tbl_e.cellDoubleClicked.emit(2, 3)                             # diagonal
    f.tbl_e.cellDoubleClicked.emit(2, 0)                             # nama kelas
    assert texts() == ones
    f.tbl_e.setCurrentCell(0, 2)
    for key, want in (("0", "0"), ("0", "0"), ("1", "1"), (" ", "0"), ("5", "0")):
        QTest.keyClicks(f.tbl_e, key)
        assert texts()[0][1] == want
    f._irreversible()
    assert f._bans == {(1, 2), (4, 1), (4, 2), (4, 3)} and "4 change(s)" in f.e_note.text()
    shot(dock, "w_matrix", 1, 1500)
    saved = str(dock.collect_config().save(tmp / "m.gdrcproj"))
    f._allow_all()
    assert texts() == ones
    dock.state.config = ProjectConfig.load(saved)
    dock._apply_state()
    assert f._bans == {(1, 2), (4, 1), (4, 2), (4, 3)}
    # proyek v0.9 dengan peluang isian manual
    dock.state.config.elasticity = {"codes": [1, 2, 3, 4], "edits": [{"from": 3, "to": 4, "p": .3, "years": [2015, 2020]}, {"from": 4, "to": 2, "p": 0, "years": None}]}
    dock._apply_state()
    assert f._bans == {(4, 2)} and "no longer used" in dock.status.toolTip() and "edits" not in dock.state.config.elasticity


def test_next_button_follows_the_requirements(ready):
    from gdrc_landuse_sim.core.drivers import DriverSpec
    plugin, layers, _ = ready
    dock = plugin.dock
    dock.tabs.setCurrentIndex(0)
    ok, note = _state(dock)
    assert not ok and "change analysis" in note and not dock.btn_back.isEnabled()
    dock.next_tab()                                                  # tidak berpindah sebelum syarat terpenuhi
    assert dock.tabs.currentIndex() == 0
    dock.start_analysis()
    assert not dock.btn_next.isEnabled() and "Wait" in dock.nav_note.text()
    _wait_tasks()
    assert _state(dock)[0]
    dock.tab_data.years["T1"].setValue(2016)                         # tidak lagi cocok dengan hasil analisis
    assert not _state(dock)[0] and "again" in dock.nav_note.text()
    dock.tab_data.years["T1"].setValue(2015)
    dock.btn_next.click()
    assert dock.tabs.currentIndex() == 1 and dock.btn_back.isEnabled()
    assert not _state(dock)[0] and "driving factor" in dock.nav_note.text()
    dock.tab_factors.add_specs([DriverSpec("Slope", "slope", layers["dem"], func="sigmoid_dec")])
    assert _state(dock)[0]
    dock.btn_next.click()
    assert dock.tabs.currentIndex() == 2 and not _state(dock)[0] and "Run the calibration" in dock.nav_note.text()
    dock.run_calibration()
    _wait_tasks()
    assert not _state(dock)[0] and "Review" in dock.nav_note.text()
    dock.accept_calibration("accepted")
    dock.btn_back.click()
    assert dock.tabs.currentIndex() == 2 and _state(dock)[0]
    dock.btn_next.click()
    assert dock.tabs.currentIndex() == 3 and not _state(dock)[0] and "Run the simulation" in dock.nav_note.text()
    shot(dock, "w_nav_locked", 3, 900)
    dock.run_simulation()
    _wait_tasks()
    assert _state(dock)[0]
    dock.btn_next.click()
    assert dock.tabs.currentIndex() == 4 and _state(dock)[0]
    dock.btn_next.click()
    assert dock.tabs.currentIndex() == 5 and dock.btn_next.isHidden() and dock.nav_note.text() == ""
    dock.start_analysis()                                            # analisis baru: simulasi lama tidak berlaku
    _wait_tasks()
    dock.tabs.setCurrentIndex(3)
    assert not _state(dock)[0] and not dock.btn_next.isHidden()


def test_ai_instructions_reach_the_prompt(ready, monkeypatch):
    from gdrc_landuse_sim.core import ai
    from gdrc_landuse_sim.core.project import ProjectConfig
    from gdrc_landuse_sim.ui import tab_report
    plugin, _, tmp = ready
    dock = plugin.dock
    r = dock.tab_report
    seen = {}

    def fake(prov, model, key, system, user, max_tokens=0, timeout=0, info=None):
        seen.update(system=system, user=user, max_tokens=max_tokens)
        info["truncated"] = True
        return json.dumps({"results": "Text for 61.000 people.\n\n### Policy\n- Protect paddy fields\n- Fill gaps", "implications": "Unknown 77.777 ha."})
    monkeypatch.setattr(ai, "complete", fake)
    dock.start_analysis()
    _wait_tasks()
    r.use_ai.setChecked(True)
    r.key.setText("k")
    r.prompt.setPlainText("Focus on farmland.\nPopulation 61.000.")
    monkeypatch.setattr(tab_report, "exec_dialog", lambda d: seen.update(preview=d.findChild(tab_report.QPlainTextEdit).toPlainText()))
    r._preview()
    assert "Focus on farmland." in seen["preview"] and "observed_area_ha" in seen["preview"] and "Use only numbers" in seen["preview"]
    dock.create_report()
    _wait_tasks()
    assert "<author_instructions>\nFocus on farmland.\nPopulation 61.000.\n</author_instructions>" in seen["user"] and seen["max_tokens"] == 16000
    out = r.out.text()
    assert "flagged 1 number" in out and "1 number(s) come from your instructions" in out and "cut off" in out
    md = Path(r.files["md"]).read_text(encoding="utf-8")
    assert "#### Policy" in md and "- Protect paddy fields\n- Fill gaps" in md and "author's instructions" in md
    shot(dock, "w_ai", 5, 1700)
    saved = str(dock.collect_config().save(tmp / "ai.gdrcproj"))
    r.prompt.clear()
    dock.create_report()
    _wait_tasks()
    assert "author_instructions" not in seen["system"] + seen["user"] and seen["max_tokens"] == 8000
    dock.state.config = ProjectConfig.load(saved)
    dock._apply_state()
    assert r.instructions() == "Focus on farmland.\nPopulation 61.000." and "\"k\"" not in Path(saved).read_text()

def test_animation_dialog(ready, monkeypatch):
    """Tahun, delay time, loop count, dan format dipilih di jendela; hasilnya muncul di Tab 5."""
    from PIL import Image

    from gdrc_landuse_sim.ui import animation_dialog as ad
    plugin, _, tmp = ready
    dock = plugin.dock
    dock.start_analysis()
    _wait_tasks()
    dock.run_calibration()
    _wait_tasks()
    dock.accept_calibration("accepted")
    dock.run_simulation()
    _wait_tasks()
    r = dock.tab_results
    before = r.gif_combo.count()
    r.b_anim.click()
    _wait_tasks()
    d = dock._anim
    years = [x.year for x in d.frames]
    assert years[:3] == [2010, 2015, 2020] and d.frames[-1].kind == "prediction" and len(d._pix) == len(years)
    assert d.view.pixmap() is not None and not d.view.pixmap().isNull()

    d.y0.setCurrentIndex(1)                                  # dari 2015
    d._range()
    assert [x.year for x in d.chosen()] == years[1:]
    d.tbl.item(3, 0).setCheckState(Qt.CheckState.Unchecked)  # lewati prediksi pertama
    d.delay.setValue(40)
    d.tbl.item(len(years) - 1, 3).setText("150")
    d.tbl.item(1, 3).setText("abc")                          # isian salah diabaikan
    assert [x.delay for x in d.chosen()] == [40, 40] + [40] * (len(years) - 5) + [150]
    d.loops.setValue(2)
    assert "× 2" in d.total.text() and "0.40" in d.sec.text()
    asked = []

    def save(parent, title, start, flt):
        asked.append(start)
        return start, ""
    monkeypatch.setattr(ad.QFileDialog, "getSaveFileName", save)
    d.make()
    _wait_tasks()
    im = Image.open(d.files[0])
    assert im.n_frames == len(years) - 2 and im.info["loop"] == 1 and Path(d.files[0]).parent.name == "animations"
    assert r.gif_combo.count() == before + 1 and "Saved" in d.msg.text()
    d.make()                                                 # menimpa berkas yang sama
    _wait_tasks()
    assert r.gif_combo.count() == before + 1
    d.fmt.setCurrentIndex(d.fmt.findData("apng"))
    d.make()
    _wait_tasks()
    assert asked[-1].endswith(".png") and Image.open(d.files[0]).n_frames == len(years) - 2
    r.gif_combo.setCurrentIndex(r.gif_combo.findText(Path(d.files[0]).name))
    assert not r.gif.pixmap().isNull()

    # peta tahun lain; tahun yang sudah ada dilewati
    import shutil
    a, b = tmp / "peta_2012.tif", tmp / "peta_2015.tif"
    shutil.copy(dock.collect_config().input("T1").path, a)
    shutil.copy(dock.collect_config().input("T1").path, b)
    monkeypatch.setattr(ad.QFileDialog, "getOpenFileNames", lambda *x, **k: ([str(a), str(b)], ""))
    d._add_maps()
    _wait_tasks()
    assert [x.year for x in d.frames] == sorted(years + [2012]) and "2015" in d.msg.text()
    assert not d._on(0) and d.frames[-1].delay == 150        # pilihan sebelumnya tetap
    d.b_play.click()
    assert not d.timer.isActive()
    if os.environ.get("GDRC_SHOT_DIR"):
        d.grab().save(str(Path(os.environ["GDRC_SHOT_DIR"]) / "w_anim.png"))
    d.close()
    r.refresh(dock.state.calibration["run_dir"])
    assert r.b_anim.isHidden()


def test_pwk_logo_next_to_gdrc(ready, tmp_path):
    """Logo GDRC dan PWK Unisba di kepala panel, jendela Tentang, peta, dan laporan."""
    from qgis.PyQt.QtGui import QPixmap
    from gdrc_landuse_sim.core import report
    from gdrc_landuse_sim.ui.dialogs import AboutDialog
    from qgis.PyQt.QtWidgets import QLabel
    plugin, _, _ = ready
    dock = plugin.dock
    assert len(dock.logos) == 2 and all(not w.pixmap().isNull() for w in dock.logos)
    assert "GDRC" in dock.logos[0].toolTip() and "PWK Unisba" in dock.logos[1].toolTip()
    pair = QPixmap(dock._logo())
    assert Path(dock._logo()).name == "logo_gdrc_pwk_transparent.png" and pair.width() > 3.5 * pair.height()
    assert dock.widget().minimumSizeHint().width() <= 485            # logo kedua tidak melebarkan panel (v0.9.0: 481)
    about = AboutDialog(str(dock.plugin_dir / "resources" / "logo_gdrc_pwk.png"), dock)
    assert any("PWK Unisba" in w.text() for w in about.findChildren(QLabel))
    about.deleteLater()
    dock.start_analysis()
    _wait_tasks()
    assert dock.state.result is not None
    docx = pytest.importorskip("docx")
    d = report.Doc()
    d.p("x")
    out = report.to_docx(d, "Judul", [], tmp_path / "r.docx", dock._logo())
    assert len(docx.Document(str(out)).inline_shapes) == 1
    shot(dock, "w_logo", 0, 900)
