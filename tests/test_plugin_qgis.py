"""Uji integrasi di QGIS (offscreen): muat plugin, buka dock, jalankan analysis task, proyeksi."""
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

qgis = pytest.importorskip("qgis")
from qgis.core import QgsApplication, QgsProject, QgsRasterLayer  # noqa: E402
from qgis.testing import start_app  # noqa: E402
from qgis.testing.mocked import get_iface  # noqa: E402

from conftest import make_raster, synthetic_series  # noqa: E402

APP = start_app()


@pytest.fixture
def iface():
    i = get_iface()
    return i


def _wait_tasks(timeout=120):
    tm = QgsApplication.taskManager()
    t0 = time.time()
    while tm.countActiveTasks() > 0 and time.time() - t0 < timeout:
        QgsApplication.processEvents()
        time.sleep(0.05)
    for _ in range(20):
        QgsApplication.processEvents()


def test_plugin_end_to_end(tmp_path, iface):
    from gdrc_landuse_sim import classFactory
    from gdrc_landuse_sim.i18n import set_lang

    set_lang("en")
    maps = synthetic_series(h=200, w=260)
    paths = {}
    for role, y, m in zip(("T0", "T1", "T2"), (2010, 2015, 2020), maps):
        paths[role] = make_raster(tmp_path / f"lulc_{y}.tif", m, nodata=255)
        QgsProject.instance().addMapLayer(QgsRasterLayer(paths[role], f"lulc_{y}"))

    plugin = classFactory(iface)
    plugin.initGui()
    plugin.run()
    dock = plugin.dock
    assert dock is not None
    assert dock.tab_data.btn_run.text() == "Run Change Analysis"
    assert dock.windowTitle() == "GDRC Landuse/Landcover Prediction"
    tab = dock.tab_data
    # pilih layer -> tahun terisi otomatis dari nama
    for role in ("T0", "T1", "T2"):
        lyr = QgsProject.instance().mapLayersByName(f"lulc_{ {'T0': 2010, 'T1': 2015, 'T2': 2020}[role]}")[0]
        tab.combos[role].setLayer(lyr)
    assert tab.years["T1"].value() == 2015
    assert tab.legend_table.rowCount() == 4  # legenda terisi otomatis
    tab.out_dir.setFilePath(str(tmp_path / "out"))
    tab.check_alignment()
    assert tab.align_table.rowCount() == 3

    dock.start_analysis()
    _wait_tasks()
    assert dock.state.result is not None, dock.status.toolTip()
    res = dock.state.result
    assert res.years == [2010, 2015, 2020]
    assert tab.c_res.isVisibleTo(tab)
    assert tab.area_table.rowCount() == 5
    # layer hasil dimuat
    names = [lyr.name() for lyr in QgsProject.instance().mapLayers().values()]
    assert any(n.startswith("LULC 2020") for n in names)
    assert (Path(res.run_dir) / "tables" / "area_by_class.csv").exists()
    assert res.run_dir.endswith("_analysis")

    dock.tab_sim.target.setValue(2040)
    dock.tab_sim.step.setValue(5)
    dock.run_projection()
    assert dock.state.projection is not None
    assert dock.state.projection.years == [2025, 2030, 2035, 2040]
    assert dock.tab_results.tables.count() >= 5

    # simpan & buka proyek
    cfg = dock.collect_config()
    p = cfg.save(tmp_path / "uji")
    from gdrc_landuse_sim.core.project import ProjectConfig
    assert ProjectConfig.load(p).input("T2").year == 2020

    # screenshot dock untuk pemeriksaan visual
    dock.resize(470, 1100)
    dock.widget().resize(470, 1100)
    shot = Path(os.environ.get("GDRC_SHOT_DIR", tmp_path))
    dock.widget().grab().save(str(shot / "dock_tab1.png"))
    dock.tabs.setCurrentIndex(3)
    dock.widget().grab().save(str(shot / "dock_tab4.png"))
    dock.tabs.setCurrentIndex(1)
    dock.widget().grab().save(str(shot / "dock_tab2.png"))
    dock.tabs.setCurrentIndex(4)
    dock.widget().grab().save(str(shot / "dock_tab5.png"))

    # ganti bahasa -> dock dibangun ulang dengan state yang sama
    assert dock.lang_buttons['en'].isChecked()
    dock.lang_buttons['id'].click()
    for _ in range(10):
        QgsApplication.processEvents()
    assert plugin.dock is not None and plugin.dock is not dock
    assert plugin.dock.state.result is not None
    plugin.dock.tabs.setCurrentIndex(0)
    plugin.dock.resize(470, 1100)
    plugin.dock.widget().resize(470, 1100)
    plugin.dock.widget().grab().save(str(shot / "dock_tab1_id.png"))
    assert plugin.dock.tab_sim.btn_project.text().startswith("Hitung")
    set_lang("en")
    plugin.unload()
    assert plugin.dock is None


def test_about_dialog_dependencies():
    from gdrc_landuse_sim.ui.dialogs import check_dependencies

    deps = {d["pip"]: d for d in check_dependencies()}
    assert deps["numpy"]["ok"] and deps["GDAL"]["ok"]


def test_diagnostic_report_contains_traceback():
    from gdrc_landuse_sim.ui.dialogs import diagnostic_report

    rep = diagnostic_report([{"pip": "scikit-learn", "error": "TypeError: x", "details": "Traceback ...\nTypeError: x"}])
    assert "Python:" in rep and "sys.path:" in rep and "===== scikit-learn =====" in rep and "Traceback" in rep


def test_qgis_python_executable_and_dialog():
    from gdrc_landuse_sim.ui.dialogs import AboutDialog, pip_command, qgis_python_executable

    py = qgis_python_executable()
    assert Path(py).exists()
    assert pip_command(["imageio"])[1:4] == ["-m", "pip", "install"]
    dlg = AboutDialog("")
    assert dlg is not None
