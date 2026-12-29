"""Jendela pengunduh data: Google Earth Engine dan OpenStreetMap untuk wilayah studi terpilih."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsGeometry, QgsProject, QgsRasterLayer, QgsRectangle, QgsSettings
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import gee, osm
from ..core.drivers import DriverSpec
from ..core.harmonize import utm_epsg_for
from ..core.legend import Legend
from ..core.raster_io import bbox_coverage, read_grid
from ..i18n import current_lang, t
from ..qgis_utils import add_file_layer, apply_legend_style, log
from .aoi_tool import AoiPolygonTool
from .inputs import TITLE, CheckList, LayerPicker
from .tab_model import dspin
from .theme import QSS
from .widgets import fit_table_height, format_number, hint, make_table, primary_button, row, secondary_button, set_status

SET_PROJECT = "gdrc_lulc_prediction/gee_project"


def parse_years(text: str) -> list[int]:
    """'2017, 2020-2022' -> [2017, 2020, 2021, 2022]."""
    out: list[int] = []
    for part in re.split(r"[,;\s]+", text.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d{4})(?:-(\d{4}))?", part)
        if not m:
            raise ValueError(t(f"Tahun tidak dikenali: {part}", f"Year not recognised: {part}"))
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out += range(min(a, b), max(a, b) + 1)
    return sorted(set(out))


class FetchDialog(QDialog):
    def __init__(self, dock, start: str = "lulc", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent or dock)
        self.dock = dock
        self.tool: Optional[AoiPolygonTool] = None
        self.aoi: Optional[QgsGeometry] = None
        self.setWindowTitle(t("Unduh Data untuk Wilayah Studi", "Download Data for the Study Area"))
        self.setModal(False)
        self.resize(620, 760)
        self.setStyleSheet(QSS)
        lay = QVBoxLayout(self)
        # ------------------------------------------------------- wilayah
        lay.addWidget(QLabel("<b>" + t("1. Wilayah studi", "1. Study area") + "</b>"))
        self.b_map = secondary_button(t("Pakai Cakupan Peta Tab 1", "Use Tab 1 Map Extent"), t("Wilayah mengikuti peta tutupan lahan yang dimodelkan.", "The area follows the land cover map being modelled."))
        self.b_map.clicked.connect(self._follow_map)
        b_draw = secondary_button(t("Gambar Poligon di Peta", "Draw Polygon on Map"))
        b_canvas = secondary_button(t("Pakai Tampilan Peta", "Use Map View"))
        b_draw.clicked.connect(self._draw)
        b_canvas.clicked.connect(self._canvas)
        lay.addLayout(row(self.b_map, b_draw, b_canvas, None))
        self.pick = LayerPicker("polygon")
        b_layer = secondary_button(t("Pakai Layer", "Use Layer"), t("Semua poligon digabung. Bila ada seleksi, hanya yang terpilih.", "All polygons are merged. If there is a selection, only the selected ones."))
        b_layer.clicked.connect(self._layer)
        lay.addLayout(row(self.pick, b_layer))
        self.area = QLabel("")
        self.area.setWordWrap(True)
        lay.addWidget(self.area)
        lay.addWidget(QLabel("<b>" + t("2. Data", "2. Data") + "</b>"))
        tabs = QTabWidget()
        lay.addWidget(tabs, 1)

        # ------------------------------------------------------- GEE
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(hint(t("Memakai proyek Google Cloud Anda sendiri yang sudah mengaktifkan Earth Engine. Plugin hanya menyimpan ID proyek; token masuk disimpan oleh pustaka Google di komputer Anda.",
                           "Uses your own Google Cloud project with Earth Engine enabled. The plugin stores only the project ID; the sign-in token is kept by the Google library on your computer.")))
        f = QFormLayout()
        self.project = QLineEdit(str(QgsSettings().value(SET_PROJECT, "") or ""))
        self.project.setPlaceholderText(t("ID proyek, mis. ee-namaanda", "project ID, e.g. ee-yourname"))
        self.b_sign = secondary_button(t("Masuk ke Google", "Sign in to Google"))
        self.b_test = secondary_button(t("Uji Koneksi", "Test Connection"))
        self.b_sign.clicked.connect(self._sign_in)
        self.b_test.clicked.connect(self._test)
        f.addRow(t("ID proyek", "Project ID"), self.project)
        f.addRow("", row(self.b_sign, self.b_test, None))
        self.res = dspin(1, 5000, 10, 1, 10)
        self.match = QCheckBox(t("Samakan dengan grid peta T2 yang sudah dipilih di Tab 1", "Match the grid of the T2 map selected on Tab 1"))
        self.match.toggled.connect(lambda on: self.res.setEnabled(not on))
        f.addRow(t("Ukuran sel (m)", "Cell size (m)"), self.res)
        f.addRow("", self.match)
        self.clip = QCheckBox(t("Potong mengikuti poligon", "Clip to the polygon"))
        self.clip.setChecked(True)
        f.addRow("", self.clip)
        v.addLayout(f)
        self.tbl = make_table([t("Pilih", "Pick"), t("Dataset", "Dataset"), t("Tahun", "Years"), t("Tersedia", "Available")], editable=True, stretch_col=1)
        self.tbl.setRowCount(len(gee.DATASETS))
        for r, d in enumerate(gee.DATASETS):
            c = QTableWidgetItem("")
            c.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            c.setCheckState(Qt.CheckState.Unchecked)
            n = QTableWidgetItem(("" if d.group == "lulc" else t("Faktor: ", "Factor: ")) + d.title)
            n.setFlags(Qt.ItemFlag.ItemIsEnabled)
            n.setToolTip(d.asset + ("\n" + d.note if d.note else "") + "\n" + d.source)
            has = d.first_year is not None
            y = QTableWidgetItem({"esri_lulc": "2017, 2020, 2023"}.get(d.key, "2020, 2023" if d.key == "dynamic_world" else "2020") if has else "-")
            if not has:
                y.setFlags(Qt.ItemFlag.ItemIsEnabled)
            a = QTableWidgetItem(f"{d.first_year}-{d.last_year or t('kini', 'now')}" if has else "-")
            a.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for j, it in enumerate((c, n, y, a)):
                self.tbl.setItem(r, j, it)
        fit_table_height(self.tbl)
        v.addWidget(self.tbl)
        v.addWidget(hint(t("Tahun dipisah koma. Untuk pemodelan, pakai satu sumber tutupan lahan yang sama di semua tahun.", "Separate years with commas. For modelling, use the same land cover source for all years.")))
        self.b_gee = primary_button(t("Unduh dari Earth Engine", "Download from Earth Engine"))
        self.b_gee.clicked.connect(self._run_gee)
        v.addWidget(self.b_gee)
        tabs.addTab(self._scroll(w), "Google Earth Engine")

        # ------------------------------------------------------- OSM
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(hint(t("Data © kontributor OpenStreetMap (ODbL), kondisi terkini. Area unduhan diperluas 10% agar fitur di dekat batas ikut dihitung. Lapisan langsung ditambahkan sebagai faktor jarak.",
                           "Data © OpenStreetMap contributors (ODbL), current state. The download area is extended by 10% so features near the boundary count. Layers are added directly as distance factors.")))
        self.osm_area = QLabel("")
        self.osm_area.setWordWrap(True)
        v.addWidget(self.osm_area)
        self.osm_list = CheckList(rows=len(osm.LAYERS) + 1)
        self.osm_list.set_items([(k, osm.layer_title(k)) for k in osm.LAYERS], ["roads", "rivers", "towns"])
        v.addWidget(self.osm_list)
        self.b_osm = primary_button(t("Unduh dari OpenStreetMap", "Download from OpenStreetMap"))
        self.b_osm.clicked.connect(self._run_osm)
        v.addWidget(self.b_osm)
        v.addStretch(1)
        tabs.addTab(w, "OpenStreetMap")
        tabs.setCurrentIndex(1 if start == "factors" else 0)
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        g = dock.state.config.aoi_geojson
        if g:
            self._from_geojson(g)
        elif self.map_bounds():
            self._follow_map()
        self._show_area()

    @staticmethod
    def _scroll(w: QWidget) -> QScrollArea:
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setFrameShape(QFrame.Shape.NoFrame)
        s.setWidget(w)
        return s

    # ================================================================== wilayah
    def _to_wgs(self, g: QgsGeometry, crs) -> QgsGeometry:
        out = QgsGeometry(g)
        out.transform(QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem("EPSG:4326"), QgsProject.instance()))
        return out

    def set_aoi(self, g: QgsGeometry, crs) -> None:
        self.aoi = self._to_wgs(g, crs)
        self.dock.state.config.aoi_geojson = self.aoi.asJson(7)
        self._show_area()

    def map_bounds(self) -> Optional[tuple[float, float, float, float]]:
        """Batas lon/lat peta tutupan lahan yang dimodelkan: T2 (atau T1/T0) di Tab 1, atau hasil analisis terakhir."""
        cfg, res = self.dock.collect_config(), self.dock.state.result
        paths = [cfg.input(r).path for r in ("T2", "T1", "T0")] + ([res.harmonized[res.roles[-1]]] if res is not None else [])
        for p in paths:
            if p and Path(p).exists():
                try:
                    b = read_grid(p).lonlat_bounds()
                except Exception as exc:  # noqa: BLE001
                    log(f"Bounds not read: {p}: {exc}", "Warning")
                    b = None
                if b is not None:
                    return b
        return None

    def _follow_map(self) -> None:
        b = self.map_bounds()
        if b is None:
            QMessageBox.warning(self, TITLE, t("Pilih peta tutupan lahan di Tab 1 dulu.", "Select a land cover map on Tab 1 first."))
            return
        self.aoi = QgsGeometry.fromRect(QgsRectangle(*b))
        self.dock.state.config.aoi_geojson = ""        # tidak disimpan: selalu mengikuti peta yang aktif
        self._show_area()

    def map_share(self) -> Optional[float]:
        """Bagian peta tutupan lahan yang tertutup wilayah terpilih (0-1); None bila belum ada peta atau wilayah."""
        b = self.map_bounds()
        return None if b is None or self.aoi is None or self.aoi.isEmpty() else bbox_coverage(self.bbox(), b)

    def osm_bbox(self) -> tuple[float, float, float, float]:
        """Area unduhan OSM. Faktor jarak harus menutup peta yang dimodelkan, jadi peta itu selalu ikut tercakup."""
        m = self.map_bounds()
        if m is None:
            return self.bbox()
        if self.map_share() < 0.95:
            return m
        a = self.bbox()
        return min(a[0], m[0]), min(a[1], m[1]), max(a[2], m[2]), max(a[3], m[3])

    def _from_geojson(self, text: str) -> None:
        from osgeo import ogr
        o = ogr.CreateGeometryFromJson(text)
        if o is not None:
            self.aoi = QgsGeometry.fromWkt(o.ExportToWkt())

    def _show_area(self) -> None:
        self.osm_area.setText("")
        if self.aoi is None or self.aoi.isEmpty():
            set_status(self.area, t("Belum ada wilayah studi.", "No study area yet."), "warn")
            return
        epsg = self.epsg()
        g = QgsGeometry(self.aoi)
        g.transform(QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:4326"), QgsCoordinateReferenceSystem(f"EPSG:{epsg}"), QgsProject.instance()))
        km2 = g.area() / 1e6
        text = t(f"Wilayah studi: {format_number(km2, 1)} km², CRS kerja EPSG:{epsg}.", f"Study area: {format_number(km2, 1)} km², working CRS EPSG:{epsg}.")
        share = self.map_share()
        if share is None or share >= 0.95:
            set_status(self.area, text, "ok")
            if share is not None:
                set_status(self.osm_area, t("Area unduhan menutupi seluruh peta di Tab 1.", "The download area covers the whole map on Tab 1."), "ok")
            return
        set_status(self.area, text + " " + t(f"Perhatian: hanya menutupi {100 * share:.0f}% peta di Tab 1.", f"Note: it covers only {100 * share:.0f}% of the map on Tab 1."), "warn")
        set_status(self.osm_area, t("Wilayah terpilih tidak menutupi peta di Tab 1, jadi unduhan OSM memakai cakupan peta itu.",
                                    "The selected area does not cover the map on Tab 1, so the OSM download uses the extent of that map."), "warn")

    def bbox(self) -> tuple[float, float, float, float]:
        b = self.aoi.boundingBox()
        return b.xMinimum(), b.yMinimum(), b.xMaximum(), b.yMaximum()

    def epsg(self) -> int:
        cfg = self.dock.collect_config()
        if cfg.target_epsg:
            return int(cfg.target_epsg)
        c = self.aoi.boundingBox().center()
        return utm_epsg_for(c.x(), c.y())

    def _draw(self) -> None:
        canvas = self.dock.iface.mapCanvas()
        self.tool = AoiPolygonTool(canvas)
        prev = canvas.mapTool()

        def done(g=None):
            canvas.setMapTool(prev) if prev is not None else canvas.unsetMapTool(self.tool)
            if g is not None:
                self.set_aoi(g, canvas.mapSettings().destinationCrs())
            self.show()
            self.raise_()
        self.tool.finished.connect(done)
        self.tool.aborted.connect(done)
        canvas.setMapTool(self.tool)
        self.hide()
        self.dock.push_message(t("Klik titik-titik batas wilayah, klik kanan untuk selesai, Esc untuk batal.", "Click the boundary points, right-click to finish, Esc to cancel."), "Info", 10)

    def _canvas(self) -> None:
        c = self.dock.iface.mapCanvas()
        self.set_aoi(QgsGeometry.fromRect(c.extent()), c.mapSettings().destinationCrs())

    def _layer(self) -> None:
        lyr = self.pick.layer()
        if lyr is None:
            return
        fs = lyr.selectedFeatures() or list(lyr.getFeatures())
        gs = [f.geometry() for f in fs if not f.geometry().isEmpty()]
        if not gs:
            return
        self.set_aoi(QgsGeometry.unaryUnion(gs), lyr.crs())

    def _ready(self) -> Optional[str]:
        """Folder keluaran bila wilayah dan folder sudah siap."""
        if self.aoi is None or self.aoi.isEmpty():
            QMessageBox.warning(self, TITLE, t("Tentukan wilayah studi dulu.", "Set the study area first."))
            return None
        out = self.dock.tab_data.out_dir.filePath()
        if not out:
            QMessageBox.warning(self, TITLE, t("Pilih folder keluaran di Tab 1 dulu. Data unduhan disimpan di sana.", "Select the output folder on Tab 1 first. Downloaded data is stored there."))
            return None
        return str(Path(out) / "downloads")

    def _busy(self, text: str) -> None:
        set_status(self.msg, text, "")

    def set_busy(self, busy: bool) -> None:
        for b in (self.b_gee, self.b_osm, self.b_sign, self.b_test):
            b.setEnabled(not busy)

    # ================================================================== GEE
    def _remember(self) -> str:
        p = self.project.text().strip()
        QgsSettings().setValue(SET_PROJECT, p)
        return p

    def _sign_in(self) -> None:
        p = self._remember()
        self._busy(t("Peramban dibuka. Selesaikan persetujuan Google di sana (batas 5 menit).", "Your browser opened. Finish the Google sign-in there (5 minute limit)."))

        def fn(prog, cancel):
            gee.sign_in()
            if p:
                gee.connect(p)
        self.dock.start_task(t("Masuk ke Google Earth Engine", "Signing in to Google Earth Engine"), fn, lambda _: set_status(self.msg, t("Berhasil masuk.", "Signed in."), "ok"))

    def _test(self) -> None:
        p = self._remember()
        self.dock.start_task(t("Menguji koneksi Earth Engine", "Testing the Earth Engine connection"), lambda prog, c: gee.connect(p), lambda _: set_status(self.msg, t("Koneksi berhasil.", "Connection works."), "ok"))

    def jobs(self) -> list[tuple[str, Optional[int]]]:
        out = []
        for r, d in enumerate(gee.DATASETS):
            if self.tbl.item(r, 0).checkState() != Qt.CheckState.Checked:
                continue
            if d.first_year is None:
                out.append((d.key, None))
                continue
            ys = parse_years(self.tbl.item(r, 2).text())
            bad = [y for y in ys if y < d.first_year or (d.last_year and y > d.last_year)]
            if bad or not ys:
                raise ValueError(t(f"{d.title}: tahun {bad or '(kosong)'} di luar {d.first_year}-{d.last_year or 'kini'}.", f"{d.title}: year {bad or '(empty)'} outside {d.first_year}-{d.last_year or 'now'}."))
            out += [(d.key, y) for y in ys]
        return out

    def _run_gee(self) -> None:
        folder = self._ready()
        if not folder:
            return
        try:
            jobs = self.jobs()
            if not jobs:
                raise ValueError(t("Centang minimal satu dataset.", "Tick at least one dataset."))
            ref = self.dock.collect_config().input("T2").path if self.match.isChecked() else ""
            if self.match.isChecked() and not ref:
                raise ValueError(t("Peta T2 belum dipilih di Tab 1.", "No T2 map is selected on Tab 1."))
            share = self.map_share()
            low = share is not None and share < 0.5
            if ref and low:
                raise ValueError(t(f"Wilayah studi hanya menutupi {100 * share:.0f}% peta di Tab 1, sehingga hasil unduhan akan kosong. Klik 'Pakai Cakupan Peta Tab 1', atau matikan penyamaan grid.",
                                   f"The study area covers only {100 * share:.0f}% of the map on Tab 1, so the download would be mostly empty. Click 'Use Tab 1 Map Extent', or switch off grid matching."))
            grid = gee.grid_from_reference(ref) if ref else gee.grid_for_bbox(self.bbox(), self.epsg(), self.res.value())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, TITLE, str(exc))
            return
        mb = sum(gee.estimate(grid, gee.BY_KEY[k])[1] for k, _ in jobs)
        if mb > 1500 and QMessageBox.question(self, TITLE, t(f"Unduhan ini sekitar {format_number(mb, 0)} MB sebelum kompresi. Lanjutkan?", f"This download is about {format_number(mb, 0)} MB uncompressed. Continue?")) != QMessageBox.StandardButton.Yes:
            return
        if low and not any(gee.BY_KEY[k].categorical for k, _ in jobs) and QMessageBox.question(self, TITLE, t(
                f"Wilayah studi hanya menutupi {100 * share:.0f}% peta di Tab 1. Faktor dari wilayah lain tidak dapat dipakai untuk peta itu. Tetap unduh?",
                f"The study area covers only {100 * share:.0f}% of the map on Tab 1. Factors from another area cannot be used with that map. Download anyway?")) != QMessageBox.StandardButton.Yes:
            return
        project, aoi, clip, res = self._remember(), json.loads(self.aoi.asJson(7)), self.clip.isChecked(), abs(grid.geotransform[1])

        def fn(prog, cancel):
            prog(1, t("Menghubungkan ke Earth Engine", "Connecting to Earth Engine"))
            gee.connect(project)
            out = []
            for i, (k, y) in enumerate(jobs):
                if cancel():
                    break
                p = Path(folder) / f"{k}{'_' + str(y) if y else ''}_{res:g}m.tif"
                got = gee.download(k, y, aoi, grid, str(p), clip, lambda f, m, i=i: prog(100 * (i + f) / len(jobs), m), cancel)
                if got:
                    out.append((k, y, got))
            return out
        self._busy(t("Mengunduh. Kemajuan terlihat di panel plugin.", "Downloading. Progress is shown in the plugin panel."))
        self.dock.start_task(t("Mengunduh dari Earth Engine", "Downloading from Earth Engine"), fn, self._gee_done)

    def _gee_done(self, files: list) -> None:
        """Muat layer; peta tutupan lahan mengisi T0/T1/T2, sisanya menjadi faktor pendorong."""
        lulc, drivers = {}, []
        for k, y, p in files:
            d = gee.BY_KEY[k]
            nm = f"{d.title} {y or ''}".strip()
            lyr = QgsRasterLayer(p, nm)
            if not lyr.isValid():
                continue
            if d.categorical:
                apply_legend_style(lyr, Legend.from_preset(d.legend, current_lang()))
                lulc.setdefault(k, []).append((y, lyr))
            else:
                drivers.append(DriverSpec(t("Kemiringan", "Slope") if k == "dem" else nm, d.driver_kind, p, func=d.func, source=d.source))
            QgsProject.instance().addMapLayer(lyr)
        msg = [t(f"{len(files)} berkas diunduh.", f"{len(files)} file(s) downloaded.")]
        for k, items in lulc.items():
            if len(items) >= 2:
                self.dock.tab_data.use_downloaded(sorted(items, key=lambda x: x[0]), gee.BY_KEY[k].legend)
                if not self.dock.tab_report.f["lulc_source"].text():
                    self.dock.tab_report.f["lulc_source"].setText(gee.BY_KEY[k].title)
                msg.append(t(f"Peta {gee.BY_KEY[k].title} mengisi Tab 1.", f"{gee.BY_KEY[k].title} maps were placed on Tab 1."))
                break
        if drivers:
            self.dock.tab_factors.add_specs(drivers)
            msg.append(t(f"{len(drivers)} faktor ditambahkan di Tab 2.", f"{len(drivers)} factor(s) added on Tab 2."))
        set_status(self.msg, " ".join(msg), "ok")

    # ================================================================== OSM
    def _run_osm(self) -> None:
        folder = self._ready()
        keys = self.osm_list.checked()
        if not folder or not keys:
            return
        self._show_area()
        bbox = self.osm_bbox()
        self._busy(t("Meminta data dari server Overpass. Dapat memakan waktu beberapa menit.", "Requesting data from the Overpass server. This can take a few minutes."))
        self.dock.start_task(t("Mengunduh OpenStreetMap", "Downloading OpenStreetMap"), lambda prog, c: osm.download(keys, bbox, folder, progress=lambda f, m: prog(100 * f, m)), self._osm_done)

    def _osm_done(self, res: dict) -> None:
        tab = self.dock.tab_factors
        specs, empty, dropped = [], [], []
        for k, (p, n) in res.items():
            title = osm.layer_title(k)
            old = [s for s in tab.drivers if s.kind == "distance" and osm.file_key(s.path) == k]
            self._drop_old_layers(k)
            if not n:                    # faktor lama lapisan ini menunjuk data yang sudah tidak berlaku
                empty.append(title)
                for s in old:
                    tab.drivers.remove(s)
                    dropped.append(s.name)
                continue
            add_file_layer(p, f"OSM {title}")
            for s in old:                # nama, fungsi, dan bobot yang sudah diatur pengguna dipertahankan
                s.path = p
            specs += old or [DriverSpec(t("Jarak ke ", "Distance to ") + title.lower(), "distance", p, func="linear_dec", source="OpenStreetMap")]
            cal = self.dock.state.config.calibration
            if old and cal and self.dock.collect_config().potential != "none":
                cal["signature"] = ""    # isi berkas berganti walau namanya sama: kalibrasi lama tidak berlaku
        tab.add_specs(specs)
        msg = [t(f"{len(specs)} faktor jarak siap di Tab 2.", f"{len(specs)} distance factor(s) ready on Tab 2.")]
        if empty:
            msg.append(t("Tidak ditemukan di wilayah ini: ", "Not found in this area: ") + ", ".join(empty) + ".")
        if dropped:
            msg.append(t("Faktor lama yang dihapus: ", "Old factors removed: ") + ", ".join(dropped) + ".")
        set_status(self.msg, " ".join(msg), "warn" if dropped or not specs else "ok")

    @staticmethod
    def _drop_old_layers(key: str) -> None:
        """Lepas layer OSM unduhan sebelumnya dari proyek QGIS agar tidak tertukar dengan yang baru."""
        project = QgsProject.instance()
        ids = [i for i, lyr in project.mapLayers().items() if lyr.name().startswith("OSM ") and osm.file_key(lyr.source()) == key]
        if ids:
            project.removeMapLayers(ids)
