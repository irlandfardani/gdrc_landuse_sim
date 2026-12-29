"""Tab 1 - Peta tutupan lahan, harmonisasi, legenda, dan analisis perubahan."""
from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
from qgis.core import QgsCoordinateReferenceSystem
from qgis.gui import QgsColorButton, QgsFileWidget, QgsMapLayerComboBox, QgsProjectionSelectionWidget
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QMessageBox,
    QSpinBox,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..compat import crs_not_set_option, file_widget_get_directory, raster_layer_filter
from ..core.harmonize import check_alignment
from ..core.legend import PRESETS, LandClass, Legend
from ..core.project import ProjectConfig
from ..core.raster_io import unique_values
from ..core.runner import AnalysisResult
from ..i18n import current_lang, t
from ..qgis_utils import ensure_raster_layer, layer_path, log
from .widgets import (
    Card,
    ImageGrid,
    badge,
    fill_table,
    format_number,
    hint,
    make_table,
    primary_button,
    row,
    secondary_button,
    set_badge,
)

YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20[0-9]\d|2100)(?!\d)")


class DataTab(QWidget):
    run_requested = pyqtSignal()
    load_maps_requested = pyqtSignal()
    open_run_requested = pyqtSignal()

    def __init__(self, dock, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dock = dock
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # ---------------------------------------------------------- peta tutupan lahan
        c_in = Card(t("1. Peta Tutupan Lahan", "1. Land Cover Maps"),
                    t("Minimal dua peta (T1 dan T2) dari tahun berbeda. T0 opsional untuk kalibrasi temporal penuh "
                      "(T0→T1 memprediksi T2).",
                      "At least two maps (T1 and T2) from different years. T0 is optional for full temporal "
                      "calibration (T0→T1 predicts T2)."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        grid.addWidget(hint(t("Peta", "Map")), 0, 1)
        grid.addWidget(hint(t("Tahun", "Year")), 0, 2)
        self.combos: dict[str, QgsMapLayerComboBox] = {}
        self.years: dict[str, QSpinBox] = {}
        specs = [
            ("T0", t("T0 (opsional)", "T0 (optional)"), t("Peta tahun paling awal, untuk kalibrasi.", "Earliest map, for calibration.")),
            ("T1", t("T1 (wajib)", "T1 (required)"), t("Peta tahun awal periode transisi.", "Start of the transition period.")),
            ("T2", t("T2 (wajib)", "T2 (required)"), t("Peta tahun dasar; juga grid acuan.", "Base-year map; also the reference grid.")),
        ]
        for i, (role, label, tip) in enumerate(specs, start=1):
            lab = QLabel(label)
            lab.setToolTip(tip)
            combo = QgsMapLayerComboBox()
            combo.setFilters(raster_layer_filter())
            try:
                combo.setAllowEmptyLayer(True, t("(pilih raster)", "(select raster)"))
            except TypeError:
                combo.setAllowEmptyLayer(True)
            combo.setLayer(None)
            combo.setToolTip(tip)
            spin = QSpinBox()
            spin.setRange(0, 2100)
            spin.setSpecialValueText("—")
            spin.setValue(0)
            spin.setFixedWidth(72)
            browse = QToolButton()
            browse.setText("…")
            browse.setToolTip(t("Tambah raster dari berkas", "Add raster from file"))
            browse.clicked.connect(lambda _=False, r=role: self._browse(r))
            combo.layerChanged.connect(lambda lyr, r=role: self._on_layer_changed(r, lyr))
            grid.addWidget(lab, i, 0)
            grid.addWidget(combo, i, 1)
            grid.addWidget(spin, i, 2)
            grid.addWidget(browse, i, 3)
            self.combos[role] = combo
            self.years[role] = spin
        grid.setColumnStretch(1, 1)
        c_in.add(grid)
        self.b_fetch = secondary_button(t("Unduh dari Earth Engine…", "Download from Earth Engine…"),
                                        t("Esri Land Cover, Dynamic World, atau ESA WorldCover untuk wilayah pilihan Anda",
                                          "Esri Land Cover, Dynamic World or ESA WorldCover for an area you choose"))
        self.b_fetch.clicked.connect(lambda: self.dock.open_fetcher("lulc"))
        c_in.add(row(self.b_fetch, None))
        lay.addWidget(c_in)

        # ---------------------------------------------------------- grid kerja
        c_grid = Card(t("2. Grid Kerja & Harmonisasi", "2. Working Grid & Harmonization"),
                      t("Semua peta disamakan ke grid T2 (CRS, resolusi, extent). CRS geografis otomatis "
                        "diproyeksikan ke UTM agar luas dalam meter persegi benar.",
                        "All maps are aligned to the T2 grid (CRS, resolution, extent). Geographic CRS is "
                        "automatically projected to UTM so areas are in square metres."))
        g2 = QGridLayout()
        g2.addWidget(QLabel(t("CRS kerja", "Working CRS")), 0, 0)
        self.crs = QgsProjectionSelectionWidget()
        try:
            self.crs.setOptionVisible(crs_not_set_option(), True)
            self.crs.setNotSetText(t("Ikuti T2 (UTM otomatis bila geografis)", "Follow T2 (auto UTM if geographic)"))
        except Exception as exc:  # noqa: BLE001
            log(f"CRS selector without the 'not set' option: {exc}", "Warning")
        self.crs.setCrs(QgsCoordinateReferenceSystem())
        g2.addWidget(self.crs, 0, 1)
        g2.addWidget(QLabel(t("Resolusi", "Resolution")), 1, 0)
        self.res = QDoubleSpinBox()
        self.res.setRange(0, 100000)
        self.res.setDecimals(2)
        self.res.setSpecialValueText(t("Ikuti T2", "Follow T2"))
        self.res.setSuffix(" m")
        self.res.setToolTip(t("Ukuran piksel kerja. Kosong (0) = ikuti resolusi T2.",
                              "Working pixel size. Empty (0) = follow T2 resolution."))
        g2.addWidget(self.res, 1, 1)
        g2.setColumnStretch(1, 1)
        c_grid.add(g2)
        self.btn_check = secondary_button(t("Periksa Keselarasan", "Check Alignment"))
        self.btn_check.clicked.connect(self.check_alignment)
        self.align_badge = badge("", "ok")
        self.align_badge.setVisible(False)
        c_grid.add(row(self.btn_check, self.align_badge, None))
        self.align_table = make_table([t("Peta", "Map"), "CRS", t("Resolusi", "Resolution"), t("Ukuran", "Size"),
                                       "NoData", "Status"], stretch_col=5)
        self.align_table.setVisible(False)
        c_grid.add(self.align_table)
        self.align_note = hint("")
        self.align_note.setVisible(False)
        c_grid.add(self.align_note)
        lay.addWidget(c_grid)

        # ---------------------------------------------------------- legenda
        c_leg = Card(t("3. Legenda Kelas", "3. Class Legend"),
                     t("Samakan kode, nama, dan warna kelas untuk semua tahun. Nama dan warna dipakai di peta, "
                       "grafik, tabel, dan laporan.",
                       "Unify class codes, names and colours across years. They are used in maps, charts, "
                       "tables and reports."))
        self.preset = QComboBox()
        self.preset.addItem(t("Umum (baca dari raster)", "Generic (read from raster)"), "")
        for key, p in PRESETS.items():
            self.preset.addItem(p["label"][current_lang()], key)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.btn_read = secondary_button(t("Baca Kelas dari Raster", "Read Classes from Rasters"))
        self.btn_read.clicked.connect(self.read_classes)
        c_leg.add(row(QLabel(t("Preset", "Preset")), self.preset, stretch_last=False))
        c_leg.add(row(self.btn_read, None))
        self.legend_table = make_table([t("Kode", "Code"), t("Nama Kelas", "Class Name"), t("Warna", "Colour"),
                                        t("Asli", "Source"), t("Dihitung", "Include")],
                                       editable=True, stretch_col=1)
        hdr_item = self.legend_table.horizontalHeaderItem(3)
        hdr_item.setToolTip(t("Kode asli di raster yang dipetakan ke kode urut (pisahkan koma). Kosong = sama dengan Kode.",
                              "Original raster value(s) mapped to the sequential code (comma separated). Empty = same as Code."))
        self.legend_table.horizontalHeaderItem(4).setToolTip(
            t("Hilangkan centang untuk kelas yang bukan tutupan lahan (mis. awan, salju). Selnya dikeluarkan dari "
              "perhitungan seperti NoData.",
              "Untick classes that are not land cover (e.g. clouds, snow). Their cells are excluded from the "
              "calculation like NoData."))
        self.legend_table.setMinimumHeight(120)
        self.legend_table.itemChanged.connect(lambda *_: self.dock.legend_changed())
        c_leg.add(self.legend_table)
        b_add = secondary_button("+", t("Tambah kelas (mis. emerging land use)", "Add class (e.g. emerging land use)"))
        b_del = secondary_button("−", t("Hapus kelas terpilih", "Remove selected class"))
        b_add.setFixedWidth(34)
        b_del.setFixedWidth(34)
        b_add.clicked.connect(lambda: self._add_legend_row(LandClass(self._next_code(), t("Kelas baru", "New class"),
                                                                     "#7f7f7f")))
        b_del.clicked.connect(self._remove_legend_rows)
        b_load = secondary_button(t("Muat…", "Load…"))
        b_save = secondary_button(t("Simpan…", "Save…"))
        b_load.clicked.connect(self._load_legend)
        b_save.clicked.connect(self._save_legend)
        c_leg.add(row(b_add, b_del, None, b_load, b_save))
        lay.addWidget(c_leg)

        # ---------------------------------------------------------- keluaran
        c_out = Card(t("4. Folder Keluaran", "4. Output Folder"),
                     t("Setiap run disimpan di subfolder runs/<tanggal_waktu>/ beserta konfigurasi lengkapnya.",
                       "Each run is stored in runs/<date_time>/ together with its full configuration."))
        self.out_dir = QgsFileWidget()
        self.out_dir.setStorageMode(file_widget_get_directory())
        self.out_dir.setDialogTitle(t("Pilih folder keluaran", "Select output folder"))
        c_out.add(self.out_dir)
        lay.addWidget(c_out)

        self.btn_run = primary_button(t("Jalankan Analisis Perubahan", "Run Change Analysis"),
                                      t("Harmonisasi, luas per kelas, matriks transisi Markov, tabel, dan grafik.",
                                        "Harmonization, class areas, Markov transition matrix, tables and charts."))
        self.btn_run.clicked.connect(self.run_requested.emit)
        lay.addWidget(self.btn_run)

        # ---------------------------------------------------------- hasil
        self.c_res = Card(t("Hasil Analisis Perubahan", "Change Analysis Results"))
        self.res_summary = QLabel()
        self.res_summary.setWordWrap(True)
        self.res_summary.setTextFormat(Qt.TextFormat.RichText)
        self.c_res.add(self.res_summary)
        self.c_res.add(hint(t("Luas per kelas (ha)", "Area by class (ha)")))
        self.area_table = make_table([""])
        self.c_res.add(self.area_table)
        self.p_title = hint("")
        self.c_res.add(self.p_title)
        self.p_table = make_table([""])
        self.c_res.add(self.p_table)
        self.res_images = ImageGrid()
        self.c_res.add(self.res_images)
        b_open = secondary_button(t("Buka Folder Hasil", "Open Results Folder"))
        b_maps = secondary_button(t("Muat Peta ke QGIS", "Load Maps into QGIS"))
        b_open.clicked.connect(self.open_run_requested.emit)
        b_maps.clicked.connect(self.load_maps_requested.emit)
        self.c_res.add(row(b_open, b_maps, None))
        self.c_res.setVisible(False)
        lay.addWidget(self.c_res)
        lay.addStretch(1)

    # ================================================================== input
    def _browse(self, role: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, t("Pilih raster tutupan lahan", "Select land cover raster"), "",
            "Raster (*.tif *.tiff *.img *.asc *.vrt *.jp2);;" + t("Semua berkas", "All files") + " (*)")
        if not path:
            return
        lyr = ensure_raster_layer(path)
        if lyr is None:
            QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction", t("Raster tidak valid: ", "Invalid raster: ") + path)
            return
        self.combos[role].setLayer(lyr)

    def _on_layer_changed(self, role: str, layer) -> None:
        if layer is None:
            return
        m = YEAR_RE.findall(layer.name()) or YEAR_RE.findall(os.path.basename(layer_path(layer)))
        if m and self.years[role].value() == 0:
            self.years[role].setValue(int(m[-1]))
        if self.legend_table.rowCount() == 0 and role in ("T1", "T2"):
            # isi legenda otomatis saat peta pertama dipilih
            try:
                self.read_classes(silent=True)
            except Exception as exc:  # noqa: BLE001
                log(f"Classes not read automatically: {exc}", "Warning")

    def selected_paths(self) -> dict[str, str]:
        out = {}
        for role, combo in self.combos.items():
            lyr = combo.currentLayer()
            if lyr is not None:
                out[role] = layer_path(lyr)
        return out

    # ================================================================== keselarasan
    def check_alignment(self) -> None:
        paths = self.selected_paths()
        if "T2" not in paths or len(paths) < 2:
            self.dock.push_message(t("Pilih minimal peta T1 dan T2.", "Select at least T1 and T2."), "Warning")
            return
        try:
            rep = check_alignment(paths, "T2")
        except Exception as exc:  # noqa: BLE001
            self.dock.push_message(str(exc), "Critical")
            return
        rows = []
        for lc in rep.layers:
            r = lc.to_row()
            rows.append([lc.role, r["crs"].split(" ")[0], r["resolution"], r["size"], r["nodata"],
                         "OK" if lc.ok else t("Perlu harmonisasi: ", "Needs harmonization: ") + ", ".join(lc.issues)])
        fill_table(self.align_table, rows)
        self.align_table.setVisible(True)
        if rep.aligned and not rep.warnings:
            set_badge(self.align_badge, t("Selaras", "Aligned"), "ok")
        else:
            set_badge(self.align_badge, t("Akan diharmonisasi otomatis", "Will be harmonized automatically"), "warn")
        notes = list(rep.warnings)
        self.align_note.setText("\n".join(notes))
        self.align_note.setVisible(bool(notes))

    # ================================================================== legenda
    def _next_code(self) -> int:
        codes = [c.code for c in self._rows_as_classes(strict=False)]
        return (max(codes) + 1) if codes else 1

    def _add_legend_row(self, cls: LandClass) -> None:
        r = self.legend_table.rowCount()
        self.legend_table.insertRow(r)
        code = QTableWidgetItem(str(cls.code))
        code.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.legend_table.setItem(r, 0, code)
        self.legend_table.setItem(r, 1, QTableWidgetItem(cls.name))
        btn = QgsColorButton()
        btn.setColor(QColor(cls.color))
        btn.setAllowOpacity(False)
        btn.setShowMenu(False)
        btn.setFixedWidth(44)
        self.legend_table.setCellWidget(r, 2, btn)
        src = QTableWidgetItem(",".join(str(v) for v in cls.source_codes))
        src.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.legend_table.setItem(r, 3, src)
        inc = QTableWidgetItem("")
        inc.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
        inc.setCheckState(Qt.CheckState.Checked if cls.include else Qt.CheckState.Unchecked)
        self.legend_table.setItem(r, 4, inc)
        self._fit_legend()

    def use_downloaded(self, items: list, preset: str) -> None:
        """Isi T0/T1/T2 dari peta unduhan [(tahun, layer)] terurut; tiga tahun terakhir bila lebih."""
        items = items[-3:]
        roles = ("T0", "T1", "T2")[-len(items):]
        self.legend_table.setRowCount(0)
        self.preset.setCurrentIndex(max(0, self.preset.findData(preset)))
        for r in ("T0", "T1", "T2"):
            self.combos[r].setLayer(None)
            self.years[r].setValue(0)
        for r, (y, lyr) in zip(roles, items):
            self.combos[r].setLayer(lyr)
            self.years[r].setValue(int(y))
        self.read_classes()

    def _fit_legend(self) -> None:
        self.dock.legend_changed()
        self.legend_table.resizeRowsToContents()
        h = self.legend_table.horizontalHeader().height() + 6
        for r in range(min(self.legend_table.rowCount(), 12)):
            h += self.legend_table.rowHeight(r)
        self.legend_table.setMinimumHeight(max(120, h))
        self.legend_table.setMaximumHeight(max(120, h))

    def included_classes(self) -> list[tuple]:
        """[(kode, nama)] kelas yang dihitung; dipakai tab lain."""
        return [(c.code, c.name) for c in self._rows_as_classes(strict=False) if c.include]

    def set_busy(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)

    def _remove_legend_rows(self) -> None:
        rows = sorted({i.row() for i in self.legend_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.legend_table.removeRow(r)
        self._fit_legend()

    def _rows_as_classes(self, strict: bool = True) -> list[LandClass]:
        out = []
        for r in range(self.legend_table.rowCount()):
            code_item = self.legend_table.item(r, 0)
            name_item = self.legend_table.item(r, 1)
            btn = self.legend_table.cellWidget(r, 2)
            try:
                code = int(str(code_item.text()).strip())
            except Exception as exc:
                if strict:
                    raise ValueError(t(f"Kode kelas baris {r + 1} harus bilangan bulat.",
                                       f"Class code on row {r + 1} must be an integer.")) from exc
                continue
            name = name_item.text().strip() if name_item else ""
            color = btn.color().name() if btn else "#7f7f7f"
            src_item = self.legend_table.item(r, 3)
            src_txt = src_item.text().strip() if src_item else ""
            try:
                src = [int(v) for v in src_txt.replace(";", ",").split(",") if v.strip()]
            except ValueError as exc:
                if strict:
                    raise ValueError(t(f"Kode asli baris {r + 1} harus bilangan bulat dipisah koma.",
                                       f"Source codes on row {r + 1} must be comma-separated integers.")) from exc
                src = []
            inc_item = self.legend_table.item(r, 4)
            include = inc_item is None or inc_item.checkState() == Qt.CheckState.Checked
            out.append(LandClass(code, name or f"{t('Kelas', 'Class')} {code}", color, src, include))
        return out

    def legend(self) -> Legend:
        return Legend(self._rows_as_classes(strict=True))

    def set_legend(self, legend: Legend) -> None:
        self.legend_table.setRowCount(0)
        for c in legend.classes:
            self._add_legend_row(c)

    def read_classes(self, silent: bool = False) -> None:
        paths = self.selected_paths()
        if not paths:
            if not silent:
                self.dock.push_message(t("Pilih peta tutupan lahan dulu.", "Select land cover maps first."), "Warning")
            return
        found: set[int] = set()
        try:
            for p in paths.values():
                found.update(unique_values(p))
        except Exception as exc:  # noqa: BLE001
            if not silent:
                self.dock.push_message(str(exc), "Critical")
            return
        key = self.preset.currentData()
        try:
            current = Legend(self._rows_as_classes(strict=False))
        except ValueError:
            current = Legend()
        if key:
            base = Legend.from_preset(key, current_lang(), only_codes=found)
            merged = base.merged_with_codes(found, current_lang())
        else:
            merged = current.merged_with_codes(found, current_lang())
            if not current.classes:
                merged = Legend([c for c in merged.classes if set(c.raw_codes) & found])
        self._found_raw = found
        self.set_legend(merged)
        if not silent:
            self.dock.push_message(
                t(f"{len(found)} kelas ditemukan: ", f"{len(found)} classes found: ") + ", ".join(map(str, sorted(found))),
                "Info")

    def _apply_preset(self) -> None:
        key = self.preset.currentData()
        if not key:
            return
        found = getattr(self, "_found_raw", None)
        preset = Legend.from_preset(key, current_lang(), only_codes=found)
        if found:
            preset = preset.merged_with_codes(found, current_lang())
        self.set_legend(preset)

    def _load_legend(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, t("Muat legenda", "Load legend"), "", "JSON (*.json)")
        if path:
            try:
                self.set_legend(Legend.load_json(path))
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction", str(exc))

    def _save_legend(self) -> None:
        try:
            lg = self.legend()
        except ValueError as exc:
            QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction", str(exc))
            return
        path, _ = QFileDialog.getSaveFileName(self, t("Simpan legenda", "Save legend"), "legenda.json", "JSON (*.json)")
        if path:
            lg.save_json(path)

    # ================================================================== konfigurasi
    def to_config(self, cfg: ProjectConfig) -> ProjectConfig:
        paths = self.selected_paths()
        for role in ("T0", "T1", "T2"):
            cfg.set_input(role, paths.get(role, ""), self.years[role].value() if role in paths else 0)
        crs = self.crs.crs()
        cfg.target_epsg = None
        if crs.isValid():
            auth = crs.authid()
            if auth.upper().startswith("EPSG:"):
                cfg.target_epsg = int(auth.split(":")[1])
        cfg.resolution = self.res.value() or None
        cfg.output_dir = self.out_dir.filePath()
        try:
            cfg.legend = self.legend().to_dict()
        except ValueError:
            pass
        return cfg

    def from_config(self, cfg: ProjectConfig) -> None:
        for role in ("T0", "T1", "T2"):
            inp = cfg.input(role)
            lyr = ensure_raster_layer(inp.path) if inp.filled else None
            self.combos[role].setLayer(lyr)
            self.years[role].setValue(inp.year if inp.filled else 0)
        if cfg.target_epsg:
            self.crs.setCrs(QgsCoordinateReferenceSystem(f"EPSG:{cfg.target_epsg}"))
        else:
            self.crs.setCrs(QgsCoordinateReferenceSystem())
        self.res.setValue(cfg.resolution or 0)
        self.out_dir.setFilePath(cfg.output_dir or "")
        if cfg.legend and cfg.legend.get("classes"):
            self.set_legend(Legend.from_dict(cfg.legend))

    # ================================================================== hasil
    def show_result(self, res: AnalysisResult) -> None:
        names = res.names
        areas = np.array(res.areas_ha)
        main = res.main_period()
        a, b = main["from_year"], main["to_year"]
        s = main["summary"]
        net = np.array(s["net"])
        i_up, i_dn = int(np.argmax(net)), int(np.argmin(net))
        ch_pct = 100 * s["total_change"] / max(s["total"], 1e-9)
        lines = [
            f"<b>{t('Periode', 'Period')}:</b> {', '.join(map(str, res.years))} &nbsp; "
            f"<b>{t('Luas analisis', 'Analysed area')}:</b> {format_number(res.total_ha, 1)} ha",
            f"<b>{t('Perubahan', 'Change')} {a}–{b}:</b> {format_number(s['total_change'], 1)} ha "
            f"({format_number(ch_pct, 2)}% {t('wilayah', 'of area')})",
        ]
        if net[i_up] > 0:
            lines.append(f"▲ {t('Paling bertambah', 'Largest gain')}: <b>{names[i_up]}</b> "
                         f"+{format_number(net[i_up], 1)} ha")
        if net[i_dn] < 0:
            lines.append(f"▼ {t('Paling berkurang', 'Largest loss')}: <b>{names[i_dn]}</b> "
                         f"{format_number(net[i_dn], 1)} ha")
        if res.excluded_ha > 0:
            lines.append(f"<span style='color:#5B6B7C'>{t('Di luar analisis (NoData/tidak berlegenda)', 'Excluded (NoData/unlegended)')}: "
                         f"{format_number(res.excluded_ha, 1)} ha</span>")
        for e in getattr(res, "excluded_classes", []) or []:
            lines.append(f"<span style='color:#5B6B7C'>\u2298 {t('Tidak dimodelkan', 'Not modelled')}: "
                         f"<b>{e['name']}</b> {format_number(e['ha'], 2)} ha</span>")
        for w in res.warnings:
            lines.append(f"<span style='color:#8A5200'>⚠ {w}</span>")
        self.res_summary.setText("<br>".join(lines))

        hdr = [t("Kelas", "Class")] + [str(y) for y in res.years] + [f"Δ {a}–{b}"]
        self.area_table.setColumnCount(len(hdr))
        self.area_table.setHorizontalHeaderLabels(hdr)
        rows = [[nm] + [float(v) for v in areas[:, i]] + [float(areas[-1, i] - areas[-2, i])]
                for i, nm in enumerate(names)]
        rows.append([t("Total", "Total")] + [float(v) for v in areas.sum(axis=1)] + [0.0])
        fill_table(self.area_table, rows)

        P = np.array(main["P"])
        self.p_title.setText(t(f"Matriks probabilitas transisi {a}→{b} (baris = asal)",
                               f"Transition probability matrix {a}→{b} (rows = from)"))
        short = [nm if len(nm) <= 12 else nm[:11] + "…" for nm in names]
        self.p_table.setColumnCount(len(names) + 1)
        self.p_table.setHorizontalHeaderLabels([""] + short)
        fill_table(self.p_table, [[short[i]] + [float(v) for v in P[i]] for i in range(len(names))])

        wanted = [p for p in res.charts if os.path.basename(p).startswith(("01_", "03_", "04_"))]
        main_tag = f"{a}_{b}"
        wanted = [p for p in wanted if os.path.basename(p).startswith("01_") or main_tag in p]
        self.res_images.set_images(wanted)
        self.c_res.setVisible(True)
