"""Tab 2 - Faktor pendorong, pembatas, matriks konversi, RTRW, dan KRB."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from qgis.PyQt.QtCore import QEvent, Qt
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..compat import exec_dialog
from ..core import drivers as dv
from ..core.constraints import ConstraintSpec
from ..core.conversion import bans_from_config, dropped_edits, to_config
from ..core.fuzzy import function_label
from ..core.project import ProjectConfig
from ..core.simulation import guess_built
from ..core.spatial import is_raster_path, vector_fields, zone_values
from ..i18n import t
from .factor_dialogs import ConstraintDialog, DriverDialog
from .inputs import TITLE, CheckList, LayerPicker
from .widgets import Card, badge, fill_table, fit_table_height, hint, make_table, row, secondary_button, set_badge, set_status

# kata kunci zona RTRW -> golongan kelas; hanya usulan awal yang wajib diperiksa pengguna
PROTECT_WORDS = re.compile(r"lindung|konservasi|sempadan|cagar|taman nasional|mangrove|resapan|protected|conservation|forest reserve|\brth\b|suaka|badan air|sungai|danau", re.I)
BUILT_ZONES = re.compile(r"permukiman|perumahan|industri|perdagangan|jasa|perkotaan|kota|pariwisata|terminal|residential|industr|commercial|urban|transport|perkantoran|pertahanan", re.I)
FARM_ZONES = re.compile(r"pertanian|sawah|tegal|ladang|perkebunan|hortikultura|lp2b|kp2b|tanaman|agric|farm|crop|plantation|budi daya", re.I)
WATER_CLASS = re.compile(r"water|air\b|laut|sungai|danau|tambak|flooded|mangrove|wetland|snow", re.I)
FOREST_CLASS = re.compile(r"tree|forest|hutan|shrub|semak|grass|range|rumput|vegetation|vegetasi", re.I)
FARM_CLASS = re.compile(r"crop|sawah|tegal|ladang|kebun|pertanian|agric|farm|paddy", re.I)


def suggest_zone(zone: str, classes: list[tuple], built: Optional[int]) -> tuple[list[int], bool]:
    """Usulan (kelas yang sesuai, lindung?) dari nama zona."""
    water = [c for c, n in classes if WATER_CLASS.search(n)]
    forest = [c for c, n in classes if FOREST_CLASS.search(n)]
    farm = [c for c, n in classes if FARM_CLASS.search(n)]
    if PROTECT_WORDS.search(zone):
        return sorted(set(water + forest)), True
    if BUILT_ZONES.search(zone):
        return sorted({c for c, _ in classes}), False
    if FARM_ZONES.search(zone):
        return sorted(set(water + forest + farm)), False
    return [], False


class FactorsTab(QWidget):
    def __init__(self, dock, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dock = dock
        self.drivers: list[dv.DriverSpec] = []
        self.cons: list[ConstraintSpec] = []
        self._classes: list[tuple] = []
        self._bans: set = set()                     # {(asal, tujuan)} perubahan yang dilarang
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # ------------------------------------------------------- faktor
        c = Card(t("1. Faktor Pendorong", "1. Driving Factors"),
                 t("Faktor yang memengaruhi lokasi perubahan. Faktor dinamis dihitung ulang dari peta terbaru pada setiap langkah simulasi.",
                   "Factors that influence where change happens. Dynamic factors are recomputed from the latest map at every simulation step."))
        self.tbl_d = make_table([t("Nama", "Name"), t("Jenis", "Type"), t("Sumber", "Source"), t("Fungsi fuzzy", "Fuzzy function")])
        self.tbl_d.doubleClicked.connect(lambda *_: self.edit_driver())
        c.add(self.tbl_d)
        b_add = secondary_button(t("Tambah…", "Add…"))
        b_edit = secondary_button(t("Ubah…", "Edit…"))
        b_del = secondary_button(t("Hapus", "Remove"))
        b_add.clicked.connect(self.add_driver)
        b_edit.clicked.connect(self.edit_driver)
        b_del.clicked.connect(self.remove_driver)
        c.add(row(b_add, b_edit, b_del, None))
        self.b_quick = QToolButton()
        self.b_quick.setText(t("Faktor dari peta", "Factors from the maps"))
        self.b_quick.setToolTip(t("Tambah jarak ke setiap kelas dan kepadatan kelas terbangun, dihitung dari peta tutupan lahan", "Add distance to every class and built-up density, computed from the land cover maps"))
        self.b_quick.clicked.connect(self.add_from_maps)
        self.b_osm = secondary_button(t("Unduh dari OSM / GEE…", "Download from OSM / GEE…"))
        self.b_osm.clicked.connect(lambda: self.dock.open_fetcher("factors"))
        self.b_quick.setProperty("role", "secondary")
        self.b_diag = secondary_button(t("Uji Hubungan Faktor", "Test Factor Association"), t("Cramér's V dan VIF pada periode terakhir", "Cramér's V and VIF for the latest period"))
        self.b_diag.clicked.connect(self.run_diagnostics)
        c.add(row(self.b_quick, None))
        c.add(row(self.b_osm, None))
        c.add(row(self.b_diag, None))
        self.tbl_diag = make_table([t("Faktor", "Factor"), t("V tutupan lahan", "V land cover"), t("V perubahan", "V change"), "VIF", t("Catatan", "Note")])
        self.tbl_diag.setVisible(False)
        c.add(self.tbl_diag)
        lay.addWidget(c)

        # ------------------------------------------------------- pembatas
        c = Card(t("2. Pembatas Kawasan", "2. Area Constraints"),
                 t("Misalnya hutan lindung, kawasan konservasi, LP2B, sempadan. Hard melarang perubahan, Soft menekan peluangnya.",
                   "For example protected forest, conservation areas, protected farmland, buffers. Hard forbids change, Soft makes it less likely."))
        self.tbl_c = make_table([t("Nama", "Name"), "C", t("Zona", "Zones"), t("Berlaku untuk", "Applies to")])
        self.tbl_c.doubleClicked.connect(lambda *_: self.edit_constraint())
        c.add(self.tbl_c)
        b1, b2, b3 = secondary_button(t("Tambah…", "Add…")), secondary_button(t("Ubah…", "Edit…")), secondary_button(t("Hapus", "Remove"))
        b1.clicked.connect(self.add_constraint)
        b2.clicked.connect(self.edit_constraint)
        b3.clicked.connect(self.remove_constraint)
        c.add(row(b1, b2, b3, None))
        lay.addWidget(c)

        # ------------------------------------------------------- konversi
        c = Card(t("3. Matriks Konversi Antarkelas", "3. Class Conversion Matrix"),
                 t("1 = boleh berubah, 0 = dilarang. Baris = kelas asal, kolom = kelas tujuan. Klik dua kali sebuah sel untuk menggantinya.",
                   "1 = allowed to change, 0 = forbidden. Rows = from, columns = to. Double-click a cell to switch it."))
        self.tbl_e = make_table([""])
        self.tbl_e.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.tbl_e.horizontalHeader().setStretchLastSection(False)
        self.tbl_e.cellDoubleClicked.connect(lambda i, j: self._set_cell(i, j))
        self.tbl_e.installEventFilter(self)
        c.add(self.tbl_e)
        self.e_note = QLabel("")
        self.e_note.setWordWrap(True)
        c.add(self.e_note)
        b_free = secondary_button(t("Semua Boleh", "Allow All"), t("Isi semua sel dengan 1", "Set every cell to 1"))
        b_irr = secondary_button(t("Terbangun Tidak Kembali", "Built-up Irreversible"), t("Larang lahan terbangun berubah ke kelas lain", "Forbid built-up land from changing to other classes"))
        b_free.clicked.connect(self._allow_all)
        b_irr.clicked.connect(self._irreversible)
        c.add(row(b_free, b_irr, None))
        f = QFormLayout()
        self.built = QComboBox()
        self.built.setToolTip(t("Dipakai untuk contoh skenario, paparan KRB, dan ringkasan laporan", "Used for example scenarios, hazard exposure and report summaries"))
        f.addRow(t("Kelas lahan terbangun", "Built-up class"), self.built)
        c.add(f)
        lay.addWidget(c)

        # ------------------------------------------------------- RTRW
        c = Card(t("4. RTRW / RDTR (opsional)", "4. Spatial Plan (optional)"),
                 t("Dipakai untuk menilai kesesuaian hasil dan, bila diminta skenario, mengarahkan lokasi perubahan.",
                   "Used to assess conformity of the results and, if a scenario asks for it, to steer the location of change."))
        f = QFormLayout()
        self.z_layer = LayerPicker("any")
        self.z_field = QComboBox()
        self.z_source = QLineEdit()
        self.z_source.setPlaceholderText(t("mis. Perda RTRW No. 2 Tahun 2023", "e.g. regional spatial plan regulation, year"))
        f.addRow(t("Layer pola ruang", "Zoning layer"), self.z_layer)
        f.addRow(t("Kolom zona", "Zone field"), self.z_field)
        f.addRow(t("Sumber", "Source"), self.z_source)
        c.add(f)
        b_read = secondary_button(t("Baca Zona", "Read Zones"))
        b_read.clicked.connect(self.read_zones)
        self.z_badge = badge("", "warn")
        self.z_badge.setVisible(False)
        c.add(row(b_read, self.z_badge, None))
        self.tbl_z = make_table([t("Zona", "Zone"), t("Kelas yang sesuai", "Conforming classes"), t("Lindung", "Protected")], stretch_col=0)
        self.tbl_z.setVisible(False)
        c.add(self.tbl_z)
        self.z_hint = hint(t("Klik tombol kelas untuk mengubah. Usulan dibuat dari nama zona dan wajib diperiksa. Zona tanpa kelas tidak dinilai.",
                             "Click a class button to change it. Suggestions come from the zone names and must be checked. Zones without classes are not rated."))
        self.z_hint.setVisible(False)
        c.add(self.z_hint)
        self.z_layer.changed.connect(self._z_fields)
        lay.addWidget(c)

        # ------------------------------------------------------- KRB
        c = Card(t("5. Kawasan Rawan Bencana (opsional)", "5. Hazard Zones (optional)"),
                 t("Menghitung luas terbangun baru di dalam zona rawan.", "Measures new built-up area inside hazard zones."))
        f = QFormLayout()
        self.h_layer = LayerPicker("any")
        self.h_field = QComboBox()
        self.h_zones = CheckList(rows=5)
        f.addRow(t("Layer KRB", "Hazard layer"), self.h_layer)
        f.addRow(t("Kolom kelas bahaya", "Hazard class field"), self.h_field)
        f.addRow(t("Kelas yang dihitung", "Classes to include"), self.h_zones)
        c.add(f)
        self.h_layer.changed.connect(self._h_fields)
        self.h_field.currentIndexChanged.connect(self._h_zones)
        lay.addWidget(c)
        lay.addStretch(1)
        self._z_fields()
        self._h_fields()
        self._refresh()

    # ================================================================== kelas
    def set_classes(self, classes: list[tuple]) -> None:
        """Selaraskan matriks konversi dan pilihan kelas dengan legenda Tab 1."""
        if classes == self._classes:
            return
        built = self.built.currentData()
        self._classes = list(classes)
        self.built.clear()
        for c, n in classes:
            self.built.addItem(n, c)
        g = built if built in [c for c, _ in classes] else guess_built([c for c, _ in classes], [n for _, n in classes])
        self.built.setCurrentIndex(self.built.findData(g) if g is not None else -1)
        codes = {int(c) for c, _ in classes}
        self._bans = {k for k in self._bans if set(k) <= codes}
        self._build_matrix()
        self._refresh()

    # ---------------------------------------------------- matriks konversi
    def _build_matrix(self) -> None:
        names = [n if len(n) <= 12 else n[:11] + "…" for _, n in self._classes]
        self.tbl_e.setColumnCount(len(names) + 1)
        self.tbl_e.setHorizontalHeaderLabels([""] + names)
        self.tbl_e.setRowCount(len(names))
        for i, (_, n) in enumerate(self._classes):
            self.tbl_e.horizontalHeaderItem(i + 1).setToolTip(n)
            h = QTableWidgetItem(n)
            h.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tbl_e.setItem(i, 0, h)
            for j in range(len(names)):
                it = QTableWidgetItem("")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled if i == j else Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.tbl_e.setItem(i, j + 1, it)
        self.tbl_e.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._show_matrix()
        fit_table_height(self.tbl_e)

    def _show_matrix(self) -> None:
        for i, (a, n) in enumerate(self._classes):
            for j, (b, m) in enumerate(self._classes):
                it = self.tbl_e.item(i, j + 1)
                ban = (a, b) in self._bans
                it.setText("0" if ban else "1")
                it.setBackground(QColor("#E3EAF3" if a == b else "#F9D5D5" if ban else "#FFFFFF"))
                it.setToolTip(t("Kelas yang tetap selalu diperbolehkan.", "Staying in the same class is always allowed.") if a == b
                              else f"{n} → {m}: " + (t("dilarang", "forbidden") if ban else t("boleh", "allowed")))
        self.tbl_e.clearSelection()                 # warna pilihan akan menutupi warna sel
        k = len(self._bans)
        set_status(self.e_note, t(f"{k} perubahan dilarang.", f"{k} change(s) forbidden.") if k else t("Semua perubahan diperbolehkan.", "All changes are allowed."), "")

    def _set_cell(self, i: int, j: int, allowed: Optional[bool] = None) -> None:
        """Isi sel matriks dengan 1/0; tanpa ``allowed`` nilainya ditukar."""
        j -= 1                                      # kolom 0 berisi nama kelas
        if j < 0 or i == j or not (0 <= i < len(self._classes) and j < len(self._classes)):
            return
        k = (self._classes[i][0], self._classes[j][0])
        if allowed is None:
            allowed = k in self._bans
        if allowed == (k not in self._bans):
            return
        (self._bans.discard if allowed else self._bans.add)(k)
        self._show_matrix()
        self.dock.gate_changed()

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        """Papan ketik pada matriks: 0 atau 1 mengisi sel, spasi menukarnya."""
        if obj is self.tbl_e and ev.type() == QEvent.Type.KeyPress and ev.text() in ("0", "1", " "):
            self._set_cell(self.tbl_e.currentRow(), self.tbl_e.currentColumn(), None if ev.text() == " " else ev.text() == "1")
            return True
        return super().eventFilter(obj, ev)

    def _allow_all(self) -> None:
        self._bans = set()
        self._show_matrix()
        self.dock.gate_changed()

    def _irreversible(self) -> None:
        b = self.built.currentData()
        if b is None:
            self.dock.push_message(t("Pilih kelas lahan terbangun dulu.", "Select the built-up class first."), "Warning")
            return
        self._bans |= {(b, c) for c, _ in self._classes if c != b}
        self._show_matrix()
        self.dock.gate_changed()

    def elasticity(self) -> dict:
        """Matriks konversi 0/1 untuk disimpan di proyek."""
        return to_config([c for c, _ in self._classes], self._bans)

    def _cls_names(self, codes) -> str:
        d = {int(c): n for c, n in self._classes}
        return ", ".join(d.get(int(c), str(c)) for c in codes) or t("semua kelas", "all classes")

    # ================================================================== faktor
    def _export_dir(self) -> str:
        return self.dock.tab_data.out_dir.filePath()

    def _refresh(self) -> None:
        def src(s: dv.DriverSpec) -> str:
            return self._cls_names([s.class_code]) if s.dynamic else Path(s.path.split("|")[0]).name
        fill_table(self.tbl_d, [[s.name, dv.kind_label(s.kind), src(s), function_label(s.func)] for s in self.drivers])
        for r, s in enumerate(self.drivers):
            if not s.dynamic and not Path(s.path.split("|")[0]).exists():
                self.tbl_d.item(r, 2).setForeground(QColor("#C62828"))
                self.tbl_d.item(r, 2).setToolTip(t("Berkas tidak ditemukan", "File not found"))
        fill_table(self.tbl_c, [[c.name, "0 (Hard)" if c.hard else f"{c.value:g} (Soft)", ", ".join(c.zones) or t("seluruh layer", "whole layer"), self._cls_names(c.to_classes)] for c in self.cons])
        self.dock.factors_changed()

    def _sel(self, tbl) -> int:
        r = tbl.currentRow()
        return r if 0 <= r < tbl.rowCount() else -1

    def _unique(self, name: str, skip: int = -1) -> bool:
        if any(s.name == name for i, s in enumerate(self.drivers) if i != skip):
            QMessageBox.warning(self, TITLE, t(f"Faktor bernama '{name}' sudah ada.", f"A factor named '{name}' already exists."))
            return False
        return True

    def add_driver(self) -> None:
        dlg = DriverDialog(self._classes, None, self._export_dir(), self)
        if exec_dialog(dlg):
            s = dlg.spec()
            if self._unique(s.name):
                self.drivers.append(s)
                self._refresh()

    def edit_driver(self) -> None:
        r = self._sel(self.tbl_d)
        if r < 0:
            return
        dlg = DriverDialog(self._classes, self.drivers[r], self._export_dir(), self)
        if exec_dialog(dlg):
            s = dlg.spec()
            if self._unique(s.name, r):
                self.dock.tab_model.rename_factor(self.drivers[r].name, s.name)
                self.drivers[r] = s
                self._refresh()

    def remove_driver(self) -> None:
        r = self._sel(self.tbl_d)
        if r >= 0:
            del self.drivers[r]
            self._refresh()

    def add_specs(self, specs: list[dv.DriverSpec]) -> int:
        """Tambah faktor hasil unduhan; nama yang sama ditimpa."""
        for s in specs:
            same = [i for i, d in enumerate(self.drivers) if d.name == s.name]
            if same:
                self.drivers[same[0]] = s
            else:
                self.drivers.append(s)
        self._refresh()
        return len(specs)

    def add_from_maps(self) -> None:
        if not self._classes:
            self.dock.push_message(t("Isi legenda di Tab 1 dulu.", "Fill in the legend on Tab 1 first."), "Warning")
            return
        new = dv.default_dynamic_drivers([c for c, _ in self._classes], [n for _, n in self._classes])
        b = self.built.currentData()
        if b is not None:
            new.append(dv.DriverSpec(t("Kepadatan ", "Density of ") + self.built.currentText(), "class_density", class_code=int(b), window=9, func="linear_inc"))
        self.add_specs(new)

    def run_diagnostics(self) -> None:
        self.dock.run_association()

    def show_diagnostics(self, d: dict) -> None:
        rows = []
        for r in d["rows"]:
            v = max(r["v_landcover"], r["v_change"])
            note = [t("lemah", "weak") if v < 0.05 else t("berpengaruh", "influential") if v > 0.10 else t("sedang", "moderate")]
            if r["vif"] != r["vif"] or r["vif"] > 10:
                note.append(t("kolinear, pertimbangkan dihapus", "collinear, consider removing"))
            rows.append([r["name"], float(r["v_landcover"]), float(r["v_change"]), float(r["vif"]), ", ".join(note)])
        fill_table(self.tbl_diag, rows)
        self.tbl_diag.setVisible(True)

    # ================================================================== pembatas
    def add_constraint(self) -> None:
        dlg = ConstraintDialog(self._classes, None, self._export_dir(), self)
        if exec_dialog(dlg):
            self.cons.append(dlg.spec())
            self._refresh()

    def edit_constraint(self) -> None:
        r = self._sel(self.tbl_c)
        if r >= 0:
            dlg = ConstraintDialog(self._classes, self.cons[r], self._export_dir(), self)
            if exec_dialog(dlg):
                self.cons[r] = dlg.spec()
                self._refresh()

    def remove_constraint(self) -> None:
        r = self._sel(self.tbl_c)
        if r >= 0:
            del self.cons[r]
            self._refresh()

    # ================================================================== RTRW dan KRB
    def _load_fields(self, picker: LayerPicker, combo: QComboBox) -> None:
        combo.blockSignals(True)
        combo.clear()
        try:
            p = picker.path()
            if p and is_raster_path(p):
                combo.addItem(t("Nilai raster", "Raster value"), "")
            elif p:
                for n in vector_fields(p):
                    combo.addItem(n, n)
        except Exception as exc:  # noqa: BLE001
            self.dock.push_message(str(exc), "Warning")
        combo.blockSignals(False)

    def _z_fields(self, *_):
        self._load_fields(self.z_layer, self.z_field)

    def _h_fields(self, *_):
        self._load_fields(self.h_layer, self.h_field)
        self._h_zones()

    def _h_zones(self, *_):
        keep = self.h_zones.checked()
        items = []
        try:
            p = self.h_layer.path()
            if p:
                items = [(v, v or t("(kosong)", "(empty)")) for v in zone_values(p, self.h_field.currentData() or None)]
        except Exception as exc:  # noqa: BLE001
            self.dock.push_message(str(exc), "Warning")
        self.h_zones.set_items(items, keep)

    def read_zones(self) -> None:
        try:
            p = self.z_layer.path()
            if not p:
                raise ValueError(t("Pilih layer pola ruang dulu.", "Select the zoning layer first."))
            vals = zone_values(p, self.z_field.currentData() or None)
        except Exception as exc:  # noqa: BLE001
            self.dock.push_message(str(exc), "Warning")
            return
        old = self.zone_rules()
        rules = {}
        for v in vals:
            if old.get(v, {}).get("classes"):
                rules[v] = old[v]
            else:
                cl, prot = suggest_zone(v, self._classes, self.built.currentData())
                rules[v] = {"classes": cl, "protected": prot}
        self._show_zones(rules)
        set_badge(self.z_badge, t("Periksa usulan di bawah", "Check the suggestions below"), "warn")

    def _show_zones(self, rules: dict) -> None:
        self.tbl_z.setRowCount(len(rules))
        for r, (z, d) in enumerate(rules.items()):
            it = QTableWidgetItem(z or t("(kosong)", "(empty)"))
            it.setData(Qt.ItemDataRole.UserRole, z)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.tbl_z.setItem(r, 0, it)
            self.tbl_z.setCellWidget(r, 1, self._class_button([int(c) for c in d.get("classes", [])]))
            ch = QTableWidgetItem("")
            ch.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            ch.setCheckState(Qt.CheckState.Checked if d.get("protected") else Qt.CheckState.Unchecked)
            self.tbl_z.setItem(r, 2, ch)
        fit_table_height(self.tbl_z)
        self.tbl_z.setVisible(bool(rules))
        self.z_hint.setVisible(bool(rules))

    def _class_button(self, codes: list[int]) -> QToolButton:
        b = QToolButton()
        b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(b)
        m.setStyleSheet("QMenu { background: #FFFFFF; color: #1F2933; } QMenu::item:selected { background: #D6E4F5; }")

        def label():
            n = [a.text() for a in m.actions() if a.isChecked()]
            b.setText(t("(tidak dinilai)", "(not rated)") if not n else t("semua kelas", "all classes") if len(n) == len(self._classes) else ", ".join(n) if len(n) <= 2 else f"{len(n)} " + t("kelas", "classes"))
            b.setToolTip(", ".join(n))
        for c, n in self._classes:
            a = m.addAction(n)
            a.setCheckable(True)
            a.setData(int(c))
            a.setChecked(int(c) in codes)
            a.toggled.connect(lambda _=False: label())
        b.setMenu(m)
        label()
        return b

    def zone_rules(self) -> dict:
        out = {}
        for r in range(self.tbl_z.rowCount()):
            z = self.tbl_z.item(r, 0).data(Qt.ItemDataRole.UserRole)
            b = self.tbl_z.cellWidget(r, 1)
            out[str(z)] = {"classes": [int(a.data()) for a in b.menu().actions() if a.isChecked()], "protected": self.tbl_z.item(r, 2).checkState() == Qt.CheckState.Checked}
        return out

    # ================================================================== konfigurasi
    def to_config(self, cfg: ProjectConfig) -> None:
        cfg.drivers = [s.to_dict() for s in self.drivers]
        cfg.constraints = [c.to_dict() for c in self.cons]
        cfg.elasticity = self.elasticity()
        cfg.built_code = self.built.currentData()
        self.z_layer.export_dir = self.h_layer.export_dir = self._export_dir()
        zp, hp = self.z_layer.path(), self.h_layer.path()
        cfg.zoning = {"path": zp, "field": self.z_field.currentData() or "", "rules": self.zone_rules(), "source": self.z_source.text().strip()} if zp else {}
        cfg.hazard = {"path": hp, "field": self.h_field.currentData() or "", "classes": [str(z) for z in self.h_zones.checked()]} if hp else {}

    def from_config(self, cfg: ProjectConfig) -> None:
        self.drivers = [dv.DriverSpec.from_dict(d) for d in cfg.drivers]
        self.cons = [ConstraintSpec.from_dict(c) for c in cfg.constraints]
        codes = {int(c) for c, _ in self._classes}
        self._bans = {k for k in bans_from_config(cfg.elasticity) if set(k) <= codes}
        self._show_matrix()
        old = dropped_edits(cfg.elasticity)
        if old and codes:
            cfg.elasticity = self.elasticity()
            self.dock.push_message(t(f"Matriks konversi kini hanya berisi 0 dan 1. Sebanyak {old} peluang yang diisi manual di versi 0.8-0.9 tidak dipakai lagi; larangannya tetap berlaku.",
                                     f"The conversion matrix now holds only 0 and 1. {old} probability value(s) entered manually in version 0.8-0.9 are no longer used; bans still apply."), "Warning", 12)
        if cfg.built_code is not None:
            self.built.setCurrentIndex(self.built.findData(cfg.built_code))
        z, h = cfg.zoning or {}, cfg.hazard or {}
        self.z_layer.set_path(z.get("path", ""))
        self._z_fields()
        if z.get("field"):
            self.z_field.setCurrentIndex(max(0, self.z_field.findData(z["field"])))
        self.z_source.setText(z.get("source", ""))
        self._show_zones(z.get("rules", {}))
        self.h_layer.set_path(h.get("path", ""))
        self._h_fields()
        if h.get("field"):
            self.h_field.setCurrentIndex(max(0, self.h_field.findData(h["field"])))
        if h.get("path"):
            self.h_zones.set_items([(self.h_zones.item(i).data(Qt.ItemDataRole.UserRole), self.h_zones.item(i).text()) for i in range(self.h_zones.count())], h.get("classes", []))
        self._refresh()

    def set_busy(self, busy: bool) -> None:
        self.b_diag.setEnabled(not busy and bool(self.drivers) and self.dock.state.result is not None)
