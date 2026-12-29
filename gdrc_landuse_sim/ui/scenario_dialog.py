"""Editor skenario kebijakan."""
from __future__ import annotations

from typing import Optional, Sequence

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.scenarios import Scenario
from ..i18n import t
from .factor_dialogs import dialog_buttons
from .inputs import TITLE, LayerPicker
from .tab_model import dspin
from .widgets import fit_table_height, format_number, hint, make_table, row, secondary_button


class ScenarioDialog(QDialog):
    """``classes``: [(kode, nama)]; ``areas``: {kode: ha pada tahun dasar}."""

    def __init__(self, sc: Scenario, classes: Sequence[tuple], areas: dict, base_year: int, target_year: int, has_plan: bool, has_constraints: bool,
                 export_dir: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.sc, self.classes, self.export_dir, self.base_year = sc, list(classes), export_dir, base_year
        self.setWindowTitle(t("Skenario: ", "Scenario: ") + sc.name)
        self.resize(600, 720)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(sc.name)
        self.note = QLineEdit(sc.note)
        self.note.setCursorPosition(0)
        f.addRow(t("Nama", "Name"), self.name)
        f.addRow(t("Catatan", "Note"), self.note)
        lay.addLayout(f)
        tabs = QTabWidget()
        lay.addWidget(tabs, 1)

        # ------------------------------------------------- kuantitas
        w = QWidget()
        v = QVBoxLayout(w)
        self.rb = {"trend": QRadioButton(t("Tren: mengikuti rantai Markov", "Trend: follow the Markov chain")),
                   "target": QRadioButton(t("Target: capai luas yang diisi", "Target: reach the areas entered")),
                   "hybrid": QRadioButton(t("Hybrid: target untuk sebagian kelas, sisanya tren", "Hybrid: targets for some classes, trend for the rest"))}
        self.rb[sc.demand_mode].setChecked(True)
        for b in self.rb.values():
            v.addWidget(b)
        self.tbl_t = make_table([t("Kelas", "Class"), f"{base_year} (ha)", t(f"Target {target_year} (ha)", f"Target {target_year} (ha)")], editable=True, stretch_col=0)
        self.tbl_t.setRowCount(len(self.classes))
        for i, (c, n) in enumerate(self.classes):
            a = QTableWidgetItem(n)
            b = QTableWidgetItem(format_number(areas.get(int(c), 0), 1))
            for it in (a, b):
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            b.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val = sc.targets_ha.get(int(c))
            x = QTableWidgetItem("" if val in (None, "") else f"{float(val):g}")
            x.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for j, it in enumerate((a, b, x)):
                self.tbl_t.setItem(i, j, it)
        fit_table_height(self.tbl_t)
        v.addWidget(self.tbl_t)
        v.addWidget(hint(t("Kosongkan kelas tanpa target. Pada Target, kelas itu hanya berubah untuk memberi ruang; pada Hybrid, mengikuti tren. Target didekati secara linear dari tahun dasar.", "Leave classes without a target empty. Under Target they change only to make room; under Hybrid they follow the trend. Targets are approached linearly from the base year.")))
        v.addSpacing(8)
        v.addWidget(hint(t("Pengganda M mengalikan peluang transisi historis dari Tab 1. 1 = tetap, 0,5 = setengah, 0 = berhenti, 1,5 = lebih cepat. Perubahan yang bernilai 0 di matriks konversi (Tab 2) tetap dilarang.", "The multiplier M scales the historical transition probabilities from Tab 1. 1 = unchanged, 0.5 = half, 0 = stopped, 1.5 = faster. Changes set to 0 in the conversion matrix (Tab 2) stay forbidden.")))
        self.tbl_m = make_table([t("Dari", "From"), t("Ke", "To"), "M"], editable=True, stretch_col=0)
        v.addWidget(self.tbl_m)
        for m in sc.multipliers:
            self._add_m(m)
        b1, b2 = secondary_button(t("Tambah Pengganda", "Add Multiplier")), secondary_button(t("Hapus", "Remove"))
        b1.clicked.connect(lambda: self._add_m({"from": None, "to": None, "value": 1.0}))
        b2.clicked.connect(lambda: self._del(self.tbl_m))
        self.start = QSpinBox()
        self.start.setRange(base_year, max(target_year, base_year + 1))
        self.start.setValue(sc.start_year or base_year)
        self.start.setToolTip(t("Pengganda berlaku pada langkah setelah tahun ini", "Multipliers apply to steps after this year"))
        v.addLayout(row(b1, b2, None))
        f = QFormLayout()
        f.addRow(t("M berlaku setelah tahun", "M applies after year"), self.start)
        v.addLayout(f)
        v.addStretch(1)
        tabs.addTab(self._scroll(w), t("Kuantitas", "Quantity"))

        # ------------------------------------------------- lokasi
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.protect = QCheckBox(t("Terapkan pembatas kawasan dari Tab 2", "Apply the area constraints from Tab 2"))
        self.protect.setChecked(sc.protect_constraints)
        self.bonus = dspin(0, 10, sc.rtrw_bonus, step=0.25, tip=t("0 = RTRW tidak memengaruhi lokasi", "0 = the plan does not affect location"))
        self.strict = QCheckBox(t("Larang perubahan yang tidak sesuai peruntukan", "Forbid change that does not conform to the plan"))
        self.strict.setChecked(sc.rtrw_strict)
        self.escale = dspin(0, 1, sc.elasticity_scale, tip=t("Mengalikan semua peluang perubahan kelas sekaligus. 1 = tetap, 0,5 = separuh, 0 = tidak ada perubahan", "Multiplies every change probability at once. 1 = unchanged, 0.5 = half, 0 = no change"))
        f.addRow(self.protect)
        f.addRow(t("Bobot tambahan zona sesuai RTRW", "Extra weight for conforming zones"), self.bonus)
        f.addRow(self.strict)
        f.addRow(t("Skala semua perubahan", "Scale of all changes"), self.escale)
        v.addLayout(f)
        msg = []
        if not has_plan:
            msg.append(t("Peta RTRW belum lengkap di Tab 2, sehingga pengaturan RTRW belum berpengaruh.", "The spatial plan is not complete on Tab 2, so plan settings have no effect yet."))
        if not has_constraints:
            msg.append(t("Belum ada pembatas kawasan di Tab 2.", "There are no area constraints on Tab 2 yet."))
        if msg:
            v.addWidget(hint("\n".join(msg)))
        v.addWidget(hint(t("Penarik pertumbuhan, misalnya jalan tol, stasiun, atau kawasan industri yang direncanakan. Potensi kelas tujuan dinaikkan di sekitarnya mulai tahun beroperasi.",
                           "Growth attractors such as planned toll roads, stations or industrial estates. Potential of the target class is raised around them from the opening year.")))
        self.tbl_a = make_table([t("Nama", "Name"), "Layer", t("Kelas", "Class"), t("Mulai", "From"), t("Radius (m)", "Radius (m)"), t("Kekuatan", "Strength")], editable=True, stretch_col=1)
        v.addWidget(self.tbl_a)
        for a in sc.attractors:
            self._add_a(a)
        b3, b4 = secondary_button(t("Tambah Penarik", "Add Attractor")), secondary_button(t("Hapus", "Remove"))
        b3.clicked.connect(lambda: self._add_a({"name": t("Penarik ", "Attractor ") + str(self.tbl_a.rowCount() + 1), "path": "", "to_class": self.classes[-1][0] if self.classes else 0, "start_year": base_year, "radius_m": 5000, "strength": 1.0}))
        b4.clicked.connect(lambda: self._del(self.tbl_a))
        v.addLayout(row(b3, b4, None))
        v.addStretch(1)
        tabs.addTab(self._scroll(w), t("Lokasi", "Location"))
        lay.addWidget(hint(t("Nilai skenario adalah asumsi Anda dan ditulis sebagai asumsi pada laporan.", "Scenario values are your assumptions and are reported as such.")))
        lay.addWidget(dialog_buttons(self))

    def _scroll(self, w: QWidget) -> QScrollArea:
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setWidget(w)
        return s

    def _cls_combo(self, value, any_item: bool) -> QComboBox:
        c = QComboBox()
        if any_item:
            c.addItem(t("semua kelas", "all classes"), None)
        for k, n in self.classes:
            c.addItem(n, int(k))
        i = c.findData(int(value)) if value not in (None, "", "*") else 0
        c.setCurrentIndex(max(0, i))
        return c

    def _add_m(self, m: dict) -> None:
        r = self.tbl_m.rowCount()
        self.tbl_m.insertRow(r)
        self.tbl_m.setCellWidget(r, 0, self._cls_combo(m.get("from"), True))
        self.tbl_m.setCellWidget(r, 1, self._cls_combo(m.get("to"), True))
        self.tbl_m.setCellWidget(r, 2, dspin(0, 20, float(m["value"]), step=0.1))
        fit_table_height(self.tbl_m)

    def _add_a(self, a: dict) -> None:
        r = self.tbl_a.rowCount()
        self.tbl_a.insertRow(r)
        self.tbl_a.setItem(r, 0, QTableWidgetItem(a["name"]))
        p = LayerPicker("any", self.export_dir)
        p.set_path(a.get("path", ""))
        self.tbl_a.setCellWidget(r, 1, p)
        self.tbl_a.setCellWidget(r, 2, self._cls_combo(a["to_class"], False))
        y = QSpinBox()
        y.setRange(1950, 2200)
        y.setValue(int(a["start_year"]))
        self.tbl_a.setCellWidget(r, 3, y)
        self.tbl_a.setCellWidget(r, 4, dspin(1, 1e6, float(a["radius_m"]), 0, 500))
        self.tbl_a.setCellWidget(r, 5, dspin(0, 20, float(a["strength"]), step=0.25))
        fit_table_height(self.tbl_a)

    def _del(self, tbl) -> None:
        r = tbl.currentRow()
        tbl.removeRow(r if r >= 0 else tbl.rowCount() - 1)
        fit_table_height(tbl)

    def accept(self) -> None:
        targets = {}
        for i, (c, n) in enumerate(self.classes):
            x = self.tbl_t.item(i, 2).text().strip()
            if x:
                try:
                    targets[int(c)] = float(x.replace(",", "."))
                    if targets[int(c)] < 0:
                        raise ValueError
                except ValueError:
                    QMessageBox.warning(self, TITLE, t(f"Target {n} harus berupa angka tanpa pemisah ribuan, mis. 12500,5.", f"The target for {n} must be a number without thousands separators, e.g. 12500.5."))
                    return
        mode = next(k for k, b in self.rb.items() if b.isChecked())
        if mode != "trend" and not targets:
            QMessageBox.warning(self, TITLE, t("Isi minimal satu target luas, atau pilih Tren.", "Enter at least one area target, or choose Trend."))
            return
        if not self.name.text().strip():
            QMessageBox.warning(self, TITLE, t("Isi nama skenario.", "Enter a scenario name."))
            return
        att = []
        for r in range(self.tbl_a.rowCount()):
            try:
                path = self.tbl_a.cellWidget(r, 1).path()
            except RuntimeError as exc:
                QMessageBox.warning(self, TITLE, str(exc))
                return
            nm = self.tbl_a.item(r, 0).text().strip()
            if not path:
                QMessageBox.warning(self, TITLE, t(f"Pilih layer untuk penarik '{nm}'.", f"Select a layer for attractor '{nm}'."))
                return
            att.append({"name": nm, "path": path, "to_class": int(self.tbl_a.cellWidget(r, 2).currentData()), "start_year": self.tbl_a.cellWidget(r, 3).value(),
                        "radius_m": self.tbl_a.cellWidget(r, 4).value(), "strength": self.tbl_a.cellWidget(r, 5).value()})
        mult = [{"from": self.tbl_m.cellWidget(r, 0).currentData(), "to": self.tbl_m.cellWidget(r, 1).currentData(), "value": self.tbl_m.cellWidget(r, 2).value()} for r in range(self.tbl_m.rowCount())]
        s = self.start.value()
        self.sc = Scenario(self.name.text().strip(), self.sc.key, mode, targets, mult, None if s <= self.base_year else s, self.escale.value(), self.bonus.value(), self.strict.isChecked(),
                           self.protect.isChecked(), att, self.note.text().strip())
        super().accept()


__all__ = ["ScenarioDialog"]
