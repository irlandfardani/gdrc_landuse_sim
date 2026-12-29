"""Dialog faktor pendorong, pembatas, dan perbandingan berpasangan AHP."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QRadioButton,
    QSpinBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import drivers as dv
from ..core import fuzzy, mce
from ..core.spatial import is_raster_path, vector_fields, zone_values
from ..i18n import t
from .inputs import TITLE, CheckList, CurvePreview, LayerPicker
from .theme import QSS
from .widgets import compact_combos, hint, make_table, set_status


def dialog_buttons(dlg: QDialog) -> QDialogButtonBox:
    dlg.setStyleSheet(QSS)
    compact_combos(dlg)
    b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    b.accepted.connect(dlg.accept)
    b.rejected.connect(dlg.reject)
    return b


def _num(lo: float, hi: float, v: float, dec: int = 3, step: float = 0.05) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(v)
    return s


class DriverDialog(QDialog):
    """Tambah atau ubah satu faktor pendorong. ``classes``: [(kode, nama)]."""

    def __init__(self, classes: Sequence[tuple], spec: Optional[dv.DriverSpec] = None, export_dir: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        s = spec or dv.DriverSpec("", "distance")
        self.setWindowTitle(t("Faktor Pendorong", "Driving Factor"))
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.kind = QComboBox()
        for k in dv.STATIC_KINDS + dv.DYNAMIC_KINDS:
            self.kind.addItem(dv.kind_label(k), k)
        self.kind.setCurrentIndex(self.kind.findData(s.kind))
        self.name = QLineEdit(s.name)
        self.layer = LayerPicker("any", export_dir)
        self.cls = QComboBox()
        for c, n in classes:
            self.cls.addItem(n, c)
        if s.class_code is not None:
            self.cls.setCurrentIndex(max(0, self.cls.findData(s.class_code)))
        self.window = QSpinBox()
        self.window.setRange(3, 99)
        self.window.setSingleStep(2)
        self.window.setValue(s.window)
        self.source = QLineEdit(s.source)
        self.source.setPlaceholderText(t("mis. RBI BIG 2020, OpenStreetMap", "e.g. BIG RBI 2020, OpenStreetMap"))
        f.addRow(t("Jenis", "Type"), self.kind)
        f.addRow(t("Nama", "Name"), self.name)
        f.addRow(t("Layer", "Layer"), self.layer)
        f.addRow(t("Kelas", "Class"), self.cls)
        f.addRow(t("Jendela (sel)", "Window (cells)"), self.window)
        f.addRow(t("Sumber data", "Data source"), self.source)
        self.form = f
        lay.addLayout(f)
        self.info = hint("")
        lay.addWidget(self.info)
        lay.addWidget(hint(t("Fungsi fuzzy dipakai bila peta potensi disusun dengan MCE. Machine learning memakai nilai aslinya.",
                             "The fuzzy function is used when potential maps come from MCE. Machine learning uses the raw values.")))
        f2 = QFormLayout()
        self.func = QComboBox()
        for k in fuzzy.FUNCTIONS:
            self.func.addItem(fuzzy.function_label(k), k)
        self.func.setCurrentIndex(self.func.findData(s.func))
        self.auto = QCheckBox(t("Otomatis (persentil 1 dan 99)", "Automatic (1st and 99th percentile)"))
        self.auto.setChecked(s.a is None or s.b is None)
        self.a = _num(-1e9, 1e9, s.a if s.a is not None else 0, 3, 100)
        self.b = _num(-1e9, 1e9, s.b if s.b is not None else 1000, 3, 100)
        f2.addRow(t("Fungsi fuzzy", "Fuzzy function"), self.func)
        f2.addRow("", self.auto)
        f2.addRow("a", self.a)
        f2.addRow("b", self.b)
        lay.addLayout(f2)
        self.curve = CurvePreview()
        lay.addWidget(self.curve)
        lay.addWidget(dialog_buttons(self))
        if s.path:
            self.layer.set_path(s.path)
        self.kind.currentIndexChanged.connect(self._sync)
        self.layer.changed.connect(self._suggest_name)
        self.cls.currentIndexChanged.connect(self._suggest_name)
        for w in (self.func.currentIndexChanged, self.a.valueChanged, self.b.valueChanged, self.auto.toggled):
            w.connect(self._sync)
        self._auto_name = not s.name
        self._path = s.path
        self.name.textEdited.connect(lambda _: setattr(self, "_auto_name", False))
        self._sync()
        self._suggest_name()

    def _sync(self, *_):
        k = self.kind.currentData()
        dyn = k in dv.DYNAMIC_KINDS
        for w, on in ((self.layer, not dyn), (self.cls, dyn), (self.window, k == "class_density")):
            w.setVisible(on)
            self.form.labelForField(w).setVisible(on)
        want = "any" if k == "distance" else "raster"
        if self.layer.kind != want:
            lyr = self.layer.layer()
            self.layer.set_kind(want)
            self.layer.combo.setLayer(lyr)
        self.info.setText({
            "raster": t("Nilai raster dipakai langsung, mis. curah hujan, kepadatan penduduk, cahaya malam.", "Raster values are used directly, e.g. rainfall, population, night lights."),
            "distance": t("Jarak Euclidean (m) ke titik, garis, poligon, atau sel raster bukan nol.", "Euclidean distance (m) to points, lines, polygons or non-zero raster cells."),
            "slope": t("Kemiringan (derajat) dihitung dari DEM.", "Slope (degrees) computed from the DEM."),
            "aspect": t("Arah lereng (derajat) dari DEM. Bersifat melingkar: 0 dan 360 sama.", "Slope direction (degrees) from the DEM. It is circular: 0 equals 360."),
            "roughness": t("Selisih elevasi terbesar dalam jendela 3x3.", "Largest elevation difference in a 3x3 window."),
            "class_distance": t("Dihitung ulang dari peta terbaru pada setiap langkah simulasi.", "Recomputed from the latest map at every simulation step."),
            "class_density": t("Proporsi kelas di jendela tetangga, dihitung ulang pada setiap langkah.", "Share of the class in the neighbourhood window, recomputed at every step."),
        }[k])
        on = not self.auto.isChecked()
        self.a.setEnabled(on)
        self.b.setEnabled(on)
        a, b = (self.a.value(), self.b.value()) if on else (0.0, 1.0)
        self.curve.set_curve(self.func.currentData(), a, b, not on)

    def _suggest_name(self, *_):
        if not self._auto_name:
            return
        k = self.kind.currentData()
        base = self.cls.currentText() if k in dv.DYNAMIC_KINDS else self.layer.name()
        pre = {"distance": t("Jarak ke ", "Distance to "), "class_distance": t("Jarak ke ", "Distance to "), "class_density": t("Kepadatan ", "Density of "),
               "slope": t("Kemiringan ", "Slope "), "aspect": t("Aspek ", "Aspect "), "roughness": t("Kekasaran ", "Roughness ")}.get(k, "")
        self.name.setText((pre + base).strip() if base else "")

    def spec(self) -> dv.DriverSpec:
        k = self.kind.currentData()
        dyn = k in dv.DYNAMIC_KINDS
        auto = self.auto.isChecked()
        w = self.window.value()
        return dv.DriverSpec(self.name.text().strip(), k, "" if dyn else self._path, int(self.cls.currentData()) if dyn else None, w if w % 2 else w + 1,
                             self.func.currentData(), None if auto else self.a.value(), None if auto else self.b.value(), self.source.text().strip())

    def accept(self) -> None:
        dyn = self.kind.currentData() in dv.DYNAMIC_KINDS
        try:
            self._path = "" if dyn else self.layer.path()
        except RuntimeError as exc:
            QMessageBox.warning(self, TITLE, str(exc))
            return
        msg = ""
        if not self.name.text().strip():
            msg = t("Isi nama faktor.", "Enter a factor name.")
        elif not dyn and not self._path:
            msg = t("Pilih layer sumber.", "Select a source layer.")
        elif dyn and self.cls.currentData() is None:
            msg = t("Belum ada kelas pada legenda di Tab 1.", "There are no classes in the legend on Tab 1 yet.")
        elif not self.auto.isChecked() and self.b.value() <= self.a.value():
            msg = t("Titik kontrol harus a < b.", "Control points must satisfy a < b.")
        if msg:
            QMessageBox.warning(self, TITLE, msg)
            return
        super().accept()


class ConstraintDialog(QDialog):
    """Tambah atau ubah satu pembatas kawasan."""

    def __init__(self, classes: Sequence[tuple], spec=None, export_dir: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        from ..core.constraints import ConstraintSpec
        s = spec or ConstraintSpec("")
        self._cls = ConstraintSpec
        self.setWindowTitle(t("Pembatas Kawasan", "Area Constraint"))
        self.setMinimumWidth(440)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(s.name)
        self.layer = LayerPicker("any", export_dir)
        self.field = QComboBox()
        self.zones = CheckList(rows=5)
        self.hard = QRadioButton(t("Hard: sel tidak boleh berubah (C = 0)", "Hard: cells may not change (C = 0)"))
        self.soft = QRadioButton(t("Soft: peluang konversi ditekan", "Soft: conversion is discouraged"))
        (self.hard if s.value <= 0 else self.soft).setChecked(True)
        self.value = _num(0.01, 1.0, s.value if s.value > 0 else 0.3, 2)
        self.to = CheckList(rows=5)
        self.to.set_items(classes, s.to_classes)
        f.addRow(t("Layer", "Layer"), self.layer)
        f.addRow(t("Nama", "Name"), self.name)
        f.addRow(t("Kolom zona (opsional)", "Zone field (optional)"), self.field)
        f.addRow(t("Zona yang dibatasi", "Restricted zones"), self.zones)
        f.addRow("", self.hard)
        f.addRow("", self.soft)
        f.addRow(t("Nilai C (soft)", "C value (soft)"), self.value)
        f.addRow(t("Hanya untuk perubahan ke", "Only for change into"), self.to)
        self.form = f
        lay.addLayout(f)
        lay.addWidget(hint(t("Kosongkan centang zona untuk memakai seluruh layer, dan kosongkan kelas untuk membatasi perubahan ke kelas apa pun. C soft adalah asumsi Anda.",
                             "Leave zones unticked to use the whole layer, and leave classes unticked to restrict change into any class. The soft C value is your assumption.")))
        lay.addWidget(dialog_buttons(self))
        self._want = [str(z) for z in s.zones]
        self._path = s.path
        self.layer.changed.connect(self._fields)
        self.field.currentIndexChanged.connect(self._zones)
        self.soft.toggled.connect(self.value.setEnabled)
        self.value.setEnabled(self.soft.isChecked())
        if s.path:
            self.layer.set_path(s.path)
        self._fields()
        i = self.field.findText(s.zone_field)
        if s.zone_field and i >= 0:
            self.field.setCurrentIndex(i)
        self._zones()

    def _fields(self, *_):
        self.field.blockSignals(True)
        self.field.clear()
        self.field.addItem(t("(seluruh layer)", "(whole layer)"), "")
        try:
            p = self.layer.path()
            if p and is_raster_path(p):
                self.field.addItem(t("Nilai raster", "Raster value"), "__raster__")
            elif p:
                for n in vector_fields(p):
                    self.field.addItem(n, n)
        except Exception as exc:  # noqa: BLE001
            self.zones.setToolTip(str(exc))
        self.field.blockSignals(False)
        if not self.name.text().strip() and self.layer.name():
            self.name.setText(self.layer.name())
        self._zones()

    def _zones(self, *_):
        fld = self.field.currentData()
        items = []
        if fld:
            try:
                items = [(v, v or t("(kosong)", "(empty)")) for v in zone_values(self.layer.path(), None if fld == "__raster__" else fld)]
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, TITLE, str(exc))
        self.zones.set_items(items, self._want)

    def spec(self):
        fld = self.field.currentData() or ""
        return self._cls(self.name.text().strip(), self._path, 0.0 if self.hard.isChecked() else self.value.value(), [int(c) for c in self.to.checked()],
                         "" if fld == "__raster__" else fld, [str(z) for z in self.zones.checked()] if fld else [])

    def accept(self) -> None:
        try:
            self._path = self.layer.path()
        except RuntimeError as exc:
            QMessageBox.warning(self, TITLE, str(exc))
            return
        if not self._path or not self.name.text().strip():
            QMessageBox.warning(self, TITLE, t("Pilih layer dan isi nama pembatas.", "Select a layer and enter a constraint name."))
            return
        if self.field.currentData() and not self.zones.checked():
            QMessageBox.warning(self, TITLE, t("Centang minimal satu zona, atau pilih '(seluruh layer)'.", "Tick at least one zone, or choose '(whole layer)'."))
            return
        super().accept()


class AhpDialog(QDialog):
    """Perbandingan berpasangan antarfaktor untuk satu kelas, dengan Consistency Ratio langsung."""

    SCALE = [9, 7, 5, 3, 1, 1 / 3, 1 / 5, 1 / 7, 1 / 9]

    def __init__(self, factors: Sequence[str], class_name: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"AHP: {class_name}")
        self.setMinimumSize(640, 380)
        self.factors = list(factors)
        n = len(self.factors)
        self.weights = np.full(n, 1 / n)
        self.cr = 0.0
        lay = QVBoxLayout(self)
        lay.addWidget(hint(t(f"Seberapa penting faktor baris dibandingkan faktor kolom bagi pertambahan {class_name}? Skala Saaty 1-9: 1 sama penting, 9 mutlak lebih penting. Isi bagian atas diagonal; bagian bawah mengikuti.",
                             f"How important is the row factor compared with the column factor for the growth of {class_name}? Saaty scale 1-9: 1 equal, 9 extremely more important. Fill the upper triangle; the lower one follows.")))
        self.tbl = make_table([""] + self.factors)
        self.tbl.setRowCount(n)
        self.combos: dict[tuple[int, int], QComboBox] = {}
        for i in range(n):
            self.tbl.setItem(i, 0, QTableWidgetItem(self.factors[i]))
            for j in range(n):
                if j > i:
                    c = QComboBox()
                    for v in (9, 8, 7, 6, 5, 4, 3, 2, 1):
                        c.addItem(str(v), float(v))
                    for v in (2, 3, 4, 5, 6, 7, 8, 9):
                        c.addItem(f"1/{v}", 1.0 / v)
                    c.setCurrentIndex(8)
                    c.currentIndexChanged.connect(self._update)
                    self.tbl.setCellWidget(i, j + 1, c)
                    self.combos[(i, j)] = c
                else:
                    it = QTableWidgetItem("1" if i == j else "")
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.tbl.setItem(i, j + 1, it)
        for i in range(n):
            self.tbl.setRowHeight(i, 32)
        self.tbl.setMinimumHeight(min(n, 10) * 32 + 60)
        lay.addWidget(self.tbl)
        self.res = QLabel()
        self.res.setWordWrap(True)
        lay.addWidget(self.res)
        self.btns = dialog_buttons(self)
        lay.addWidget(self.btns)
        self._update()

    def _update(self, *_):
        n = len(self.factors)
        A = np.eye(n)
        for (i, j), c in self.combos.items():
            v = float(c.currentData())
            A[i, j], A[j, i] = v, 1 / v
            self.tbl.item(j, i + 1).setText(f"{1 / v:.2f}".rstrip("0").rstrip("."))
        self.weights, self.cr = mce.ahp_weights(A)
        ok = self.cr < mce.CR_LIMIT
        set_status(self.res, t("Bobot: ", "Weights: ") + ", ".join(f"{f} {w:.3f}" for f, w in zip(self.factors, self.weights))
                   + f"\nConsistency Ratio = {self.cr:.3f} " + (t("(konsisten, < 0,10)", "(consistent, < 0.10)") if ok else t("(tidak konsisten; tinjau ulang perbandingan)", "(inconsistent; revise the comparisons)")), "ok" if ok else "bad")
        self.btns.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)


__all__ = ["DriverDialog", "ConstraintDialog", "AhpDialog", "dialog_buttons"]
