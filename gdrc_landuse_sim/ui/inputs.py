"""Widget masukan: pemilih layer, daftar centang, pratinjau kurva fuzzy."""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
from qgis.gui import QgsMapLayerComboBox
from qgis.PyQt.QtCore import QPointF, Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor, QPainter, QPen, QPolygonF
from qgis.PyQt.QtWidgets import QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QMessageBox, QToolButton, QWidget

from ..compat import polygon_layer_filter, raster_layer_filter, raster_or_vector_filter, vector_layer_filter
from ..core import fuzzy
from ..i18n import t
from ..qgis_utils import add_file_layer, find_any_layer, layer_source_for_core

TITLE = "GDRC Landuse/Landcover Prediction"
FILTERS = {"raster": raster_layer_filter, "vector": vector_layer_filter, "polygon": polygon_layer_filter, "any": raster_or_vector_filter}


class LayerPicker(QWidget):
    """Kombinasi layer QGIS dengan tombol tambah dari berkas."""

    changed = pyqtSignal()

    def __init__(self, kind: str = "any", export_dir: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.export_dir = export_dir
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.combo = QgsMapLayerComboBox()
        self.combo.setAllowEmptyLayer(True)
        self.set_kind(kind)
        self.combo.setLayer(None)
        b = QToolButton()
        b.setText("…")
        b.setToolTip(t("Tambah dari berkas", "Add from file"))
        b.clicked.connect(self._browse)
        lay.addWidget(self.combo, 1)
        lay.addWidget(b)
        self.combo.layerChanged.connect(lambda *_: self.changed.emit())

    def set_kind(self, kind: str) -> None:
        self.kind = kind
        self.combo.setFilters(FILTERS[kind]())

    def _browse(self) -> None:
        ras = "Raster (*.tif *.tiff *.img *.asc *.vrt *.jp2)"
        vec = t("Vektor", "Vector") + " (*.shp *.gpkg *.geojson *.json *.kml *.gml)"
        flt = {"raster": ras, "vector": vec, "polygon": vec, "any": f"{vec};;{ras}"}[self.kind]
        path, _ = QFileDialog.getOpenFileName(self, t("Pilih berkas", "Select file"), "", flt + ";;" + t("Semua berkas", "All files") + " (*)")
        if path:
            self.set_path(path)

    def set_path(self, path: str) -> None:
        if not path:
            self.combo.setLayer(None)
            return
        lyr = find_any_layer(path)
        if lyr is None and os.path.exists(path.split("|")[0]):
            lyr = add_file_layer(path, os.path.splitext(os.path.basename(path.split("|")[0]))[0])
        if lyr is None:
            QMessageBox.warning(self, TITLE, t("Berkas tidak dapat dibuka: ", "The file cannot be opened: ") + path)
            return
        self.combo.setLayer(lyr)

    def layer(self):
        return self.combo.currentLayer()

    def path(self) -> str:
        return layer_source_for_core(self.layer(), self.export_dir)

    def name(self) -> str:
        lyr = self.layer()
        return lyr.name() if lyr is not None else ""


class CheckList(QListWidget):
    """Daftar item bercentang; data = nilai, teks = label."""

    def __init__(self, parent: Optional[QWidget] = None, rows: int = 5) -> None:
        super().__init__(parent)
        self.setMaximumHeight(rows * 22 + 8)

    def set_items(self, items: Sequence[tuple], checked=()) -> None:
        self.clear()
        on = {str(c) for c in checked}
        for value, label in items:
            it = QListWidgetItem(str(label))
            it.setData(Qt.ItemDataRole.UserRole, value)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if str(value) in on else Qt.CheckState.Unchecked)
            self.addItem(it)

    def checked(self) -> list:
        return [self.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.count()) if self.item(i).checkState() == Qt.CheckState.Checked]


class CurvePreview(QWidget):
    """Kurva fungsi keanggotaan fuzzy."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(110)
        self.func, self.a, self.b, self.auto = "linear_dec", 0.0, 1.0, True

    def set_curve(self, func: str, a: float, b: float, auto: bool = False) -> None:
        self.func, self.a, self.b, self.auto = func, a, b, auto
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h, m = self.width(), self.height(), 24
        p.fillRect(self.rect(), QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#D0D7DE"), 1))
        p.drawRect(m, 8, w - 2 * m, h - 32)
        if self.b <= self.a:
            return
        pad = 0.25 * (self.b - self.a)
        x = np.linspace(self.a - pad, self.b + pad, 160)
        y = fuzzy.membership(x, self.func, self.a, self.b)
        pts = QPolygonF([QPointF(m + i / 159 * (w - 2 * m), 8 + (1 - float(v)) * (h - 32)) for i, v in enumerate(y)])
        p.setPen(QPen(QColor("#1E56A0"), 2.2))
        p.drawPolyline(pts)
        p.setPen(QColor("#5B6B7C"))
        for v, lab, pct in ((self.a, "a", "P1"), (self.b, "b", "P99")):
            px = m + (v - x[0]) / (x[-1] - x[0]) * (w - 2 * m)
            p.drawText(QPointF(px - 4, h - 8), f"{lab} = {pct if self.auto else format(v, 'g')}")
        p.drawText(QPointF(4, 16), "1")
        p.drawText(QPointF(4, h - 26), "0")
        p.end()
