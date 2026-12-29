"""Alat peta untuk menggambar poligon wilayah studi (AOI)."""
from __future__ import annotations

from qgis.core import QgsGeometry, QgsPointXY
from qgis.gui import QgsMapTool, QgsRubberBand
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor

from ..compat import geometry_type


class AoiPolygonTool(QgsMapTool):
    """Klik kiri menambah titik, klik kanan atau Enter menutup poligon, Esc membatalkan."""

    finished = pyqtSignal(object)      # QgsGeometry dalam CRS kanvas
    aborted = pyqtSignal()

    def __init__(self, canvas) -> None:
        super().__init__(canvas)
        self.points: list[QgsPointXY] = []
        self.band = QgsRubberBand(canvas, geometry_type("Polygon"))
        self.band.setColor(QColor(30, 86, 160, 70))
        self.band.setStrokeColor(QColor("#1E56A0"))
        self.band.setWidth(2)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _draw(self, extra=None) -> None:
        self.band.reset(geometry_type("Polygon"))
        for p in self.points + ([extra] if extra is not None else []):
            self.band.addPoint(p, True)

    def canvasReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.RightButton:
            self._close()
        elif e.button() == Qt.MouseButton.LeftButton:
            self.points.append(e.mapPoint())
            self._draw()

    def canvasMoveEvent(self, e) -> None:  # noqa: N802
        if self.points:
            self._draw(e.mapPoint())

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._close()
        elif e.key() == Qt.Key.Key_Escape:
            self.clear()
            self.aborted.emit()

    def _close(self) -> None:
        if len(self.points) < 3:
            return
        g = QgsGeometry.fromPolygonXY([self.points])
        self.clear()
        self.finished.emit(g if g.isGeosValid() else g.makeValid())

    def clear(self) -> None:
        self.points = []
        self.band.reset(geometry_type("Polygon"))

    def deactivate(self) -> None:
        self.clear()
        super().deactivate()
