"""Lapisan kompatibilitas QGIS 3.28+ (Qt5) dan QGIS 4.x (Qt6).

Semua import Qt lewat ``qgis.PyQt``. Enum Qt ditulis lengkap (scoped), yang berlaku
di PyQt5 5.15 maupun PyQt6. Enum QGIS yang berubah nama ditangani di sini.
"""
from __future__ import annotations

from qgis.core import Qgis, QgsMapLayerProxyModel
from qgis.gui import QgsFileWidget, QgsProjectionSelectionWidget

try:  # PyQt6 / QGIS 4
    from qgis.PyQt.QtGui import QAction  # noqa: F401
except ImportError:  # PyQt5 / QGIS 3
    from qgis.PyQt.QtWidgets import QAction  # noqa: F401


def _first(*getters):
    for g in getters:
        try:
            return g()
        except AttributeError:
            continue
    raise AttributeError("Enum tidak ditemukan pada versi QGIS ini.")


def raster_layer_filter():
    return _first(
        lambda: Qgis.LayerFilter.RasterLayer,
        lambda: QgsMapLayerProxyModel.Filter.RasterLayer,
        lambda: QgsMapLayerProxyModel.RasterLayer,
    )


def polygon_layer_filter():
    return _first(
        lambda: Qgis.LayerFilter.PolygonLayer,
        lambda: QgsMapLayerProxyModel.Filter.PolygonLayer,
        lambda: QgsMapLayerProxyModel.PolygonLayer,
    )


def vector_layer_filter():
    return _first(
        lambda: Qgis.LayerFilter.VectorLayer,
        lambda: QgsMapLayerProxyModel.Filter.VectorLayer,
        lambda: QgsMapLayerProxyModel.VectorLayer,
    )


def raster_or_vector_filter():
    return _first(
        lambda: Qgis.LayerFilter.RasterLayer | Qgis.LayerFilter.VectorLayer,
        lambda: QgsMapLayerProxyModel.Filter.RasterLayer | QgsMapLayerProxyModel.Filter.VectorLayer,
        lambda: QgsMapLayerProxyModel.RasterLayer | QgsMapLayerProxyModel.VectorLayer,
    )


def geometry_type(name: str):
    """'Polygon', 'Line', atau 'Point' untuk QgsRubberBand."""
    from qgis.core import QgsWkbTypes
    return _first(lambda: getattr(Qgis.GeometryType, name), lambda: getattr(QgsWkbTypes.GeometryType, name + "Geometry"),
                  lambda: getattr(QgsWkbTypes, name + "Geometry"))


def file_widget_get_directory():
    return _first(lambda: QgsFileWidget.StorageMode.GetDirectory, lambda: QgsFileWidget.GetDirectory)


def crs_not_set_option():
    return _first(
        lambda: QgsProjectionSelectionWidget.CrsOption.CrsNotSet,
        lambda: QgsProjectionSelectionWidget.CrsNotSet,
    )


def msg_level(name: str):
    """'Info', 'Warning', 'Critical', 'Success'."""
    return _first(lambda: getattr(Qgis.MessageLevel, name), lambda: getattr(Qgis, name))


def exec_dialog(dialog) -> int:
    """Jalankan dialog modal, lalu jadwalkan penghapusannya agar tidak menumpuk sebagai anak dock."""
    fn = getattr(dialog, "exec", None) or dialog.exec_
    result = fn()
    dialog.deleteLater()        # terjadi setelah pemanggil selesai membaca isinya
    return result
