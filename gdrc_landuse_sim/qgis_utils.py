"""Utilitas QGIS: memuat raster berlegenda ke proyek, mencari layer, log."""
from __future__ import annotations

import os
from typing import Optional

from qgis.core import (
    QgsMessageLog,
    QgsPalettedRasterRenderer,
    QgsProject,
    QgsRasterLayer,
)
from qgis.PyQt.QtGui import QColor

from .compat import msg_level
from .core.legend import Legend

LOG_TAG = "GDRC Landuse/Landcover Prediction"


def log(message: str, level: str = "Info") -> None:
    QgsMessageLog.logMessage(message, LOG_TAG, msg_level(level))


def layer_path(layer) -> str:
    """Path berkas dari sumber layer raster (tanpa opsi tambahan '|...')."""
    if layer is None:
        return ""
    src = layer.source()
    return src.split("|")[0]


def find_layer_by_path(path: str) -> Optional[QgsRasterLayer]:
    norm = os.path.normcase(os.path.abspath(path))
    for lyr in QgsProject.instance().mapLayers().values():
        if isinstance(lyr, QgsRasterLayer):
            p = layer_path(lyr)
            if p and os.path.normcase(os.path.abspath(p)) == norm:
                return lyr
    return None


def ensure_raster_layer(path: str, name: Optional[str] = None) -> Optional[QgsRasterLayer]:
    """Kembalikan layer yang sudah ada untuk path ini, atau muat baru."""
    if not path or not os.path.exists(path):
        return None
    lyr = find_layer_by_path(path)
    if lyr is not None:
        return lyr
    lyr = QgsRasterLayer(path, name or os.path.splitext(os.path.basename(path))[0])
    if not lyr.isValid():
        return None
    QgsProject.instance().addMapLayer(lyr)
    return lyr


def apply_legend_style(layer: QgsRasterLayer, legend: Legend) -> None:
    classes = [QgsPalettedRasterRenderer.Class(c.code, QColor(c.color), c.name) for c in legend.classes]
    renderer = QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes)
    layer.setRenderer(renderer)
    layer.triggerRepaint()


def add_lulc_layers(paths_by_label: dict, legend: Legend, group_name: str) -> list:
    """Muat beberapa raster tutupan lahan ke satu grup layer dengan simbologi legenda."""
    project = QgsProject.instance()
    root = project.layerTreeRoot()
    group = root.findGroup(group_name) or root.insertGroup(0, group_name)
    added = []
    for label, path in paths_by_label.items():
        lyr = QgsRasterLayer(path, label)
        if not lyr.isValid():
            log(f"Failed to load {path}", "Warning")
            continue
        apply_legend_style(lyr, legend)
        project.addMapLayer(lyr, False)
        group.addLayer(lyr)
        added.append(lyr)
    # hanya layer terbaru yang terlihat agar peta tidak bertumpuk
    for node in group.findLayers()[1:]:
        node.setItemVisibilityChecked(False)
    return added


def add_file_layer(path: str, name: str, group_name: str = ""):
    """Muat raster atau vektor ke proyek (opsional ke dalam grup). Mengembalikan layer atau None."""
    from qgis.core import QgsVectorLayer

    from .core.spatial import is_raster_path
    lyr = QgsRasterLayer(path, name) if is_raster_path(path) else QgsVectorLayer(path, name, "ogr")
    if not lyr.isValid():
        log(f"Failed to load {path}", "Warning")
        return None
    project = QgsProject.instance()
    if not group_name:
        project.addMapLayer(lyr)
        return lyr
    root = project.layerTreeRoot()
    group = root.findGroup(group_name) or root.insertGroup(0, group_name)
    project.addMapLayer(lyr, False)
    group.addLayer(lyr)
    return lyr


def find_any_layer(path: str):
    """Layer proyek (raster/vektor) dengan sumber yang sama."""
    norm = os.path.normcase(str(path))
    for lyr in QgsProject.instance().mapLayers().values():
        if os.path.normcase(lyr.source()) == norm or os.path.normcase(lyr.source().split("|")[0]) == norm:
            return lyr
    return None


_EXPORTED: dict = {}      # (id layer, jumlah fitur, luas cakupan) -> GeoPackage hasil ekspor sesi ini


def layer_source_for_core(layer, export_dir: str) -> str:
    """Sumber layer yang dapat dibaca GDAL/OGR. Layer memori/WFS/PostGIS diekspor ke GeoPackage dulu."""
    from qgis.core import QgsProject as _P
    from qgis.core import QgsVectorFileWriter, QgsVectorLayer

    if layer is None:
        return ""
    if isinstance(layer, QgsRasterLayer):
        return layer_path(layer)
    if layer.providerType() == "ogr":
        src = layer.source()
        sub = layer.subsetString()
        if sub and "|subset=" not in src:
            src += f"|subset={sub}"
        return src
    if not isinstance(layer, QgsVectorLayer):
        return ""
    key = (layer.id(), layer.featureCount(), layer.extent().toString(3))
    if key in _EXPORTED and os.path.exists(_EXPORTED[key]):
        return _EXPORTED[key]
    import re
    import tempfile
    folder = os.path.join(export_dir or tempfile.gettempdir(), "inputs")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, re.sub(r"[^A-Za-z0-9_-]+", "_", layer.name())[:50] + ".gpkg")
    opt = QgsVectorFileWriter.SaveVectorOptions()
    opt.driverName = "GPKG"
    res = QgsVectorFileWriter.writeAsVectorFormatV3(layer, out, _P.instance().transformContext(), opt)
    if res[0] != QgsVectorFileWriter.WriterError.NoError:
        raise RuntimeError(str(res[1]))
    _EXPORTED[key] = out
    return out
