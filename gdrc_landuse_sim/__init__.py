"""GDRC Landuse/Landcover Prediction — QGIS Spatio-Temporal LULC Prediction & Spatial Policy Plugin.

Geospatial and Disaster Research Center (GDRC).
Design by Irland Fardani @2026.
"""

__version__ = "0.10.2"


def classFactory(iface):  # noqa: N802 (nama wajib dari QGIS)
    """Titik masuk yang dipanggil QGIS saat plugin dimuat."""
    from .plugin import GdrcLandUseSimPlugin

    return GdrcLandUseSimPlugin(iface)
