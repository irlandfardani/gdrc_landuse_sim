"""Kelas utama plugin: ikon toolbar, menu Raster, dan dock GDRC Landuse/Landcover Prediction."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from qgis.core import QgsApplication
from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QToolBar

from .compat import QAction
from .i18n import load_lang_from_settings, t
from .ui.dock import AppState, GdrcDockWidget

MENU = "GDRC Landuse/Landcover Prediction"


class GdrcLandUseSimPlugin:
    def __init__(self, iface) -> None:
        self.iface = iface
        self.plugin_dir = Path(__file__).resolve().parent
        self.state = AppState()
        self.dock: Optional[GdrcDockWidget] = None
        self.toolbar = None
        self.actions: list = []

    # ------------------------------------------------------------------ QGIS hooks
    def initGui(self) -> None:  # noqa: N802
        load_lang_from_settings()
        icon = QIcon(str(self.plugin_dir / "resources" / "icon.png"))
        self.toolbar = self.iface.addToolBar(MENU)
        self.toolbar.setObjectName("GdrcLandUseSimToolbar")

        self.action_main = QAction(icon, "GDRC Landuse/Landcover Prediction", self.iface.mainWindow())
        self.action_main.setObjectName("GdrcLandUseSimOpen")
        self.action_main.setToolTip(t("Buka GDRC Landuse/Landcover Prediction — prediksi tutupan lahan",
                                      "Open GDRC Landuse/Landcover Prediction — land cover prediction"))
        self.action_main.triggered.connect(self.run)

        self.action_help = QAction(QgsApplication.getThemeIcon("/mActionHelpContents.svg"),
                                   t("Bantuan GDRC Landuse/Landcover Prediction", "GDRC Landuse/Landcover Prediction Help"), self.iface.mainWindow())
        self.action_help.setObjectName("GdrcLandUseSimHelp")
        self.action_help.triggered.connect(self._help)

        self.toolbar.addAction(self.action_main)
        for a in (self.action_main, self.action_help):
            self.iface.addPluginToRasterMenu(MENU, a)
            self.actions.append(a)

    def unload(self) -> None:
        for a in self.actions:
            self.iface.removePluginRasterMenu(MENU, a)
        self.actions = []
        if isinstance(self.toolbar, QToolBar):
            self.iface.mainWindow().removeToolBar(self.toolbar)
            self.toolbar.deleteLater()
        self.toolbar = None
        if self.dock is not None:
            self.dock.dispose()
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None

    # ------------------------------------------------------------------ dock
    def run(self) -> None:
        if self.dock is None:
            self.dock = GdrcDockWidget(self.iface, self.plugin_dir, self.state, self.iface.mainWindow())
            self.dock.languageChanged.connect(self._on_language_changed)
            self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.show()
        self.dock.raise_()

    def _on_language_changed(self, _lang: str) -> None:
        # bangun ulang dock setelah slot saat ini selesai (dock lama masih memanggil sinyal ini)
        QTimer.singleShot(0, self._rebuild_dock)

    def _rebuild_dock(self) -> None:
        old = self.dock
        self.dock = None
        if old is not None:
            old.dispose()
            self.iface.removeDockWidget(old)
            old.deleteLater()
        self.action_main.setToolTip(t("Buka GDRC Landuse/Landcover Prediction — prediksi tutupan lahan",
                                      "Open GDRC Landuse/Landcover Prediction — land cover prediction"))
        self.action_help.setText(t("Bantuan GDRC Landuse/Landcover Prediction", "GDRC Landuse/Landcover Prediction Help"))
        self.run()

    def _help(self) -> None:
        if self.dock is None:
            self.run()
        self.dock.show_help()
