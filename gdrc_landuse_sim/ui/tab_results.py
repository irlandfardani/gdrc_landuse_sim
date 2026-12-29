"""Tab 5 - Penjelajah hasil: analisis, kalibrasi, dan simulasi."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from qgis.PyQt.QtCore import QSize, Qt, pyqtSignal
from qgis.PyQt.QtGui import QMovie, QPixmap
from qgis.PyQt.QtWidgets import QComboBox, QFileDialog, QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ..i18n import t
from .widgets import Card, ImageGrid, hint, open_path, row, secondary_button


def run_kind(run_dir: Path) -> str:
    n = run_dir.name
    return "simulation" if "_simulation" in n else "calibration" if "_calibration" in n else "analysis"


def run_title(run_dir: Path) -> str:
    n = run_dir.name
    lab = {"simulation": t("Simulasi", "Simulation"), "calibration": t("Kalibrasi", "Calibration"), "analysis": t("Analisis perubahan", "Change analysis")}[run_kind(run_dir)]
    try:
        when = f"{n[6:8]}/{n[4:6]}/{n[:4]} {n[9:11]}:{n[11:13]}"
    except IndexError:
        when = n
    extra = n.rsplit("_", 1)[-1] if run_kind(run_dir) == "simulation" and n.rsplit("_", 1)[-1].isdigit() else ""
    return f"{lab}{' ' + extra if extra else ''}  ({when})"


class ResultsTab(QWidget):
    open_run_requested = pyqtSignal(str)
    load_maps_requested = pyqtSignal(str)

    def __init__(self, dock, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dock = dock
        self.run_dir = ""
        self._movie: Optional[QMovie] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)
        c = Card(t("Hasil yang Ditampilkan", "Results Shown"), t("Setiap proses menyimpan raster, tabel, grafik, log, dan konfigurasinya di folder sendiri.", "Every process stores its rasters, tables, charts, log and configuration in its own folder."))
        self.combo = QComboBox()
        self.combo.activated.connect(lambda *_: self.refresh(self.combo.currentData()))
        c.add(self.combo)
        self.run_label = hint(t("Belum ada hasil.", "No results yet."))
        self.run_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        c.add(self.run_label)
        b_open, b_pick = secondary_button(t("Buka Folder", "Open Folder")), secondary_button(t("Buka Hasil Lain…", "Open Other Results…"))
        self.b_maps = secondary_button(t("Muat Peta ke QGIS", "Load Maps into QGIS"))
        b_open.clicked.connect(lambda: self.run_dir and open_path(self.run_dir))
        b_pick.clicked.connect(self._pick_run)
        self.b_maps.clicked.connect(lambda: self.run_dir and self.load_maps_requested.emit(self.run_dir))
        c.add(row(self.b_maps, b_open, None))
        c.add(row(b_pick, None))
        lay.addWidget(c)

        self.c_gif = Card(t("Animasi", "Animation"))
        self.gif_combo = QComboBox()
        self.gif_combo.currentIndexChanged.connect(self._play)
        self.gif = QLabel()
        self.gif.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.b_gif = secondary_button(t("Buka Berkas", "Open File"))
        self.b_gif.clicked.connect(lambda: self.gif_combo.currentData() and open_path(self.gif_combo.currentData()))
        self.b_anim = secondary_button(t("Buat Animasi…", "Create Animation…"), t("Pilih tahun, delay time, loop count, dan format (GIF, PNG, WebP)", "Choose years, delay time, loop count and format (GIF, PNG, WebP)"))
        self.b_anim.clicked.connect(lambda: self.run_dir and self.dock.open_animator(self.run_dir))
        self.c_gif.add(row(self.b_anim, None))
        self.c_gif.add(row(self.gif_combo, self.b_gif))
        self.c_gif.add(self.gif)
        self.c_gif.setVisible(False)
        lay.addWidget(self.c_gif)

        c = Card(t("Grafik dan Peta", "Charts and Maps"), t("Klik gambar untuk memperbesar.", "Click an image to enlarge."))
        self.images = ImageGrid()
        c.add(self.images)
        lay.addWidget(c)
        c = Card(t("Tabel Statistik", "Statistical Tables"), t("Klik ganda untuk membuka. Tersedia CSV, dan XLSX bila openpyxl terpasang.", "Double-click to open. CSV, plus XLSX when openpyxl is installed."))
        self.tables = QListWidget()
        self.tables.setMinimumHeight(130)
        self.tables.itemDoubleClicked.connect(lambda it: open_path(it.data(Qt.ItemDataRole.UserRole)))
        c.add(self.tables)
        lay.addWidget(c)
        lay.addStretch(1)

    def _pick_run(self) -> None:
        d = QFileDialog.getExistingDirectory(self, t("Pilih folder hasil (berisi summary.json)", "Select a results folder (containing summary.json)"))
        if d:
            self.open_run_requested.emit(d)

    def _list_runs(self) -> None:
        runs = []
        if self.run_dir:
            parent = Path(self.run_dir).parent
            runs = sorted((p for p in parent.iterdir() if (p / "summary.json").exists()), key=lambda p: p.name, reverse=True)[:60]
        self.combo.blockSignals(True)
        self.combo.clear()
        for p in runs:
            self.combo.addItem(run_title(p), str(p))
        i = self.combo.findData(self.run_dir)
        self.combo.setCurrentIndex(i)
        self.combo.blockSignals(False)

    def refresh(self, run_dir: str) -> None:
        self.run_dir = str(Path(run_dir)) if run_dir else ""
        self._stop()
        if not self.run_dir or not os.path.isdir(self.run_dir):
            self.run_label.setText(t("Belum ada hasil.", "No results yet."))
            self.images.set_images([])
            self.tables.clear()
            self.c_gif.setVisible(False)
            return
        self._list_runs()
        self.run_label.setText(self.run_dir)
        d = Path(self.run_dir)
        self.images.set_images(sorted(str(p) for p in (d / "charts").glob("*.png")))
        self.tables.clear()
        for p in sorted((d / "tables").glob("*")):
            it = QListWidgetItem(p.name)
            it.setData(Qt.ItemDataRole.UserRole, str(p))
            self.tables.addItem(it)
        own = d / "animations"
        gifs = sorted(d.glob("*.gif")) + sorted((p for p in own.glob("*") if p.suffix.lower() in (".gif", ".webp", ".png") and ".part" not in p.name), key=lambda p: p.stat().st_mtime, reverse=True)
        names = {}
        if gifs:
            try:
                names = {s["slug"]: s["name"] for s in json.loads((d / "summary.json").read_text(encoding="utf-8")).get("scenarios", [])}
            except (OSError, ValueError):
                names = {}
        self.gif_combo.blockSignals(True)
        self.gif_combo.clear()
        for g in gifs:
            s = g.stem.replace("_animation", "")
            self.gif_combo.addItem(g.name if g.parent == own else names.get(s, s), str(g))
        self.gif_combo.blockSignals(False)
        self.gif_combo.setVisible(bool(gifs))
        self.b_gif.setVisible(bool(gifs))
        self.b_anim.setVisible(run_kind(d) != "calibration")
        self.c_gif.setVisible(bool(gifs) or run_kind(d) != "calibration")
        if gifs:
            self._play()

    def _stop(self) -> None:
        if self._movie is not None:
            self._movie.stop()
            self.gif.clear()
            self._movie = None

    def release_movie(self) -> None:
        """Lepaskan berkas animasi yang sedang diputar agar dapat ditimpa."""
        self._stop()
        self.gif.clear()

    def _play(self, *_):
        self._stop()
        p = self.gif_combo.currentData()
        if not p:
            return
        if p.lower().endswith(".png"):          # Qt tidak memutar PNG animasi; tampilkan gambar pertamanya
            self.gif.setPixmap(QPixmap(p).scaledToWidth(380, Qt.TransformationMode.SmoothTransformation))
            return
        m = QMovie(p)
        if not m.isValid():
            self.gif.setText(t("Pratinjau tidak tersedia. Klik Buka Berkas.", "Preview is not available. Click Open File."))
            return
        m.jumpToFrame(0)
        s = m.currentImage().size()
        if s.width() > 0:
            m.setScaledSize(QSize(380, int(380 * s.height() / s.width())))
        self.gif.setMovie(m)
        m.start()
        self._movie = m
