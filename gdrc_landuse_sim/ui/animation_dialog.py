"""Jendela pembuat animasi: pilihan tahun, jeda, jumlah putar, transisi, format, dan pratinjau."""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtGui import QPainter, QPixmap
from qgis.PyQt.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import animation as an
from ..i18n import current_lang, t
from .inputs import TITLE
from .tab_model import spin
from .theme import QSS
from .widgets import format_number, hint, make_table, open_path, primary_button, row, secondary_button, set_status

PREVIEW_W = 460
WIDTHS = (800, 1200, 1600, 1920, 3000)


class AnimationDialog(QDialog):
    def __init__(self, dock, run_dir: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent or dock)
        self.dock = dock
        self.src = an.load_source(run_dir)
        self.frames: list[an.Frame] = []
        self.added: list[an.Frame] = []
        self.files: list[str] = []
        self._pix: dict = {}                    # {(skenario, judul, path): QPixmap}
        self._seq: list = []
        self._pos = 0
        self._wait = False                      # pratinjau diminta saat proses lain berjalan
        self._out = ""
        self.setWindowTitle(t("Buat Animasi Tutupan Lahan", "Create a Land Cover Animation"))
        self.setModal(False)
        self.setStyleSheet(QSS)
        self.resize(960, 640)
        body = QHBoxLayout(self)
        left, right = QVBoxLayout(), QVBoxLayout()
        body.addLayout(left, 1)
        body.addLayout(right)

        # ------------------------------------------------------- tahun
        left.addWidget(QLabel("<b>" + t("1. Tahun yang dimasukkan", "1. Years to include") + "</b>"))
        self.scen = QComboBox()
        for s in self.src.sets:
            self.scen.addItem(s.name)
        f = QFormLayout()
        f.addRow(t("Skenario", "Scenario"), self.scen)
        self.y0, self.y1 = QComboBox(), QComboBox()
        f.addRow(t("Dari tahun", "From year"), row(self.y0, QLabel(t("sampai", "to")), self.y1, None))
        left.addLayout(f)
        self.tbl = make_table([t("Pakai", "Use"), t("Tahun", "Year"), t("Jenis", "Type"), t("Delay (1/100 dtk)", "Delay (1/100 s)")], editable=True, stretch_col=2)
        self.tbl.setMinimumHeight(190)
        left.addWidget(self.tbl, 1)
        self.b_add = secondary_button(t("Tambah Peta Tahun Lain…", "Add Maps of Other Years…"), t("Peta tutupan lahan dengan kode kelas yang sama, misalnya tahun-tahun di antara T1 dan T2", "Land cover maps with the same class codes, for example years between T1 and T2"))
        left.addLayout(row(self.b_add, None))
        if not any(fr.kind == "prediction" for s in self.src.sets for fr in s.frames):
            left.addWidget(hint(t("Hasil ini hanya berisi peta data. Untuk menyertakan tahun prediksi, pilih hasil simulasi di Tab 5.", "These results contain observed maps only. To include predicted years, choose simulation results on Tab 5.")))

        # ------------------------------------------------------- pengaturan
        left.addWidget(QLabel("<b>" + t("2. Pengaturan", "2. Settings") + "</b>"))
        f = QFormLayout()
        self.delay = spin(an.MIN_DELAY, 6000, 100, t("Lama tampil setiap peta. Berlaku untuk semua tahun; delay tiap tahun dapat diubah di tabel.", "How long each map is shown. Applies to every year; individual delays can be changed in the table."), 10)
        self.sec = QLabel("")
        f.addRow(t("Delay time (1/100 detik)", "Delay time (1/100 s)"), row(self.delay, self.sec, None))
        self.loops = spin(0, 1000, 0, t("0 = berulang terus. 3 = diputar tiga kali lalu berhenti di tahun terakhir.", "0 = loops forever. 3 = plays three times, then stops at the last year."))
        self.loops.setSpecialValueText(t("Terus-menerus", "Forever"))
        f.addRow(t("Loop count (jumlah putar)", "Loop count (times played)"), row(self.loops, None))
        self.fade = spin(0, 10, 0, t("Jumlah gambar peralihan antartahun. Warna campuran saat peralihan bukan kelas lahan. Ukuran berkas membesar.", "Number of in-between images from one year to the next. Blended colours are not land cover classes. The file gets larger."))
        self.fade.setSpecialValueText(t("Tidak ada", "None"))
        f.addRow(t("Transisi memudar", "Crossfade"), row(self.fade, None))
        self.title = QLineEdit()
        self.title.setPlaceholderText(t("Tutupan Lahan", "Land Cover"))
        f.addRow(t("Judul", "Title"), self.title)
        self.fmt = QComboBox()
        for k in an.available_formats():
            self.fmt.addItem(an.format_label(k), k)
        f.addRow(t("Format keluaran", "Output format"), self.fmt)
        self.fmt_note = hint("")
        f.addRow("", self.fmt_note)
        self.width_px = QComboBox()
        for w in WIDTHS:
            self.width_px.addItem(f"{w} px", w)
        self.width_px.setCurrentIndex(1)
        f.addRow(t("Lebar gambar", "Image width"), row(self.width_px, None))
        left.addLayout(f)

        # ------------------------------------------------------- pratinjau
        right.addWidget(QLabel("<b>" + t("Pratinjau", "Preview") + "</b>"))
        self.view = QLabel()
        self.view.setFixedWidth(PREVIEW_W)
        self.view.setMinimumHeight(300)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setStyleSheet("background: #FFFFFF; border: 1px solid #D0D7DE; color: #5B6B7C;")
        right.addWidget(self.view)
        self.b_play = secondary_button(t("Hentikan", "Pause"))
        self.total = QLabel("")
        right.addLayout(row(self.b_play, self.total, None))
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.msg)
        right.addStretch(1)
        self.b_make = primary_button(t("Buat dan Simpan…", "Create and Save…"))
        self.b_open = secondary_button(t("Buka Berkas", "Open File"))
        self.b_dir = secondary_button(t("Buka Folder", "Open Folder"))
        b_close = secondary_button(t("Tutup", "Close"))
        self.b_open.setVisible(False)
        self.b_dir.setVisible(False)
        right.addLayout(row(self.b_open, self.b_dir, None))
        right.addLayout(row(self.b_make, None, b_close))

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self._retitle = QTimer(self)
        self._retitle.setSingleShot(True)
        self._retitle.setInterval(700)
        self._retitle.timeout.connect(self.preview)
        self.scen.currentIndexChanged.connect(self._load_set)
        self.y0.activated.connect(lambda *_: self._range())
        self.y1.activated.connect(lambda *_: self._range())
        self.tbl.itemChanged.connect(self._changed)
        self.b_add.clicked.connect(self._add_maps)
        self.delay.valueChanged.connect(self._all_delays)
        self.loops.valueChanged.connect(self._timing)
        self.fade.valueChanged.connect(self._timing)
        self.fmt.currentIndexChanged.connect(self._format)
        self.title.textChanged.connect(lambda *_: self._retitle.start())
        self.b_play.clicked.connect(self._toggle)
        self.b_make.clicked.connect(self.make)
        self.b_open.clicked.connect(lambda: self.files and open_path(self.files[0]))
        self.b_dir.clicked.connect(lambda: self.files and open_path(str(Path(self.files[0]).parent)))
        b_close.clicked.connect(self.close)
        self._load_set()
        self._format()

    # ================================================================== tahun
    def _kind(self, k: str) -> str:
        return {"data": t("Data", "Observed"), "added": t("Data tambahan", "Added map"), "prediction": t("Prediksi", "Prediction")}[k]

    def _load_set(self, *_) -> None:
        """Isi tabel dari skenario terpilih; centang dan jeda yang sudah diatur dipertahankan."""
        old = {fr.year: (fr.delay, self.tbl.item(r, 0).checkState()) for r, fr in enumerate(self.frames)}
        base = self.src.sets[self.scen.currentIndex()].frames
        self.frames = sorted([replace(x) for x in base + self.added], key=lambda x: x.year)
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self.frames))
        for r, x in enumerate(self.frames):
            x.delay, on = old.get(x.year, (self.delay.value(), Qt.CheckState.Checked))
            c = QTableWidgetItem("")
            c.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            c.setCheckState(on)
            y, k = QTableWidgetItem(str(x.year)), QTableWidgetItem(self._kind(x.kind))
            k.setToolTip(x.path)
            for it in (y, k):
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            d = QTableWidgetItem(str(x.delay))
            d.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            for j, it in enumerate((c, y, k, d)):
                self.tbl.setItem(r, j, it)
        self.tbl.blockSignals(False)
        for combo in (self.y0, self.y1):
            combo.clear()
            for x in self.frames:
                combo.addItem(str(x.year), x.year)
        self._sync_range()
        self.preview()

    def _on(self, r: int) -> bool:
        return self.tbl.item(r, 0).checkState() == Qt.CheckState.Checked

    def chosen(self) -> list[an.Frame]:
        return [x for r, x in enumerate(self.frames) if self._on(r)]

    def _sync_range(self) -> None:
        """Kotak dari-sampai mengikuti tahun pertama dan terakhir yang dicentang."""
        ys = [x.year for x in self.chosen()]
        if ys:
            self.y0.setCurrentIndex(self.y0.findData(ys[0]))
            self.y1.setCurrentIndex(self.y1.findData(ys[-1]))

    def _range(self) -> None:
        a, b = self.y0.currentData(), self.y1.currentData()
        a, b = min(a, b), max(a, b)
        self.tbl.blockSignals(True)
        for r, x in enumerate(self.frames):
            self.tbl.item(r, 0).setCheckState(Qt.CheckState.Checked if a <= x.year <= b else Qt.CheckState.Unchecked)
        self.tbl.blockSignals(False)
        self._sync_range()
        self._timing()

    def _changed(self, it: QTableWidgetItem) -> None:
        if it.column() == 3:
            x = self.frames[it.row()]
            try:
                x.delay = min(6000, max(an.MIN_DELAY, round(float(it.text().replace(",", ".")))))
            except ValueError:
                pass
            self.tbl.blockSignals(True)
            it.setText(str(x.delay))
            self.tbl.blockSignals(False)
        elif it.column() == 0:
            self._sync_range()
        self._timing()

    def _all_delays(self, v: int) -> None:
        self.tbl.blockSignals(True)
        for r, x in enumerate(self.frames):
            x.delay = v
            self.tbl.item(r, 3).setText(str(v))
        self.tbl.blockSignals(False)
        self._timing()

    def _add_maps(self) -> None:
        start = str(Path(self.dock.collect_config().input("T2").path or self.src.run_dir).parent)
        paths, _ = QFileDialog.getOpenFileNames(self, t("Pilih peta tutupan lahan", "Select land cover maps"), start, "Raster (*.tif *.tiff *.img *.vrt *.asc);;" + t("Semua berkas", "All files") + " (*)")
        skipped = []
        for p in paths:
            y = an.guess_year(p)
            if y is None:
                y, ok = QInputDialog.getInt(self, TITLE, t(f"Tahun untuk {Path(p).name}:", f"Year of {Path(p).name}:"), 2000, 1900, 2099)
                if not ok:
                    continue
            if any(x.year == y for x in self.frames + self.added):
                skipped.append(str(y))
                continue
            self.added.append(an.Frame(y, p, "added", self.delay.value()))
        if skipped:
            set_status(self.msg, t("Dilewati karena tahunnya sudah ada: ", "Skipped because the year is already listed: ") + ", ".join(skipped) + ".", "warn")
        if len(skipped) < len(paths):
            self._load_set()

    # ================================================================== pratinjau
    def _key(self, x: an.Frame) -> tuple:
        return self.scen.currentText() if x.kind == "prediction" else "", self.title.text().strip(), x.path

    def preview(self) -> None:
        """Gambar bingkai yang belum ada dalam ukuran kecil, lalu putar."""
        need = [x for x in self.frames if self._key(x) not in self._pix]
        if not need:
            self._timing()
            return
        if self.dock.busy():
            self._wait = True
            self.view.setText(t("Pratinjau dibuat setelah proses yang sedang berjalan selesai.", "The preview is made when the running process has finished."))
            return
        src, name, title, lang, logo, keys = self.src, self.scen.currentText(), self.title.text().strip(), current_lang(), self.dock._logo(), [self._key(x) for x in need]
        ratio = max(1.0, float(self.devicePixelRatioF()))
        if not self._pix:
            self.view.setText(t("Menyiapkan pratinjau…", "Preparing the preview…"))

        def fn(prog, cancel):
            tmp = tempfile.mkdtemp(prefix="gdrc_prev_")
            try:
                return tmp, an.render_frames(src, name, need, tmp, int(PREVIEW_W * ratio), title, lang, logo, lambda f, m: prog(100 * f, m), cancel)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise

        def done(res):
            tmp, files = res
            for k, p in zip(keys, files):
                px = QPixmap(p)
                px.setDevicePixelRatio(ratio)
                self._pix[k] = px
            shutil.rmtree(tmp, ignore_errors=True)
            self.preview()                      # judul atau skenario mungkin berganti selama menggambar
        self.dock.start_task(t("Membuat pratinjau animasi", "Preparing the animation preview"), fn, done)

    def _timing(self, *_) -> None:
        """Susun ulang urutan putar dan keterangan waktu."""
        self.sec.setText("= " + format_number(self.delay.value() / 100, 2) + t(" detik per peta", " s per map"))
        xs = self.chosen()
        seq = an._sequence(len(xs), [x.delay for x in xs], self.fade.value())
        self._seq = [(self._key(xs[a]), self._key(xs[b]), w, d) for a, b, w, d in seq]
        sec = sum(s[3] for s in seq) / 100
        n = self.loops.value()
        self.total.setText(t(f"{len(xs)} tahun, {format_number(sec, 1)} detik per putaran", f"{len(xs)} years, {format_number(sec, 1)} s per loop") + ("" if n == 0 else f" × {n}"))
        self._pos = min(self._pos, max(0, len(self._seq) - 1))
        if self.isVisible() and self.b_play.property("paused") is not True:
            self._show()

    def _show(self) -> None:
        if not self._seq:
            self.timer.stop()
            self.view.setText(t("Centang tahun yang ingin dimasukkan.", "Tick the years to include."))
            return
        a, b, w, d = self._seq[self._pos % len(self._seq)]
        pa, pb = self._pix.get(a), self._pix.get(b)
        if pa is None or pb is None:
            return
        if a != b:
            mix = QPixmap(pa)
            p = QPainter(mix)
            p.setOpacity(w)
            p.drawPixmap(0, 0, pb)
            p.end()
            pa = mix
        self.view.setPixmap(pa)
        self.timer.start(10 * d)

    def _tick(self) -> None:
        self._pos = (self._pos + 1) % max(1, len(self._seq))
        self._show()

    def _toggle(self) -> None:
        paused = self.b_play.property("paused") is not True
        self.b_play.setProperty("paused", paused)
        self.b_play.setText(t("Putar", "Play") if paused else t("Hentikan", "Pause"))
        self.timer.stop() if paused else self._show()

    def _format(self, *_) -> None:
        k = self.fmt.currentData()
        moving = k in ("gif", "apng", "webp")
        self.fmt_note.setText({
            "gif": t("Paling luas didukung: PowerPoint, Word, dan web.", "Most widely supported: PowerPoint, Word and the web."),
            "apng": t("Bergerak di peramban. Program lain bisa hanya menampilkan gambar pertama.", "Plays in web browsers. Other programs may show only the first image."),
            "webp": t("Berkas paling kecil, untuk web.", "Smallest file, for the web."),
            "png": t("Satu gambar per tahun, disimpan dalam satu folder.", "One image per year, saved in a folder."),
            "sheet": t("Semua tahun berdampingan dengan satu legenda, untuk naskah.", "All years side by side with one legend, for manuscripts.")}[k])
        for w in (self.delay, self.loops, self.fade):
            w.setEnabled(moving)

    def set_busy(self, busy: bool) -> None:
        self.b_make.setEnabled(not busy)
        if not busy and self._wait and self.isVisible():
            self._wait = False
            QTimer.singleShot(0, self.preview)

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self._timing()

    def closeEvent(self, e) -> None:  # noqa: N802
        self.timer.stop()
        self._retitle.stop()
        super().closeEvent(e)

    # ================================================================== simpan
    def default_path(self) -> str:
        xs, s, k = self.chosen() or self.frames, self.src.sets[self.scen.currentIndex()], self.fmt.currentData()
        tag = {"apng": "animation", "png": "maps", "sheet": "sheet"}.get(k, "animation")
        return str(Path(self.src.run_dir) / "animations" / f"{tag}_{s.slug}_{xs[0].year}-{xs[-1].year}{an.EXTENSIONS[k]}")

    def make(self) -> None:
        xs, k = [replace(x) for x in self.chosen()], self.fmt.currentData()
        if len(xs) < (1 if k in ("png", "sheet") else 2):
            QMessageBox.warning(self, TITLE, t("Centang minimal dua tahun.", "Tick at least two years."))
            return
        start = Path(self.default_path())
        if self._out:
            start = Path(self._out).parent / start.name
        else:
            start.parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, t("Simpan animasi", "Save the animation"), str(start), f"{an.format_label(k).split(' (')[0]} (*{an.EXTENSIONS[k]})")
        if not path:
            return
        self._out = path
        self.dock.tab_results.release_movie()       # Windows menolak menimpa berkas yang sedang diputar
        src, name, title, lang, logo = self.src, self.scen.currentText(), self.title.text().strip(), current_lang(), self.dock._logo()
        loops, fade, width = self.loops.value(), self.fade.value(), self.width_px.currentData()
        set_status(self.msg, t("Membuat berkas…", "Creating the file…"), "")
        self.dock.start_task(t("Membuat animasi", "Creating the animation"),
                             lambda p, c: an.create(src, name, xs, path, k, loops, fade, width, title, lang, logo, lambda f, m: p(100 * f, m), c), self._made)

    def _made(self, files: list) -> None:
        self.files = files
        mb = sum(Path(p).stat().st_size for p in files) / 1e6
        where = files[0] if len(files) == 1 else t(f"{len(files)} berkas di ", f"{len(files)} files in ") + str(Path(files[0]).parent)
        set_status(self.msg, t("Tersimpan: ", "Saved: ") + f"{where} ({format_number(mb, 2)} MB)", "ok")
        self.b_open.setVisible(True)
        self.b_dir.setVisible(True)
        self.dock.tab_results.refresh(self.dock.tab_results.run_dir)
