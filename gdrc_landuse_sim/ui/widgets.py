"""Widget bantu bertema GDRC: kartu, tombol, tabel, gambar pratinjau."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

from qgis.PyQt.QtCore import QSize, Qt, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices, QPixmap
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..compat import exec_dialog
from ..i18n import t


def scale_font(w: QWidget, factor: float = 1.0, bold: Optional[bool] = None, italic: Optional[bool] = None) -> None:
    """Skala font relatif terhadap font QGIS pengguna (bukan ukuran piksel tetap)."""
    f = w.font()
    size = f.pointSizeF() if f.pointSizeF() > 0 else 9.0
    f.setPointSizeF(max(6.0, size * factor))
    if bold is not None:
        f.setBold(bold)
    if italic is not None:
        f.setItalic(italic)
    w.setFont(f)


def _repolish(w: QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)


class Card(QFrame):
    """Panel putih bersudut dengan judul, subjudul, dan lencana opsional."""

    def __init__(self, title: str, subtitle: str = "", badge: str = "", muted: bool = False,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        if muted:
            self.setProperty("muted", True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.title_label = QLabel(title)
        self.title_label.setProperty("cardTitle", True)
        self.title_label.setWordWrap(True)
        scale_font(self.title_label, 1.12, bold=True)
        head.addWidget(self.title_label, 1)
        self.badge_label = QLabel(badge)
        self.badge_label.setProperty("badge", "soon")
        scale_font(self.badge_label, 0.88, bold=True)
        self.badge_label.setVisible(bool(badge))
        head.addWidget(self.badge_label, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(head)
        if subtitle:
            outer.addWidget(hint(subtitle))
        self.body = QVBoxLayout()
        self.body.setSpacing(6)
        outer.addLayout(self.body)

    def add(self, item) -> None:
        if isinstance(item, QWidget):
            self.body.addWidget(item)
        else:
            self.body.addLayout(item)


def hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setProperty("hint", True)
    lab.setWordWrap(True)
    return lab


def badge(text: str, kind: str = "soon") -> QLabel:
    lab = QLabel(text)
    lab.setProperty("badge", kind)
    lab.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    scale_font(lab, 0.88, bold=True)
    return lab


def set_badge(lab: QLabel, text: str, kind: str) -> None:
    lab.setText(text)
    lab.setProperty("badge", kind)
    lab.setVisible(bool(text))
    _repolish(lab)


def set_status(lab: QLabel, text: str, kind: str = "") -> None:
    lab.setText(text)
    lab.setProperty("status", kind)
    _repolish(lab)


def primary_button(text: str, tooltip: str = "") -> QPushButton:
    b = QPushButton(text)
    b.setProperty("role", "primary")
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setMinimumHeight(34)
    if tooltip:
        b.setToolTip(tooltip)
    return b


def secondary_button(text: str, tooltip: str = "") -> QPushButton:
    b = QPushButton(text)
    b.setProperty("role", "secondary")
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        b.setToolTip(tooltip)
    return b


def row(*widgets, stretch_last: bool = False) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(6)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, QWidget):
            lay.addWidget(w)
        else:
            lay.addLayout(w)
    if stretch_last:
        lay.addStretch(1)
    return lay


def make_table(headers: Sequence[str], editable: bool = False, stretch_col: Optional[int] = None) -> QTableWidget:
    tbl = QTableWidget(0, len(headers))
    tbl.setHorizontalHeaderLabels(list(headers))
    tbl.verticalHeader().setVisible(False)
    tbl.setAlternatingRowColors(False)
    tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    if not editable:
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    hdr = tbl.horizontalHeader()
    hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    if stretch_col is not None:
        hdr.setSectionResizeMode(stretch_col, QHeaderView.ResizeMode.Stretch)
    else:
        hdr.setStretchLastSection(True)
    return tbl


def fill_table(tbl: QTableWidget, rows: Iterable[Sequence], align_numbers: bool = True) -> None:
    rows = list(rows)
    tbl.setRowCount(len(rows))
    for r, values in enumerate(rows):
        for c, v in enumerate(values):
            item = QTableWidgetItem(format_cell(v))
            if align_numbers and isinstance(v, (int, float)) and not isinstance(v, bool):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            tbl.setItem(r, c, item)
    fit_table_height(tbl)


def fit_table_height(tbl: QTableWidget, max_rows: int = 12) -> None:
    rows = min(tbl.rowCount(), max_rows)
    h = tbl.horizontalHeader().height() + 4
    for r in range(rows):
        h += tbl.rowHeight(r)
    if tbl.horizontalHeader().length() > 380:          # ruang untuk penggulung mendatar
        h += tbl.horizontalScrollBar().sizeHint().height()
    tbl.setMinimumHeight(h)
    tbl.setMaximumHeight(h + (0 if tbl.rowCount() <= max_rows else 2))


def format_number(v: float, decimals: int = 2) -> str:
    """Format angka sesuai bahasa: ID 1.234,56 ; EN 1,234.56."""
    from ..i18n import current_lang

    s = f"{v:,.{decimals}f}"
    if current_lang() == "id":
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    return s


def format_cell(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return format_number(v, 4 if (0 < abs(v) < 1) else 2)
    return str(v)


def compact_combos(w: QWidget) -> None:
    """Kombo boleh menyempit agar panel tidak lebih lebar daripada dock."""
    for c in w.findChildren(QComboBox):
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(6)
        c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


def scroll_page(content: QWidget) -> QScrollArea:
    content.setObjectName("GdrcPage")
    compact_combos(content)
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.Shape.NoFrame)
    sa.setWidget(content)
    return sa


def pwk_unisba() -> str:
    """Nama lembaga pada logo PWK Unisba."""
    return t("Program Studi Perencanaan Wilayah dan Kota, Universitas Islam Bandung (PWK Unisba)", "Urban and Regional Planning Study Program, Universitas Islam Bandung (PWK Unisba)")


def open_path(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class ClickableImage(QLabel):
    """Pratinjau gambar; klik untuk membuka penampil."""

    clicked = pyqtSignal(str)

    def __init__(self, path: str = "", max_width: int = 360, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._max_width = max_width
        self.path = ""
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #D0D7DE; border-radius: 6px; background: white; padding: 4px;")
        if path:
            self.set_image(path)

    def set_image(self, path: str) -> None:
        self.path = str(path)
        pm = QPixmap(self.path)
        if pm.isNull():
            self.setText(Path(path).name)
            return
        pm = pm.scaledToWidth(self._max_width, Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pm)
        self.setFixedSize(pm.width() + 10, pm.height() + 10)      # jangan dijepit tata letak
        self.setToolTip(t("Klik untuk memperbesar", "Click to enlarge") + f"\n{self.path}")

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self.path:
            self.clicked.emit(self.path)
        super().mouseReleaseEvent(event)


class ImageViewer(QDialog):
    """Penampil gambar grafik dengan tombol buka berkas/folder."""

    def __init__(self, path: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(Path(path).name)
        lay = QVBoxLayout(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        lab = QLabel()
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pm = QPixmap(path)
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry().size() if screen else QSize(1200, 800)
        target_w = min(pm.width(), int(avail.width() * 0.8))
        lab.setPixmap(pm.scaledToWidth(max(200, target_w), Qt.TransformationMode.SmoothTransformation))
        area.setWidget(lab)
        lay.addWidget(area)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        b_open = btns.addButton(t("Buka Berkas", "Open File"), QDialogButtonBox.ButtonRole.ActionRole)
        b_dir = btns.addButton(t("Buka Folder", "Open Folder"), QDialogButtonBox.ButtonRole.ActionRole)
        b_open.clicked.connect(lambda: open_path(path))
        b_dir.clicked.connect(lambda: open_path(os.path.dirname(path)))
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        self.resize(min(target_w + 60, avail.width()), min(int(pm.height() * target_w / max(pm.width(), 1)) + 110,
                                                          int(avail.height() * 0.9)))


def show_image(path: str, parent: Optional[QWidget] = None) -> None:
    exec_dialog(ImageViewer(path, parent))


class ImageGrid(QWidget):
    """Kisi pratinjau beberapa grafik (2 kolom)."""

    def __init__(self, parent: Optional[QWidget] = None, thumb_width: int = 180) -> None:
        super().__init__(parent)
        self._thumb = thumb_width
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)

    def set_images(self, paths: Sequence[str]) -> None:
        while self._lay.count():
            item = self._lay.takeAt(0)
            if item.layout():
                while item.layout().count():
                    w = item.layout().takeAt(0).widget()
                    if w:
                        w.deleteLater()
            elif item.widget():
                item.widget().deleteLater()
        paths = [p for p in paths if p and os.path.exists(p)]
        total = 0
        for i in range(0, len(paths), 2):
            h = QHBoxLayout()
            tall = 0
            for p in paths[i:i + 2]:
                img = ClickableImage(p, self._thumb)
                tall = max(tall, img.height())
                img.clicked.connect(lambda path: show_image(path, self))
                h.addWidget(img)
            h.addStretch(1)
            total += tall + self._lay.spacing()
            self._lay.addLayout(h)
        self.setMinimumHeight(total)
