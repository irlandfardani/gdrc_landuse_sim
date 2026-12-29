"""Dialog Tentang & Pemeriksa Dependensi (spesifikasi 10.2)."""
from __future__ import annotations

import html
import importlib
import importlib.util
import shutil
import sys
import traceback
from pathlib import Path
from typing import Optional

from qgis.core import Qgis
from qgis.PyQt.QtCore import QProcess, Qt
from qgis.PyQt.QtGui import QPixmap
from qgis.PyQt.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..compat import exec_dialog
from ..i18n import t
from .widgets import fill_table, hint, make_table, pwk_unisba

# (modul import, nama pip, wajib?, kegunaan ID, kegunaan EN, versi plugin yang membutuhkan)
DEPENDENCIES = [
    ("numpy", "numpy", True, "Inti pemodelan raster", "Core raster modelling", "wajib"),
    ("osgeo.gdal", "GDAL", True, "Baca/tulis dan harmonisasi raster", "Raster I/O and harmonization", "wajib"),
    ("matplotlib", "matplotlib", True, "Grafik dan peta", "Charts and maps", "wajib"),
    ("PIL", "Pillow", True, "Animasi GIF", "GIF animation", "wajib"),
    ("scipy", "scipy", True, "Pangkat matriks, jarak, metrik lanskap", "Matrix power, distances, landscape metrics", "wajib"),
    ("openpyxl", "openpyxl", False, "Tabel Excel (CSV selalu dibuat)", "Excel tables (CSV is always written)", "opsional"),
    ("docx", "python-docx", False, "Laporan Word (Markdown selalu dibuat)", "Word report (Markdown is always written)", "opsional"),
    ("ee", "earthengine-api", False, "Unduhan Google Earth Engine", "Google Earth Engine downloads", "opsional"),
    ("sklearn", "scikit-learn", False, "ML lebih cepat dan HistGB (tanpa ini dipakai mesin bawaan)", "Faster ML and HistGB (the built-in engine is used without it)", "opsional"),
    ("xgboost", "xgboost", False, "Algoritma XGBoost", "XGBoost algorithm", "opsional"),
]


def check_dependencies() -> list[dict]:
    out = []
    for mod, pip, required, use_id, use_en, _ in DEPENDENCIES:
        version = ""
        error = ""
        details = ""
        found = importlib.util.find_spec(mod.split(".")[0]) is not None
        ok = found
        if found:
            try:
                m = importlib.import_module(mod)
                version = str(getattr(m, "__version__", "") or getattr(m, "VERSION", ""))
            except BaseException as exc:  # noqa: BLE001  (termasuk galat DLL/ABI)
                ok = False
                error = f"{type(exc).__name__}: {exc}".strip()
                details = traceback.format_exc()
        out.append({"module": mod, "pip": pip, "required": required, "ok": ok, "found": found, "error": error, "details": details,
                    "version": version, "use": t(use_id, use_en), "needed_from": t("wajib", "required") if required else t("opsional", "optional")})
    return out


def diagnostic_report(broken: list[dict]) -> str:
    """Laporan diagnosis lengkap: lingkungan Python QGIS + traceback tiap paket yang gagal."""
    import platform
    import site

    lines = [
        f"Python: {sys.version}",
        f"Executable: {sys.executable}",
        f"Prefix: {sys.prefix}",
        f"Platform: {platform.platform()}",
        f"User site: {getattr(site, 'USER_SITE', '')} (enabled={getattr(site, 'ENABLE_USER_SITE', '')})",
        "sys.path:",
        *[f"  {p}" for p in sys.path],
        "",
    ]
    for d in broken:
        lines += [f"===== {d['pip']} =====", d.get("details") or d["error"], ""]
    return "\n".join(lines)


def _status_text(d: dict) -> str:
    if d["ok"]:
        return "\u2714 " + t("terpasang", "installed")
    if d["found"]:
        return "\u26a0 " + t("gagal dimuat", "load error")
    return "\u2716 " + (t("WAJIB", "REQUIRED") if d["required"] else t("belum", "missing"))


class AboutDialog(QDialog):
    def __init__(self, logo_path: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Tentang GDRC Landuse/Landcover Prediction", "About GDRC Landuse/Landcover Prediction"))
        self.resize(660, 760)
        outer = QVBoxLayout(self)
        inner = QWidget()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(inner)
        outer.addWidget(area, 1)
        lay = QVBoxLayout(inner)
        logo = QLabel()
        pm = QPixmap(logo_path)
        if not pm.isNull():
            dpr = max(1.0, float(self.devicePixelRatioF()))
            pm = pm.scaledToHeight(int(80 * dpr), Qt.TransformationMode.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            logo.setPixmap(pm)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(logo)
        info = QLabel(
            f"<h3 style='color:#0F294A;margin:4px'>GDRC Landuse/Landcover Prediction {__version__}</h3>"
            + t("QGIS Spatio-Temporal LULC Prediction &amp; Spatial Policy Plugin",
                "QGIS Spatio-Temporal LULC Prediction &amp; Spatial Policy Plugin")
            + "<br>Geospatial and Disaster Research Center (GDRC)"
            + "<br>" + pwk_unisba().replace(", ", "<br>")
            + f"<br><i>Design by Irland Fardani @2026</i><br>QGIS {Qgis.version()} · GNU GPL v2+")
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setWordWrap(True)
        lay.addWidget(info)
        lay.addWidget(hint(t("Status pustaka Python. Tanpa pustaka opsional, fitur lain tetap berjalan.",
                             "Python library status. Everything else keeps working without the optional libraries.")))
        tbl = make_table([t("Pustaka", "Library"), "Status", t("Versi", "Version"), t("Kegunaan", "Used for"),
                          t("Dibutuhkan", "Needed")], stretch_col=3)
        deps = check_dependencies()
        fill_table(tbl, [[d["pip"], _status_text(d), d["version"], d["use"], d["needed_from"]] for d in deps],
                   align_numbers=False)
        for r, d in enumerate(deps):
            if d["error"]:
                tbl.item(r, 1).setToolTip(d["error"])
        lay.addWidget(tbl)
        missing = [d["pip"] for d in deps if not d["found"]]
        broken = [d for d in deps if d["found"] and not d["ok"]]
        if broken:
            dll = any(("dll" in d["error"].lower()) or ("vcomp" in d["error"].lower()) for d in broken)
            txt = t("<b>Terpasang tetapi gagal dimuat:</b>", "<b>Installed but failed to load:</b>") + "<br>" + \
                "<br>".join(f"&bull; <b>{html.escape(d['pip'])}</b>: <code>{html.escape(d['error'][:300])}</code>"
                            for d in broken)
            link = "<a href='https://aka.ms/vs/17/release/vc_redist.x64.exe'>aka.ms/vs/17/release/vc_redist.x64.exe</a>"
            txt += "<br>" + (t(
                "Penyebab paling umum di Windows: DLL OpenMP (vcomp140.dll) belum ada. Pasang "
                "<b>Microsoft Visual C++ Redistributable 2015\u20132022 (x64)</b> dari " + link + ", lalu buka ulang QGIS.",
                "Most common cause on Windows: the OpenMP DLL (vcomp140.dll) is missing. Install "
                "<b>Microsoft Visual C++ Redistributable 2015\u20132022 (x64)</b> from " + link + ", then restart QGIS.")
                if dll else t(
                "Pasang ulang paket tersebut ke Python QGIS (tombol di bawah) lalu buka ulang QGIS. Bila tetap gagal, "
                "kirim pesan galat di atas ke pengembang.",
                "Reinstall the package into the QGIS Python (button below) and restart QGIS. If it still fails, "
                "send the error above to the developer."))
            bl = QLabel(txt)
            bl.setTextFormat(Qt.TextFormat.RichText)
            bl.setWordWrap(True)
            bl.setOpenExternalLinks(True)
            bl.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            bl.setStyleSheet("background:#FFF4E0; border:1px solid #F3C98B; border-radius:6px; padding:6px;")
            lay.addWidget(bl)
            report = diagnostic_report(broken)
            det = QPlainTextEdit(report)
            det.setReadOnly(True)
            det.setMaximumHeight(150)
            det.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            lay.addWidget(det)
            b_copy_err = QPushButton(t("Salin Detail Galat (untuk dikirim ke pengembang)",
                                       "Copy Error Details (to send to the developer)"))
            b_copy_err.clicked.connect(lambda: QApplication.clipboard().setText(report))
            lay.addWidget(b_copy_err)
            missing = missing + [d["pip"] for d in broken]
        py = qgis_python_executable()
        env_lab = QLabel(
            t("Python yang dipakai QGIS: ", "Python used by QGIS: ")
            + f"<b>{sys.version.split()[0]}</b><br><code>{html.escape(py)}</code><br>"
            + t("Pustaka yang dipasang di Python lain (mis. Python 3.10 di Command Prompt biasa) "
                "<b>tidak terlihat</b> oleh QGIS. Pasang ke Python QGIS di atas.",
                "Libraries installed in another Python (e.g. Python 3.10 in a normal Command Prompt) are "
                "<b>not visible</b> to QGIS. Install them into the QGIS Python above."))
        env_lab.setTextFormat(Qt.TextFormat.RichText)
        env_lab.setWordWrap(True)
        env_lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(env_lab)
        self._missing = missing
        if missing:
            cmd = pip_command(missing)
            lab = QLabel(t("Cara manual: buka <b>OSGeo4W Shell</b> (menu Start \u2192 folder QGIS 3.40) lalu jalankan:",
                           "Manual way: open the <b>OSGeo4W Shell</b> (Start menu \u2192 QGIS 3.40 folder) and run:")
                         + f"<br><code>python -m pip install --user {' '.join(missing + pip_pins())}</code>")
            lab.setTextFormat(Qt.TextFormat.RichText)
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lay.addWidget(lab)
            self._cmd = cmd
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        if missing:
            b_inst = btns.addButton(t("Pasang ke Python QGIS", "Install into QGIS Python"),
                                    QDialogButtonBox.ButtonRole.ActionRole)
            b_inst.clicked.connect(self._install)
            b_copy = btns.addButton(t("Salin Perintah", "Copy Command"), QDialogButtonBox.ButtonRole.ActionRole)
            b_copy.clicked.connect(lambda: QApplication.clipboard().setText(
                f"python -m pip install --user {' '.join(missing + pip_pins())}"))
        btns.rejected.connect(self.reject)
        lay.addStretch(1)
        outer.addWidget(btns)

    def _install(self) -> None:
        pkgs = self._missing
        ok = QMessageBox.question(
            self, t("Pasang pustaka", "Install libraries"),
            t("Pustaka berikut akan dipasang ke Python QGIS dengan pip (--user):\n\n",
              "The following libraries will be installed into the QGIS Python with pip (--user):\n\n")
            + "\n".join("\u2022 " + p for p in pkgs)
            + t("\n\nButuh koneksi internet. Lanjutkan?", "\n\nAn internet connection is required. Continue?"))
        if ok != QMessageBox.StandardButton.Yes:
            return
        exec_dialog(PipInstallDialog(pkgs, self))
        self.accept()


def qgis_python_executable() -> str:
    """Path python.exe milik QGIS (bukan qgis-bin.exe)."""
    exe = Path(sys.executable)
    cands = []
    if "python" in exe.name.lower():
        cands.append(exe)
    if sys.platform.startswith("win"):
        cands += [Path(sys.prefix) / "python.exe", Path(sys.exec_prefix) / "python.exe", Path(sys.prefix) / "python3.exe"]
    else:
        cands += [Path(sys.prefix) / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}",
                  Path(sys.prefix) / "bin" / "python3"]
    for c in cands:
        if c.exists():
            return str(c)
    return shutil.which("python3") or shutil.which("python") or "python"


def pip_pins() -> list[str]:
    """Kunci versi numpy/scipy milik QGIS agar pip tidak menggantinya (GDAL dan QGIS bergantung padanya)."""
    out = []
    for name in ("numpy", "scipy"):
        try:
            v = str(getattr(importlib.import_module(name), "__version__", "") or "")
        except Exception:  # noqa: BLE001
            v = ""
        if v[:1].isdigit():
            out.append(f"{name}=={v}")
    return out


def pip_command(pkgs: list[str]) -> list[str]:
    return [qgis_python_executable(), "-m", "pip", "install", "--user", "--upgrade", "--disable-pip-version-check",
            *pkgs, *[p for p in pip_pins() if p.split("==")[0] not in pkgs]]


class PipInstallDialog(QDialog):
    """Menjalankan pip di Python QGIS dan menampilkan lognya (QProcess, tidak membekukan QGIS)."""

    def __init__(self, pkgs: list[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Memasang pustaka\u2026", "Installing libraries\u2026"))
        self.resize(720, 420)
        lay = QVBoxLayout(self)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        lay.addWidget(self.log)
        self.btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.btns.rejected.connect(self.reject)
        self.btns.setEnabled(False)
        lay.addWidget(self.btns)
        cmd = pip_command(pkgs)
        self.log.appendPlainText("$ " + " ".join(cmd) + "\n")
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(lambda e: self._done(-1, None))
        self.proc.start(cmd[0], cmd[1:])

    def _read(self) -> None:
        data = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        self.log.appendPlainText(data.rstrip())

    def _done(self, code, _status) -> None:
        self.btns.setEnabled(True)
        if code == 0:
            self.log.appendPlainText("\n" + t("SELESAI. Tutup lalu buka ulang QGIS agar pustaka baru terbaca.",
                                              "DONE. Restart QGIS so the new libraries are loaded."))
        else:
            self.log.appendPlainText("\n" + t(
                "GAGAL. Coba cara manual lewat OSGeo4W Shell. Bila muncul 'No module named pip', jalankan dulu: "
                "python -m ensurepip --user",
                "FAILED. Try the manual way in the OSGeo4W Shell. If you see 'No module named pip', first run: "
                "python -m ensurepip --user"))
