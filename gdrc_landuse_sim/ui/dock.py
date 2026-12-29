"""Dock utama GDRC Landuse/Landcover Prediction: header berlogo, 6 tab wizard, footer berprogres dan kredit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from qgis.core import QgsApplication
from qgis.gui import QgsDockWidget
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QPixmap
from qgis.PyQt.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..compat import exec_dialog, msg_level
from ..core import ai, report, simulation
from ..core.ca_engine import CAParams
from ..core.legend import Legend
from ..core.project import PROJECT_EXT, ProjectConfig
from ..core.runner import AnalysisResult, ProjectionResult, run_change_analysis, run_markov_projection
from ..i18n import current_lang, save_lang_to_settings, t
from ..qgis_utils import add_file_layer, add_lulc_layers, log
from ..tasks.worker import WorkerTask
from .animation_dialog import AnimationDialog
from .dialogs import AboutDialog
from .fetch_dialog import FetchDialog
from .tab_data import DataTab
from .tab_factors import FactorsTab
from .tab_model import ModelTab
from .tab_report import ReportTab
from .tab_results import ResultsTab, run_kind
from .tab_simulation import SimulationTab
from .theme import QSS
from .widgets import open_path, primary_button, pwk_unisba, scale_font, scroll_page, secondary_button, set_status

CREDIT = "Design by Irland Fardani @2026"
TITLE = "GDRC Landuse/Landcover Prediction"


class AppState:
    """Keadaan plugin yang bertahan saat dock dibangun ulang (mis. ganti bahasa)."""

    def __init__(self) -> None:
        self.config = ProjectConfig()
        self.result: Optional[AnalysisResult] = None
        self.projection: Optional[ProjectionResult] = None
        self.calibration: Optional[dict] = None
        self.simulation: Optional[dict] = None
        self.project_file = ""


class GdrcDockWidget(QgsDockWidget):
    closingPlugin = pyqtSignal()
    languageChanged = pyqtSignal(str)

    def __init__(self, iface, plugin_dir: Path, state: AppState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.iface = iface
        self.plugin_dir = Path(plugin_dir)
        self.state = state
        self._task: Optional[WorkerTask] = None
        self._fetch: Optional[FetchDialog] = None
        self._anim: Optional[AnimationDialog] = None
        self._gate = "none"
        self._ready = False
        self._disposed = False
        self.setObjectName("GdrcLandUseSimDock")
        self.setWindowTitle("GDRC Landuse/Landcover Prediction")

        root = QWidget()
        root.setObjectName("GdrcRoot")
        root.setStyleSheet(QSS)
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._build_header())

        self.tabs = QTabWidget()
        self.tabs.setObjectName("GdrcTabs")
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setDocumentMode(True)
        self.tab_data = DataTab(self)
        self.tab_model = ModelTab(self)
        self.tab_factors = FactorsTab(self)
        self.tab_sim = SimulationTab(self)
        self.tab_results = ResultsTab(self)
        self.tab_report = ReportTab(self)
        pages = [
            (self.tab_data, t("1 Data", "1 Data"), t("Peta tutupan lahan dan analisis perubahan", "Land cover maps and change analysis")),
            (self.tab_factors, t("2 Faktor", "2 Factors"), t("Faktor pendorong, pembatas, RTRW, dan KRB", "Driving factors, constraints, spatial plan and hazard zones")),
            (self.tab_model, t("3 Model", "3 Model"), t("Pengaturan model dan gerbang kalibrasi", "Model setup and calibration gate")),
            (self.tab_sim, t("4 Simulasi", "4 Simulation"), t("Skenario dan simulasi", "Scenarios and simulation")),
            (self.tab_results, t("5 Hasil", "5 Results"), t("Peta, grafik, tabel, dan animasi", "Maps, charts, tables and animation")),
            (self.tab_report, t("6 Laporan", "6 Report"), t("Penyusun laporan", "Report builder")),
        ]
        for i, (w, title, tip) in enumerate(pages):
            self.tabs.addTab(scroll_page(w), title)
            self.tabs.setTabToolTip(i, tip)
        v.addWidget(self.tabs, 1)
        v.addWidget(self._build_nav())
        v.addWidget(self._build_footer())
        self.setWidget(root)
        self.setMinimumWidth(460)

        self.tab_data.run_requested.connect(self.start_analysis)
        self.tab_data.load_maps_requested.connect(self.load_maps)
        self.tab_data.open_run_requested.connect(self.open_run_folder)
        self.tab_sim.projection_requested.connect(self.run_projection)
        self.tab_results.open_run_requested.connect(self.load_run)
        self.tab_results.load_maps_requested.connect(self.load_run_maps)
        self._pages = (self.tab_data, self.tab_factors, self.tab_model, self.tab_sim, self.tab_report)
        self._ready = True
        self._apply_state()
        self.legend_changed()
        self.set_busy(False)
        self.tabs.currentChanged.connect(lambda *_: self.nav_changed())
        for w in self.tab_data.years.values():
            w.valueChanged.connect(lambda *_: self.nav_changed())
        for w in self.tab_data.combos.values():
            w.layerChanged.connect(lambda *_: self.nav_changed())

    # ================================================================== tata letak
    def _build_header(self) -> QFrame:
        hdr = QFrame()
        hdr.setObjectName("GdrcHeader")
        outer = QVBoxLayout(hdr)
        outer.setContentsMargins(12, 10, 10, 8)
        outer.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(8)
        logos = QHBoxLayout()
        logos.setSpacing(6)
        self.logos: list[QLabel] = []
        for name, tip in (("logo_badge.png", "Geospatial and Disaster Research Center (GDRC)"), ("logo_pwk_badge.png", pwk_unisba())):
            logo = QLabel()
            pm = QPixmap(str(self.plugin_dir / "resources" / name))
            if not pm.isNull():
                dpr = max(1.0, float(self.devicePixelRatioF()))
                pm = pm.scaledToHeight(int(42 * dpr), Qt.TransformationMode.SmoothTransformation)
                pm.setDevicePixelRatio(dpr)
                logo.setPixmap(pm)
            logo.setToolTip(tip)
            logos.addWidget(logo)
            self.logos.append(logo)
        top.addLayout(logos)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("GDRC Landuse/Landcover\nPrediction")
        title.setObjectName("GdrcTitle")
        scale_font(title, 1.16, bold=True)
        sub = QLabel("Geospatial & Disaster Research Center")
        sub.setObjectName("GdrcSubtitle")
        sub.setWordWrap(True)
        scale_font(sub, 0.84)
        titles.addWidget(title)
        titles.addWidget(sub)
        top.addLayout(titles, 1)
        lang_box = QHBoxLayout()
        lang_box.setSpacing(0)
        self.lang_buttons: dict[str, QToolButton] = {}
        for code, label in (("en", "EN"), ("id", "ID")):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setChecked(current_lang() == code)
            b.setProperty("langbtn", True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(t("Bahasa antarmuka & laporan", "Interface & report language"))
            b.clicked.connect(lambda _=False, c=code: self._on_lang(c))
            lang_box.addWidget(b)
            self.lang_buttons[code] = b
        top.addLayout(lang_box)
        top.setAlignment(lang_box, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(top)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        tools.addStretch(1)
        for text, tip, slot in [
            (t("Buka Proyek", "Open Project"), t("Buka berkas proyek .gdrcproj", "Open a .gdrcproj project file"), self.open_project),
            (t("Simpan Proyek", "Save Project"), t("Simpan input & parameter ke .gdrcproj", "Save inputs & parameters to .gdrcproj"), self.save_project),
            (t("Tentang", "About"), t("Versi, kredit, dan status pustaka", "Version, credits and library status"), self.show_about),
            (t("Bantuan", "Help"), t("Panduan penggunaan", "User guide"), self.show_help),
        ]:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setProperty("header", True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(slot)
            tools.addWidget(b)
        outer.addLayout(tools)
        return hdr

    def _build_nav(self) -> QFrame:
        """Tombol pindah tab. Berikutnya hanya aktif bila syarat tab yang sedang dibuka terpenuhi."""
        nav = QFrame()
        nav.setObjectName("GdrcNav")
        h = QHBoxLayout(nav)
        h.setContentsMargins(10, 7, 10, 7)
        h.setSpacing(8)
        self.btn_back = secondary_button("‹ " + t("Kembali", "Back"))
        self.btn_back.setMinimumHeight(34)
        self.btn_back.clicked.connect(lambda: self.go_to_tab(self.tabs.currentIndex() - 1))
        self.nav_note = QLabel("")
        self.nav_note.setWordWrap(True)
        self.nav_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.btn_next = primary_button(t("Berikutnya", "Next") + " ›")
        self.btn_next.clicked.connect(self.next_tab)
        h.addWidget(self.btn_back)
        h.addWidget(self.nav_note, 1)
        h.addWidget(self.btn_next)
        return nav

    def _build_footer(self) -> QFrame:
        ftr = QFrame()
        ftr.setObjectName("GdrcFooter")
        v = QVBoxLayout(ftr)
        v.setContentsMargins(10, 6, 10, 6)
        v.setSpacing(4)
        r1 = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.btn_cancel = QToolButton()
        self.btn_cancel.setText(t("Batal", "Cancel"))
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_task)
        r1.addWidget(self.progress, 1)
        r1.addWidget(self.btn_cancel)
        v.addLayout(r1)
        r2 = QHBoxLayout()
        self.status = QLabel(t("Siap.", "Ready."))
        self.status.setObjectName("GdrcStatus")
        self.status.setMinimumWidth(10)
        credit = QLabel(CREDIT)
        credit.setObjectName("GdrcCredit")
        scale_font(credit, 0.95, bold=True, italic=True)
        r2.addWidget(self.status, 1)
        r2.addWidget(credit, 0, Qt.AlignmentFlag.AlignRight)
        v.addLayout(r2)
        return ftr

    # ================================================================== utilitas
    def push_message(self, text: str, level: str = "Info", duration: int = 6) -> None:
        try:
            self.iface.messageBar().pushMessage("GDRC Landuse/Landcover Prediction", text, msg_level(level), duration)
        except Exception as exc:  # noqa: BLE001
            log(f"Message bar not available: {exc}", "Warning")
        self.set_status(text)
        log(text, level if level in ("Info", "Warning", "Critical", "Success") else "Info")

    def set_status(self, text: str) -> None:
        first = text.splitlines()[0] if text else ""
        metrics = self.status.fontMetrics()
        self.status.setText(metrics.elidedText(first, Qt.TextElideMode.ElideRight, max(120, self.status.width())))
        self.status.setToolTip(text)

    def set_busy(self, busy: bool, text: str = "") -> None:
        for p in self._pages:
            p.set_busy(busy)
        if self._fetch is not None:
            self._fetch.set_busy(busy)
        if self._anim is not None:
            self._anim.set_busy(busy)
        self.btn_cancel.setEnabled(busy)
        self.nav_changed()
        if busy:
            self.progress.setValue(0)
        if text:
            self.set_status(text)

    def legend_or_warn(self) -> Optional[Legend]:
        try:
            lg = self.tab_data.legend()
        except ValueError as exc:
            QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction", str(exc))
            return None
        if len(lg) < 2:
            QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction",
                                t("Legenda minimal berisi 2 kelas. Klik 'Baca Kelas dari Raster' atau pilih preset.",
                                  "The legend needs at least 2 classes. Click 'Read Classes from Rasters' or pick a preset."))
            return None
        return lg

    def collect_config(self) -> ProjectConfig:
        cfg = ProjectConfig.from_dict(self.state.config.to_dict())
        self.tab_data.to_config(cfg)
        self.tab_factors.to_config(cfg)
        self.tab_model.to_config(cfg)
        self.tab_sim.to_config(cfg)
        self.tab_report.to_config(cfg)
        cfg.lang = current_lang()
        cfg.plugin_version = __version__
        if self.state.result is not None:
            cfg.last_run_dir = self.state.result.run_dir
        return cfg

    # ---------------------------------------------------- sinkronisasi antar-tab
    def classes(self) -> list[tuple]:
        """[(kode, nama)] kelas yang dihitung menurut legenda Tab 1."""
        return self.tab_data.included_classes()

    def legend_changed(self) -> None:
        if not self._ready:
            return
        cl = self.classes()
        self.tab_factors.set_classes(cl)
        self.tab_model.set_classes(cl)
        self.tab_sim._fill()
        self.gate_changed()

    def factors_changed(self) -> None:
        if not self._ready:
            return
        self.tab_model.set_factors([s.name for s in self.tab_factors.drivers])
        self.tab_factors.set_busy(self._task is not None)
        self.tab_model.set_busy(self._task is not None)
        self.gate_changed()

    def gate_changed(self) -> None:
        """Perbarui status gerbang kalibrasi menurut parameter saat ini."""
        if not self._ready:
            return
        st = self.collect_config().gate()
        if st != "none" and self.state.calibration is None:
            st = "none"
        self._gate = st
        self.tab_model.show_calibration(self.state.calibration, st)
        self.tab_sim.show_gate(st)
        self.nav_changed()

    # ---------------------------------------------------- pindah tab
    def _analysis_is_current(self) -> bool:
        """Kelas dan tahun di Tab 1 masih sama dengan analisis terakhir."""
        res = self.state.result
        cfg = self.tab_data.to_config(ProjectConfig())
        return [int(c) for c, _ in self.classes()] == [int(c) for c in res.codes] and [cfg.input(r).year for r in cfg.filled_roles()] == list(res.years)

    def missing_step(self, tab: int) -> str:
        """Syarat yang belum dipenuhi untuk meninggalkan ``tab`` lewat tombol Berikutnya; kosong bila sudah terpenuhi."""
        s = self.state
        if s.result is None:
            return t("Jalankan analisis perubahan dulu.", "Run the change analysis first.") if tab == 0 else t("Jalankan analisis perubahan di Tab 1 dulu.", "Run the change analysis on Tab 1 first.")
        if tab == 0 and not self._analysis_is_current():
            return t("Peta, tahun, atau legenda berubah. Jalankan ulang analisis.", "Maps, years or legend changed. Run the analysis again.")
        if tab == 1 and not self.tab_factors.drivers:
            return t("Tambahkan minimal satu faktor pendorong. Tanpa faktor, buka langsung tab 3.", "Add at least one driving factor. Without factors, open tab 3 directly.")
        if tab == 2:
            return {"none": t("Jalankan kalibrasi dulu.", "Run the calibration first."),
                    "stale": t("Parameter berubah. Ulangi kalibrasi.", "Parameters changed. Repeat the calibration."),
                    "review": t("Tinjau hasil kalibrasi, lalu pilih lanjut.", "Review the calibration, then choose to continue.")}.get(self._gate, "")
        if tab == 3 and (s.simulation is None or s.simulation.get("analysis_dir") not in ("", None, s.result.run_dir)):
            return t("Jalankan simulasi dulu.", "Run the simulation first.")
        return ""

    def nav_changed(self) -> None:
        """Perbarui tombol Kembali dan Berikutnya menurut tab dan keadaan saat ini."""
        if not self._ready or self._disposed:
            return
        i, last = self.tabs.currentIndex(), self.tabs.count() - 1
        self.btn_back.setEnabled(i > 0)
        self.btn_next.setVisible(i < last)
        if i == last:
            set_status(self.nav_note, "", "")
            return
        need = t("Tunggu proses selesai.", "Wait for the process to finish.") if self._task is not None else self.missing_step(i)
        self.btn_next.setEnabled(not need)
        self.btn_next.setToolTip(need or t("Ke tab ", "Go to tab ") + self.tabs.tabText(i + 1))
        set_status(self.nav_note, need or t("Syarat terpenuhi.", "Requirement met."), "warn" if need else "ok")

    def next_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i < self.tabs.count() - 1 and self._task is None and not self.missing_step(i):
            self.go_to_tab(i + 1)

    def go_to_tab(self, i: int) -> None:
        if 0 <= i < self.tabs.count():
            self.tabs.setCurrentIndex(i)
            self.tabs.widget(i).verticalScrollBar().setValue(0)

    def scroll_to(self, page: QWidget, y: int) -> None:
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if w.widget() is page:
                self.tabs.setCurrentIndex(i)
                w.verticalScrollBar().setValue(y)

    def open_fetcher(self, start: str) -> None:
        if self._fetch is not None:
            self._fetch.close()
            self._fetch.deleteLater()
        self._fetch = FetchDialog(self, start)
        self._fetch.set_busy(self._task is not None)
        self._fetch.show()

    def open_animator(self, run_dir: str) -> None:
        """Jendela pembuat animasi untuk hasil analisis atau simulasi."""
        if self._anim is not None:
            if self._task is not None:          # jangan dibuang: proses berjalan mungkin miliknya
                self._anim.show()
                self._anim.raise_()
                return
            self._anim.close()
            self._anim.deleteLater()
            self._anim = None
        try:
            self._anim = AnimationDialog(self, run_dir)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, TITLE, str(exc))
            return
        self._anim.set_busy(self._task is not None)
        self._anim.show()

    # ================================================================== tugas latar
    def busy(self) -> bool:
        return self._task is not None

    def start_task(self, title: str, fn, on_success) -> None:
        """Jalankan ``fn(progress, is_canceled)`` di latar; ``on_success(hasil)`` di thread utama."""
        if self._task is not None:
            self.push_message(t("Masih ada proses berjalan.", "Another process is still running."), "Warning")
            return

        def done(task: WorkerTask) -> None:
            if self._disposed:
                return
            self._task = None
            self.set_busy(False)
            if task.ok:
                self.progress.setValue(100)
                self.set_status(t("Selesai: ", "Finished: ") + title)
                on_success(task.result)
            elif task.canceled_by_user:
                self.progress.setValue(0)
                self.push_message(t("Dibatalkan: ", "Cancelled: ") + title, "Warning")
                for w in (self._fetch, self._anim):
                    if w is not None:
                        w.msg.setText("")
            else:
                self._task_failed(title, task.error)
        task = WorkerTask(f"{TITLE}: {title}", fn, done)
        task.progressChanged.connect(lambda p: None if self._disposed else self.progress.setValue(int(p)))
        task.message.connect(lambda m: None if self._disposed else self.set_status(m))
        self._task = task
        self.set_busy(True, title + "…")
        QgsApplication.taskManager().addTask(task)

    def _task_failed(self, title: str, error: str) -> None:
        self.progress.setValue(0)
        first = error.strip().split("\n\nTraceback")[0].strip() if error else t("Galat tidak diketahui", "Unknown error")
        log(error, "Critical")
        for w in (self._fetch, self._anim):
            if w is not None:
                w.msg.setText(first)
        box = QMessageBox(QMessageBox.Icon.Critical, TITLE, t("Gagal: ", "Failed: ") + title + "\n\n" + first, parent=self)
        box.setDetailedText(error)
        exec_dialog(box)
        self.set_status(first)

    def cancel_task(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self.set_status(t("Membatalkan…", "Cancelling…"))

    def _logo(self) -> str:
        """Logo GDRC dan PWK Unisba untuk peta, animasi, dan laporan."""
        return str(self.plugin_dir / "resources" / "logo_gdrc_pwk_transparent.png")

    # ================================================================== analisis
    def start_analysis(self) -> None:
        if self._task is not None:
            return
        cfg = self.collect_config()
        errors = cfg.validate_inputs()
        legend = self.legend_or_warn() if not errors else None
        if errors:
            QMessageBox.warning(self, TITLE, t("Periksa input berikut:\n\n", "Please check:\n\n") + "\n".join("• " + e for e in errors))
            return
        if legend is None:
            return
        cfg.legend = legend.to_dict()
        self.state.config = cfg
        logo = self._logo()
        self.start_task(t("Analisis perubahan", "Change analysis"), lambda p, c: run_change_analysis(cfg, legend, p, c, logo), self._on_analysis_done)

    def _on_analysis_done(self, res: AnalysisResult) -> None:
        self.state.result = res
        self.state.projection = None
        self.state.simulation = None
        self.state.config.last_run_dir = res.run_dir
        self._show_result(res)
        self.load_maps()
        self.push_message(t("Analisis selesai. Hasil di: ", "Analysis finished. Results in: ") + res.run_dir, "Success", 8)
        for w in res.warnings:
            log(w, "Warning")

    def _show_result(self, res: AnalysisResult) -> None:
        self.tab_data.show_result(res)
        self.tab_sim.set_analysis(res)
        self.tab_results.refresh(res.run_dir)
        self.set_busy(self._task is not None)
        self.gate_changed()
        self._report_inputs()

    def _report_inputs(self) -> None:
        s = self.state
        self.tab_report.show_inputs(s.result is not None, s.calibration is not None and self.collect_config().gate() not in ("none", "stale"), s.simulation is not None)

    def _model_inputs(self):
        """(cfg, result, legend) untuk model, atau None bila analisis belum ada/sudah tidak sesuai input."""
        res = self.state.result
        if res is None:
            self.push_message(t("Jalankan analisis perubahan di Tab 1 dulu.", "Run the change analysis on Tab 1 first."), "Warning")
            return None
        cfg = self.collect_config()
        lg = self._run_legend(res)
        if [c for c, _ in self.classes()] != [int(c) for c in res.codes] or [cfg.input(r).year for r in cfg.filled_roles()] != list(res.years):
            QMessageBox.warning(self, TITLE, t("Peta, tahun, atau legenda di Tab 1 berbeda dari analisis terakhir. Jalankan ulang analisis perubahan dulu.",
                                               "The maps, years or legend on Tab 1 differ from the last analysis. Run the change analysis again first."))
            return None
        if not cfg.output_dir:
            cfg.output_dir = str(Path(res.run_dir).parent.parent)
        return cfg, res, lg

    # ================================================================== model
    def run_association(self) -> None:
        x = self._model_inputs()
        if x:
            self.start_task(t("Uji hubungan faktor", "Factor association"), lambda p, c: simulation.driver_association(*x, p, c), self.tab_factors.show_diagnostics)

    def run_suggest_weights(self) -> None:
        x = self._model_inputs()
        if x:
            self.start_task(t("Menyarankan bobot", "Suggesting weights"), lambda p, c: simulation.suggest_mce_weights(*x, lambda f, m: p(90 * f, m), c), self._weights_done)

    def _weights_done(self, w: dict) -> None:
        self.tab_model.set_weights(w)
        self.push_message(t("Bobot diisi dari korelasi data. Periksa arah dan besarnya sebelum dipakai.", "Weights were filled from data correlation. Check their sign and size before use."), "Info", 8)

    def run_calibration(self) -> None:
        x = self._model_inputs()
        if not x:
            return
        cfg = x[0]
        self.state.config = cfg
        logo, grid = self._logo(), self.tab_model.grid_request()
        self.start_task(t("Kalibrasi", "Calibration"), lambda p, c: simulation.run_calibration(*x, p, c, logo, grid), self._on_calibration_done)

    def _on_calibration_done(self, cal: dict) -> None:
        cal = simulation.load_summary(cal["run_dir"])
        self.state.calibration = cal
        self.tab_model.apply_ca(CAParams.from_dict(cal["params"]))       # hasil pencarian parameter
        m = cal["metrics"]
        cfg = self.collect_config()
        self.state.config.calibration = {"run_dir": cal["run_dir"], "passed": cal["passed"], "decision": "", "signature": cfg.model_signature(),
                                         "fom": m["fom"], "oa": m["oa"], "kappa": m["kappa"], "auc": m["auc"], "design": cal["design"]}
        self.gate_changed()
        self.tab_results.refresh(cal["run_dir"])
        self._report_inputs()
        self.push_message(t("Kalibrasi selesai. Tinjau hasilnya di Tab 3.", "Calibration finished. Review it on Tab 3."), "Success" if cal["passed"] else "Warning", 8)

    def accept_calibration(self, decision: str) -> None:
        if self.state.calibration is None:
            return
        self.state.config.calibration["decision"] = decision
        self.gate_changed()
        self.tabs.setCurrentIndex(3)

    def run_simulation(self) -> None:
        x = self._model_inputs()
        if not x:
            return
        cfg = x[0]
        if cfg.gate() not in ("passed", "accepted"):
            self.gate_changed()
            return
        if not any(s.get("run") for s in cfg.scenarios):
            self.push_message(t("Centang minimal satu skenario.", "Tick at least one scenario."), "Warning")
            return
        self.state.config = cfg
        logo = self._logo()
        self.start_task(t("Simulasi", "Simulation"), lambda p, c: simulation.run_simulation(*x, p, c, logo), self._on_simulation_done)

    def _on_simulation_done(self, sim: dict) -> None:
        sim = simulation.load_summary(sim["run_dir"])
        self.state.simulation = sim
        self.state.config.last_simulation_dir = sim["run_dir"]
        self.tab_sim.show_simulation(sim)
        self.tab_results.refresh(sim["run_dir"])
        self._report_inputs()
        self.nav_changed()
        self.load_run_maps(sim["run_dir"])
        self.push_message(t("Simulasi selesai. Hasil di: ", "Simulation finished. Results in: ") + sim["run_dir"], "Success", 8)

    # ================================================================== laporan
    def _summaries(self):
        s = self.state
        if s.result is None:
            self.push_message(t("Jalankan analisis perubahan dulu.", "Run the change analysis first."), "Warning")
            return None
        cfg = self.collect_config()
        ana = simulation.load_summary(s.result.run_dir)
        cal = s.calibration if s.calibration is not None and cfg.gate() not in ("none", "stale") else None
        if s.simulation is not None and s.simulation.get("analysis_dir") not in ("", None, s.result.run_dir):
            return cfg, ana, cal, None
        return cfg, ana, cal, s.simulation

    def ai_payload(self) -> Optional[dict]:
        x = self._summaries()
        return report.ai_payload(*x) if x else None

    def create_report(self) -> None:
        x = self._summaries()
        if not x:
            return
        cfg = x[0]
        if not cfg.output_dir:
            cfg.output_dir = str(Path(self.state.result.run_dir).parent.parent)
        logo = self._logo()
        for summ in x[1:]:
            rc = Path(summ["run_dir"]) / "run_config.json" if summ else None
            if rc is not None and rc.exists() and json.loads(rc.read_text(encoding="utf-8")).get("lang", "en") != cfg.lang:
                self.push_message(t("Sebagian grafik dibuat dalam bahasa lain. Jalankan ulang prosesnya bila ingin semua grafik seragam.",
                                    "Some charts were made in the other language. Run those steps again if you want them all to match."), "Warning", 10)
                break
        use_ai, key = self.tab_report.use_ai.isChecked(), ""
        prov, model = cfg.report.get("provider"), cfg.report.get("model")
        if use_ai:
            key = self.tab_report.api_key()
            if not key or not model:
                self.push_message(t("Isi kunci API dan model, atau matikan narasi AI.", "Enter an API key and model, or switch the AI narrative off."), "Warning")
                return

        def fn(prog, cancel):
            nar = None
            if use_ai:
                prog(10, t("Meminta narasi dari AI", "Requesting the AI narrative"))
                nar = ai.write_narrative(prov, model, key, report.ai_payload(*x), cfg.lang, instructions=cfg.report.get("instructions", ""))
            prog(60, t("Menyusun laporan", "Building the report"))
            return report.write_report(*x, nar, logo, __version__), nar
        self.start_task(t("Membuat laporan", "Creating the report"), fn, self._on_report_done)

    def _on_report_done(self, res) -> None:
        self.tab_report.show_files(*res)
        self.push_message(t("Laporan selesai: ", "Report finished: ") + res[0]["dir"], "Success", 8)

    def load_maps(self) -> None:
        res = self.state.result
        if res is None:
            self.push_message(t("Belum ada hasil analisis.", "No analysis result yet."), "Warning")
            return
        legend = self._run_legend(res)
        items = {f"LULC {y} ({r})": res.harmonized[r] for r, y in reversed(list(zip(res.roles, res.years)))}
        add_lulc_layers(items, legend, f"GDRC Landuse/Landcover Prediction — {Path(res.run_dir).name}")

    def _run_legend(self, res: AnalysisResult) -> Legend:
        p = Path(res.run_dir) / "legend.json"
        if p.exists():
            return Legend.load_json(p)
        return Legend.from_codes(res.codes)

    def open_run_folder(self) -> None:
        if self.state.result is not None:
            open_path(self.state.result.run_dir)

    def load_run_maps(self, run_dir: str) -> None:
        """Muat peta dari folder hasil jenis apa pun ke QGIS."""
        d = Path(run_dir)
        kind = run_kind(d)
        if kind == "analysis":
            if self.state.result is None or Path(self.state.result.run_dir) != d:
                self.load_run(run_dir)
            self.load_maps()
            return
        s = simulation.load_summary(d)
        lg = Legend.load_json(d / "legend.json")
        group = f"GDRC {d.name}"
        if kind == "calibration":
            add_lulc_layers({t(f"Simulasi {s['to_year']}", f"Simulated {s['to_year']}"): str(d / "maps" / Path(s["maps"]["simulated"]).name)}, lg, group)
            add_file_layer(str(d / "maps" / Path(s["maps"]["hits"]).name), t("Hits dan misses", "Hits and misses"), group)
            return
        for sc in s["scenarios"]:
            sub = f"{group} | {sc['name']}"
            add_lulc_layers({f"{sc['name']} {y}": str(d / "maps" / Path(p).name) for y, p in sorted(sc["maps"].items(), reverse=True)}, lg, sub)
            for p, n in (((sc.get("planning") or {}).get("map"), t("Kesesuaian RTRW dan KRB", "Plan conformity and hazard")), ((sc.get("monte_carlo") or {}).get("built_probability_map"), t("Peluang terbangun", "Built-up probability"))):
                if p and (d / "maps" / Path(p).name).exists():
                    add_file_layer(str(d / "maps" / Path(p).name), f"{sc['name']}: {n}", sub)

    def load_run(self, run_dir: str) -> None:
        d = Path(run_dir)
        try:
            if run_kind(d) != "analysis":
                simulation.load_summary(d)
                self.tab_results.refresh(str(d))
                return
            res = AnalysisResult.load(run_dir)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, TITLE, t("Folder ini bukan hasil plugin (summary.json tidak ada atau rusak).\n", "This folder is not a plugin result (summary.json missing or invalid).\n") + str(exc))
            return
        self.state.result = res
        self.state.projection = None
        self.state.config.last_run_dir = res.run_dir
        self._show_result(res)
        self.set_status(t("Hasil dimuat: ", "Results loaded: ") + res.run_dir)

    # ================================================================== proyeksi
    def run_projection(self) -> None:
        res = self.state.result
        if res is None:
            return
        legend = self._run_legend(res)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            proj = run_markov_projection(res, legend, self.tab_sim.target.value(), self.tab_sim.step.value(),
                                         current_lang())
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self.state.projection = proj
        self.state.config.target_year = self.tab_sim.target.value()
        self.state.config.step_years = self.tab_sim.step.value()
        self.tab_sim.show_projection(res, proj)
        self.tab_results.refresh(res.run_dir)
        self.push_message(t("Proyeksi kuantitas Markov selesai.", "Markov quantity projection finished."), "Success")
        for w in proj.warnings:
            self.push_message(w, "Warning", 10)

    # ================================================================== proyek
    def save_project(self) -> None:
        cfg = self.collect_config()
        start = self.state.project_file or str(Path(cfg.output_dir or Path.home()) / f"proyek{PROJECT_EXT}")
        path, _ = QFileDialog.getSaveFileName(self, t("Simpan proyek", "Save project"), start,
                                              f"GDRC Landuse/Landcover Prediction (*{PROJECT_EXT})")
        if not path:
            return
        saved = cfg.save(path)
        self.state.config = cfg
        self.state.project_file = str(saved)
        self.push_message(t("Proyek disimpan: ", "Project saved: ") + str(saved), "Success")

    def open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, t("Buka proyek", "Open project"), self.state.project_file,
                                              f"GDRC Landuse/Landcover Prediction (*{PROJECT_EXT})")
        if not path:
            return
        try:
            cfg = ProjectConfig.load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "GDRC Landuse/Landcover Prediction", str(exc))
            return
        self.state.config = cfg
        self.state.project_file = path
        self.state.result = self.state.projection = self.state.calibration = self.state.simulation = None
        self._apply_state()
        self.legend_changed()
        self.set_busy(False)
        self.push_message(t("Proyek dibuka: ", "Project opened: ") + path, "Info")

    def _apply_state(self) -> None:
        cfg = self.state.config
        if cfg.filled_roles() or cfg.output_dir or cfg.legend.get("classes"):
            self.tab_data.from_config(cfg)
        cl = self.classes()
        self.tab_factors.set_classes(cl)
        self.tab_model.set_classes(cl)
        self.tab_factors.from_config(cfg)
        self.tab_model.from_config(cfg)
        self.tab_sim.from_config(cfg)
        self.tab_report.from_config(cfg)
        if self.state.calibration is None:
            self.state.calibration = self._summary_or_none((cfg.calibration or {}).get("run_dir"))
        if self.state.simulation is None:
            self.state.simulation = self._summary_or_none(cfg.last_simulation_dir)
        if cfg.step_years:
            self.tab_sim.step.setValue(int(cfg.step_years))
        res = self.state.result
        if res is None and cfg.last_run_dir and (Path(cfg.last_run_dir) / "summary.json").exists():
            try:
                res = AnalysisResult.load(cfg.last_run_dir)
                self.state.result = res
            except Exception:  # noqa: BLE001
                res = None
        if res is not None:
            self._show_result(res)
        if cfg.target_year:
            self.tab_sim.target.setValue(int(cfg.target_year))
        if res is not None and self.state.projection is not None:
            self.tab_sim.show_projection(res, self.state.projection)
        if self.state.simulation is not None:
            self.tab_sim.show_simulation(self.state.simulation)
            self.tab_results.refresh(self.state.simulation["run_dir"])
        self._report_inputs()

    @staticmethod
    def _summary_or_none(run_dir) -> Optional[dict]:
        try:
            return simulation.load_summary(run_dir) if run_dir else None
        except (OSError, ValueError):
            return None

    # ================================================================== lain-lain
    def show_about(self) -> None:
        exec_dialog(AboutDialog(str(self.plugin_dir / "resources" / "logo_gdrc_pwk.png"), self))

    def show_help(self) -> None:
        lang = current_lang()
        p = self.plugin_dir / "help" / f"index_{lang}.html"
        if not p.exists():
            p = self.plugin_dir / "help" / "index_en.html"
        open_path(str(p))

    def _on_lang(self, lang: str) -> None:
        if self._task is not None and lang != current_lang():
            for code, b in self.lang_buttons.items():
                b.setChecked(code == current_lang())
            self.push_message(t("Tunggu proses selesai sebelum mengganti bahasa.", "Wait for the process to finish before changing the language."), "Warning")
            return
        for code, b in self.lang_buttons.items():
            b.setChecked(code == lang)
        if lang == current_lang():
            return
        self.state.config = self.collect_config()
        save_lang_to_settings(lang)
        self.languageChanged.emit(lang)

    def dispose(self) -> None:
        """Putuskan semua sinyal sebelum dock dihapus (ganti bahasa, muat ulang plugin).

        Tanpa ini, perubahan layer proyek dapat memanggil callback Python yang sudah dibersihkan.
        """
        self._disposed = True
        if self._task is not None:
            self._task.cancel()
        self.tab_results._stop()
        self.tab_model._timer.stop()
        for w in (self._fetch, self._anim, self):
            if w is not None:
                w.blockSignals(True)
                for c in w.findChildren(QWidget):
                    c.blockSignals(True)
        for w in (self._fetch, self._anim):
            if w is not None:
                w.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.closingPlugin.emit()
        event.accept()
