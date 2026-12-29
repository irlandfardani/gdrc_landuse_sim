"""Tab 3 - Peta potensi (MCE/ML), parameter Cellular Automata, dan Gerbang Kalibrasi."""
from __future__ import annotations

from typing import Optional

from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QRadioButton,
    QSpinBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..compat import exec_dialog
from ..core import ml_models
from ..core import validation as va
from ..core.ca_engine import CAParams
from ..core.ml_models import MLParams
from ..core.project import ProjectConfig
from ..i18n import t
from .factor_dialogs import AhpDialog
from .widgets import Card, ImageGrid, badge, fill_table, fit_table_height, format_number, hint, make_table, primary_button, row, secondary_button, set_badge, set_status


def spin(lo, hi, v, tip="", step=1) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(v)
    s.setToolTip(tip)
    return s


def dspin(lo, hi, v, dec=2, step=0.05, tip="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(v)
    s.setToolTip(tip)
    return s


class ModelTab(QWidget):
    def __init__(self, dock, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dock = dock
        self._classes: list[tuple] = []
        self._factors: list[str] = []
        self._busy = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # --------------------------------------------------- potensi
        c = Card(t("1. Peta Potensi Perubahan", "1. Change Potential Maps"),
                 t("Menentukan di mana setiap kelas cenderung bertambah. Kuantitasnya tetap dari rantai Markov.",
                   "Sets where each class tends to grow. The quantity still comes from the Markov chain."))
        self.rb = {
            "none": QRadioButton(t("Tanpa peta potensi", "No potential map")),
            "mce": QRadioButton(t("Multikriteria: fuzzy + bobot (WLC/AHP)", "Multi-criteria: fuzzy + weights (WLC/AHP)")),
            "ml": QRadioButton(t("Machine learning + CA-Markov", "Machine learning + CA-Markov"))}
        self.rb["none"].setToolTip(t("Lokasi perubahan hanya ditentukan ketetanggaan dan pembatas", "The location of change depends only on neighbourhood and constraints"))
        for b in self.rb.values():
            b.toggled.connect(self._sync)
            c.add(b)
        self.need = hint("")
        c.add(self.need)
        # MCE
        self.w_mce = QWidget()
        v = QVBoxLayout(self.w_mce)
        v.setContentsMargins(0, 4, 0, 0)
        v.addWidget(hint(t("Bobot tiap faktor (baris) untuk pertambahan tiap kelas (kolom). Nilai negatif membalik arah faktor. Kelas tanpa bobot mendapat potensi seragam.",
                           "Weight of each factor (row) for the growth of each class (column). Negative values reverse the factor. Classes without weights get uniform potential.")))
        self.tbl_w = make_table([""], editable=True)
        self.tbl_w.horizontalHeader().setStretchLastSection(False)
        v.addWidget(self.tbl_w)
        self.b_sug = secondary_button(t("Sarankan dari Data", "Suggest from Data"), t("Korelasi faktor dengan pertambahan kelas pada periode terakhir", "Correlation of factors with class growth in the latest period"))
        self.b_sug.clicked.connect(self.dock.run_suggest_weights)
        self.ahp_cls = QComboBox()
        b_ahp = secondary_button("AHP…")
        b_ahp.clicked.connect(self._ahp)
        b_eq = secondary_button(t("Kosongkan", "Clear"))
        b_eq.clicked.connect(lambda: self.set_weights({}))
        v.addLayout(row(self.b_sug, b_eq, None))
        v.addLayout(row(QLabel(t("Kelas untuk AHP", "Class for AHP")), self.ahp_cls, b_ahp, None))
        c.add(self.w_mce)
        # ML
        self.w_ml = QWidget()
        f = QFormLayout(self.w_ml)
        f.setContentsMargins(0, 4, 0, 0)
        self.algo = QComboBox()
        for a in ml_models.ALGORITHMS:
            self.algo.addItem(ml_models.algorithm_label(a), a)
        self.engine = QComboBox()
        for k, lab in (("auto", t("Otomatis", "Automatic")), ("builtin", t("Bawaan plugin", "Built-in"))):
            self.engine.addItem(lab, k)
        self.engine.setToolTip(t("Otomatis memakai scikit-learn bila dapat dimuat, selain itu mesin bawaan plugin", "Automatic uses scikit-learn when it loads, otherwise the plugin's built-in engine"))
        self.engine_note = hint("")
        d = MLParams()
        self.ml_target = QComboBox()
        self.ml_target.addItem(t("Keberadaan kelas pada tahun akhir (FLUS)", "Class occurrence in the final year (FLUS)"), "occurrence")
        self.ml_target.addItem(t("Hanya sel yang berubah (LEAS/PLUS)", "Changed cells only (LEAS/PLUS)"), "expansion")
        self.samples = spin(1000, 500000, d.samples, step=1000)
        self.trees = spin(10, 1000, d.trees, step=10)
        self.depth = spin(2, 40, d.max_depth)
        self.hidden = spin(4, 256, d.hidden, step=4)
        self.epochs = spin(10, 1000, d.epochs, step=10)
        self.folds = spin(2, 10, d.folds)
        f.addRow(t("Algoritma", "Algorithm"), self.algo)
        f.addRow(t("Mesin", "Engine"), self.engine)
        f.addRow("", self.engine_note)
        f.addRow(t("Target pelatihan", "Training target"), self.ml_target)
        f.addRow(t("Jumlah sampel", "Samples"), self.samples)
        f.addRow(t("Jumlah pohon", "Trees"), self.trees)
        f.addRow(t("Kedalaman maksimum", "Maximum depth"), self.depth)
        f.addRow(t("Neuron tersembunyi", "Hidden neurons"), self.hidden)
        f.addRow("Epoch", self.epochs)
        f.addRow(t("Lipatan validasi spasial", "Spatial CV folds"), self.folds)
        self.f_ml = f
        c.add(self.w_ml)
        self.algo.currentIndexChanged.connect(self._sync)
        self.engine.currentIndexChanged.connect(self._sync)
        lay.addWidget(c)

        # --------------------------------------------------- CA
        c = Card(t("2. Cellular Automata", "2. Cellular Automata"),
                 t("Nilai bawaan dapat dipakai untuk percobaan pertama. Sesuaikan setelah melihat hasil kalibrasi.",
                   "The defaults work for a first try. Adjust them after seeing the calibration result."))
        f = QFormLayout()
        p = CAParams()
        self.method = QComboBox()
        self.method.addItem(t("Ranking bertahap (MOLA)", "Stepwise ranking (MOLA)"), "stepwise")
        self.method.addItem(t("Roulette, inersia adaptif (FLUS)", "Roulette, adaptive inertia (FLUS)"), "roulette")
        self.shape = QComboBox()
        self.shape.addItem("Moore", "moore")
        self.shape.addItem("Von Neumann", "vonneumann")
        self.window = QComboBox()
        for w in (3, 5, 7, 9, 11, 13, 15):
            self.window.addItem(f"{w} × {w}", w)
        self.window.setCurrentIndex(self.window.findData(p.window))
        self.nw = dspin(0, 1, p.neighbourhood_weight, tip=t("1 = hanya tumbuh menempel; lebih kecil memberi peluang tumbuh meloncat", "1 = only adjacent growth; lower values allow leapfrog growth"))
        self.iters = spin(1, 100, p.iterations, t("Kuantitas tiap langkah dibagi ke sejumlah iterasi ini", "The quantity of each step is divided over this many iterations"))
        self.alpha = dspin(0, 5, p.alpha, tip=t("0 = deterministik. Lebih besar = pola lebih acak", "0 = deterministic. Larger = more random pattern"))
        self.seed = spin(0, 999999, p.seed, t("Angka acak awal, disimpan agar hasil dapat diulang", "Random seed, stored so results can be repeated"))
        f.addRow(t("Metode alokasi", "Allocation method"), self.method)
        f.addRow(t("Bentuk tetangga", "Neighbourhood"), self.shape)
        f.addRow(t("Ukuran filter", "Filter size"), self.window)
        f.addRow(t("Bobot ketetanggaan", "Neighbourhood weight"), self.nw)
        f.addRow(t("Iterasi per langkah", "Iterations per step"), self.iters)
        f.addRow(t("Gangguan acak (alpha)", "Random perturbation (alpha)"), self.alpha)
        f.addRow("Seed", self.seed)
        c.add(f)
        lay.addWidget(c)

        # --------------------------------------------------- gerbang
        c = Card(t("3. Gerbang Kalibrasi", "3. Calibration Gate"),
                 t("Simulasi terbuka setelah Anda meninjau hasil kalibrasi. Dengan T0, model dilatih pada T0-T1 lalu memprediksi T2.",
                   "The simulation unlocks after you review the calibration. With T0, the model is trained on T0-T1 and then predicts T2."))
        self.th = {}
        f = QFormLayout()
        for k, lab, dv in (("fom", "Figure of Merit ≥", .15), ("oa", t("Akurasi keseluruhan ≥", "Overall accuracy ≥"), .85), ("kappa", "Kappa ≥", .60), ("auc", "AUC-ROC ≥", .80)):
            self.th[k] = dspin(0, 1, dv)
            f.addRow(lab, self.th[k])
        c.add(f)
        c.add(hint(t("Ambang bawaan adalah patokan praktis. Sesuaikan dengan standar studi Anda.", "The default thresholds are practical rules of thumb. Set them to your study's standard.")))
        self.grid = QCheckBox(t("Cari filter dan bobot terbaik (12 kombinasi)", "Search best filter and weight (12 trials)"))
        self.grid.setToolTip(t("Filter 3, 5, 7, 9 dan bobot 0,7; 0,9; 1. Dipilih FoM tertinggi.", "Filters 3, 5, 7, 9 and weights 0.7, 0.9, 1. The highest FoM is chosen."))
        c.add(self.grid)
        self.btn_cal = primary_button(t("Jalankan Kalibrasi", "Run Calibration"))
        self.btn_cal.clicked.connect(self.dock.run_calibration)
        c.add(self.btn_cal)
        self.cal_badge = badge("", "ok")
        self.cal_badge.setVisible(False)
        self.cal_note = QLabel("")
        self.cal_note.setWordWrap(True)
        c.add(row(self.cal_badge, None))
        c.add(self.cal_note)
        self.tbl_m = make_table([t("Ukuran", "Measure"), t("Nilai", "Value"), t("Ambang", "Threshold"), ""], stretch_col=0)
        self.tbl_m.setVisible(False)
        c.add(self.tbl_m)
        self.cal_text = hint("")
        c.add(self.cal_text)
        self.b_back = secondary_button(t("Ubah Parameter", "Change Parameters"))
        self.b_anyway = secondary_button(t("Tetap Lanjutkan", "Continue Anyway"), t("Dicatat pada laporan", "Recorded in the report"))
        self.b_ok = primary_button(t("OK, Lanjut ke Simulasi", "OK, Continue to Simulation"))
        self.b_back.clicked.connect(lambda: self.dock.scroll_to(self, 0))
        self.b_anyway.clicked.connect(lambda: self.dock.accept_calibration("accepted"))
        self.b_ok.clicked.connect(lambda: self.dock.accept_calibration("passed"))
        for b in (self.b_back, self.b_anyway, self.b_ok):
            b.setVisible(False)
        c.add(row(self.b_back, self.b_anyway, None))
        c.add(self.b_ok)
        self.cal_images = ImageGrid()
        c.add(self.cal_images)
        self.gate_card = c
        lay.addWidget(c)
        lay.addStretch(1)
        self.rb["none"].setChecked(True)
        self._sync()
        # setiap perubahan parameter menandai kalibrasi lama sebagai kedaluwarsa
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.dock.gate_changed)
        for w in (self.algo, self.engine, self.ml_target, self.method, self.shape, self.window):
            w.currentIndexChanged.connect(self._touch)
        for w in (self.samples, self.trees, self.depth, self.hidden, self.epochs, self.folds, self.nw, self.iters, self.alpha, self.seed):
            w.valueChanged.connect(self._touch)
        for w in self.rb.values():
            w.toggled.connect(self._touch)
        self.tbl_w.itemChanged.connect(self._touch)

    def _touch(self, *_):
        self._timer.start()

    # ------------------------------------------------------------------ tampilan
    def potential(self) -> str:
        return next(k for k, b in self.rb.items() if b.isChecked()) if any(b.isChecked() for b in self.rb.values()) else "none"

    def _sync(self, *_):
        k = self.potential()
        self.w_mce.setVisible(k == "mce")
        self.w_ml.setVisible(k == "ml")
        self.need.setText(t("Tambahkan faktor pendorong di Tab 2 dulu.", "Add driving factors on Tab 2 first.") if k != "none" and not self._factors else "")
        self.need.setVisible(bool(self.need.text()))
        a = self.algo.currentData()
        for w, on in ((self.trees, a in ("rf", "histgb", "xgb")), (self.depth, a in ("rf", "xgb")), (self.hidden, a == "mlp"), (self.epochs, a == "mlp"), (self.engine, a in ml_models.BUILTIN)):
            w.setVisible(on)
            self.f_ml.labelForField(w).setVisible(on)
        if k == "ml":
            try:
                e = ml_models.resolve_engine(MLParams(algorithm=a, engine=self.engine.currentData()))
                txt = {"sklearn": "scikit-learn", "xgboost": "XGBoost", "builtin": t("mesin bawaan plugin (numpy)", "built-in engine (numpy)")}[e]
                extra = "" if e != "builtin" or self.engine.currentData() == "builtin" else t(" karena scikit-learn tidak dapat dimuat", " because scikit-learn cannot be loaded")
                set_status(self.engine_note, t("Akan memakai ", "Will use ") + txt + extra + ".", "ok")
            except RuntimeError as exc:
                set_status(self.engine_note, str(exc), "bad")

    def set_classes(self, classes: list[tuple]) -> None:
        if classes != self._classes:
            w = self.weights()
            self._classes = list(classes)
            self._build_w(w)

    def set_factors(self, names: list[str]) -> None:
        if names != self._factors:
            w = self.weights()
            self._factors = list(names)
            self._build_w(w)
        self._sync()

    def rename_factor(self, old: str, new: str) -> None:
        w = self.weights()
        if old in w and old != new:
            w[new] = w.pop(old)
            self._factors = [new if f == old else f for f in self._factors]
            self._build_w(w)

    def _build_w(self, w: dict) -> None:
        self.tbl_w.blockSignals(True)
        self.tbl_w.setColumnCount(len(self._classes) + 1)
        self.tbl_w.setHorizontalHeaderLabels([""] + [n if len(n) <= 12 else n[:11] + "…" for _, n in self._classes])
        self.tbl_w.setRowCount(len(self._factors))
        for i, nm in enumerate(self._factors):
            it = QTableWidgetItem(nm)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tbl_w.setItem(i, 0, it)
            for j, (c, _) in enumerate(self._classes):
                v = float((w.get(nm) or {}).get(str(c), 0) or 0)
                x = QTableWidgetItem(f"{v:g}" if v else "")
                x.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_w.setItem(i, j + 1, x)
        fit_table_height(self.tbl_w)
        self.tbl_w.blockSignals(False)
        cur = self.ahp_cls.currentData()
        self.ahp_cls.clear()
        for c, n in self._classes:
            self.ahp_cls.addItem(n, c)
        if cur is not None:
            self.ahp_cls.setCurrentIndex(max(0, self.ahp_cls.findData(cur)))

    def weights(self) -> dict:
        out = {}
        for i, nm in enumerate(self._factors):
            r = {}
            for j, (c, _) in enumerate(self._classes):
                it = self.tbl_w.item(i, j + 1)
                try:
                    v = float(it.text().replace(",", ".")) if it and it.text().strip() else 0.0
                except ValueError:
                    v = 0.0
                if v:
                    r[str(c)] = v
            out[nm] = r
        return out

    def set_weights(self, w: dict) -> None:
        self._build_w(w)
        self._touch()

    def _ahp(self) -> None:
        if len(self._factors) < 2 or self.ahp_cls.currentData() is None:
            self.dock.push_message(t("AHP butuh minimal dua faktor.", "AHP needs at least two factors."), "Warning")
            return
        dlg = AhpDialog(self._factors, self.ahp_cls.currentText(), self)
        if exec_dialog(dlg):
            w = self.weights()
            c = str(self.ahp_cls.currentData())
            for f, v in zip(self._factors, dlg.weights):
                w.setdefault(f, {})[c] = round(float(v), 3)
            self.set_weights(w)

    # ------------------------------------------------------------------ kalibrasi
    def grid_request(self) -> Optional[dict]:
        return {"window": [3, 5, 7, 9], "neighbourhood_weight": [0.7, 0.9, 1.0]} if self.grid.isChecked() else None

    def show_calibration(self, cal: Optional[dict], state: str) -> None:
        """Tampilkan hasil dan status gerbang."""
        has = cal is not None and state != "none"
        self.tbl_m.setVisible(has)
        self.cal_badge.setVisible(has)
        for b in (self.b_back, self.b_anyway, self.b_ok):
            b.setVisible(False)
        if not has:
            set_status(self.cal_note, t("Belum ada kalibrasi. Simulasi terkunci.", "No calibration yet. The simulation is locked."), "warn")
            self.cal_text.setText("")
            self.cal_images.set_images([])
            return
        m = cal["metrics"]
        rows = [[r["label"], "-" if r["value"] is None else format_number(r["value"], 3), format_number(r["threshold"], 2), "-" if r["ok"] is None else "✔" if r["ok"] else "✖"] for r in cal["judged"]]
        rows += [["Quantity Disagreement", format_number(m["qd"], 3), "", ""], ["Allocation Disagreement", format_number(m["ad"], 3), "", ""],
                 ["Klocation", format_number(m["klocation"] or 0, 3), "", ""], [t("Kesamaan fuzzy 5x5", "Fuzzy similarity 5x5"), format_number(next((f["similarity"] or 0 for f in m["fuzzy"] if f["window"] == 5), 0), 3), "", ""],
                 [t("Akurasi model tanpa perubahan", "Accuracy of the no-change model"), format_number(m["null_oa"], 3), "", ""]]
        if m.get("cv_auc"):
            rows.append([t("AUC validasi silang spasial", "Spatial cross-validated AUC"), format_number(m["cv_auc"], 3), "", ""])
        fill_table(self.tbl_m, rows)
        self.cal_text.setText("\n\n".join([cal["design_note"]] + cal["interpretation"] + [t("Peringatan: ", "Warning: ") + w for w in cal["warnings"]]))
        if state == "stale":
            set_badge(self.cal_badge, t("Kedaluwarsa", "Outdated"), "warn")
            set_status(self.cal_note, t("Parameter model berubah sejak kalibrasi ini. Jalankan kalibrasi lagi.", "Model parameters changed since this calibration. Run it again."), "warn")
        else:
            set_badge(self.cal_badge, t("Memenuhi ambang", "Meets thresholds") if cal["passed"] else t("Di bawah ambang", "Below thresholds"), "ok" if cal["passed"] else "bad")
            if state in ("passed", "accepted"):
                set_status(self.cal_note, t("Kalibrasi diterima. Simulasi terbuka.", "Calibration accepted. The simulation is unlocked.") if state == "passed"
                           else t("Anda melanjutkan walaupun ada ukuran di bawah ambang. Keputusan ini dicatat pada laporan.", "You continued although some measures are below threshold. This is recorded in the report."), "ok" if state == "passed" else "warn")
            else:
                set_status(self.cal_note, t("Tinjau hasil di bawah, lalu pilih langkah berikutnya.", "Review the result below, then choose the next step."), "warn")
                self.b_back.setVisible(True)
                self.b_ok.setVisible(cal["passed"])
                self.b_anyway.setVisible(not cal["passed"])
        self.cal_images.set_images(cal["charts"])

    # ------------------------------------------------------------------ konfigurasi
    def to_config(self, cfg: ProjectConfig) -> None:
        cfg.potential = self.potential()
        cfg.weights = self.weights()
        cfg.ml = MLParams(self.algo.currentData(), self.engine.currentData(), self.ml_target.currentData(), self.samples.value(), self.trees.value(), self.depth.value(),
                          self.hidden.value(), self.epochs.value(), self.folds.value(), seed=self.seed.value()).to_dict()
        cfg.ca = CAParams(self.method.currentData(), self.window.currentData(), self.shape.currentData(), self.nw.value(), self.iters.value(), self.alpha.value(), seed=self.seed.value()).to_dict()
        cfg.thresholds = {k: w.value() for k, w in self.th.items()}

    def from_config(self, cfg: ProjectConfig) -> None:
        self.rb.get(cfg.potential, self.rb["none"]).setChecked(True)
        self._factors = [d["name"] for d in cfg.drivers]
        self._build_w(cfg.weights or {})
        m, p = MLParams.from_dict(cfg.ml), CAParams.from_dict(cfg.ca)
        for w, v in ((self.algo, m.algorithm), (self.engine, m.engine), (self.ml_target, m.target), (self.method, p.method), (self.shape, p.shape)):
            w.setCurrentIndex(max(0, w.findData(v)))
        for w, v in ((self.samples, m.samples), (self.trees, m.trees), (self.depth, m.max_depth), (self.hidden, m.hidden), (self.epochs, m.epochs), (self.folds, m.folds), (self.iters, p.iterations), (self.seed, p.seed)):
            w.setValue(int(v))
        self.nw.setValue(p.neighbourhood_weight)
        self.alpha.setValue(p.alpha)
        self.apply_ca(p)
        for k, w in self.th.items():
            w.setValue(float((cfg.thresholds or {}).get(k, va.THRESHOLDS[k])))
        self._sync()

    def apply_ca(self, p: CAParams) -> None:
        """Pakai filter dan bobot hasil pencarian parameter."""
        i = self.window.findData(p.window)
        if i < 0:
            self.window.addItem(f"{p.window} × {p.window}", p.window)
            i = self.window.count() - 1
        self.window.setCurrentIndex(i)
        self.nw.setValue(p.neighbourhood_weight)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        ok = not busy and self.dock.state.result is not None
        self.btn_cal.setEnabled(ok)
        self.b_sug.setEnabled(ok and bool(self._factors))
