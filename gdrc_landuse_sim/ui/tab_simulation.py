"""Tab 4 - Waktu, skenario, Monte Carlo, dan simulasi."""
from __future__ import annotations

from typing import Optional

import numpy as np
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import QCheckBox, QFormLayout, QGridLayout, QLabel, QMenu, QSpinBox, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget

from ..compat import exec_dialog
from ..core import markov
from ..core.project import ProjectConfig
from ..core.runner import AnalysisResult, ProjectionResult
from ..core.scenarios import PRESET_KEYS, Scenario, example_values, preset, preset_label
from ..i18n import t
from .scenario_dialog import ScenarioDialog
from .tab_factors import FARM_CLASS, FOREST_CLASS
from .tab_model import dspin, spin
from .widgets import Card, ImageGrid, fill_table, fit_table_height, hint, make_table, primary_button, row, secondary_button, set_status


class SimulationTab(QWidget):
    projection_requested = pyqtSignal()

    def __init__(self, dock, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dock = dock
        self._result: Optional[AnalysisResult] = None
        self._busy = False
        self.scenarios: list[tuple[Scenario, bool]] = [(preset("bau"), True)]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)
        self.notice = hint(t("Jalankan Analisis Perubahan di Tab 1 terlebih dahulu.", "Run the Change Analysis on Tab 1 first."))
        lay.addWidget(self.notice)

        # ---------------------------------------------------------- waktu
        c = Card(t("1. Waktu", "1. Time"), t("Peta dihasilkan pada setiap selang sampai tahun target.", "A map is produced at every interval up to the target year."))
        g = QGridLayout()
        g.addWidget(QLabel(t("Tahun dasar", "Base year")), 0, 0)
        self.base_label = QLabel("—")
        g.addWidget(self.base_label, 0, 1)
        g.addWidget(QLabel(t("Tahun target", "Target year")), 1, 0)
        self.target = QSpinBox()
        self.target.setRange(1951, 2200)
        self.target.setValue(2045)
        g.addWidget(self.target, 1, 1)
        g.addWidget(QLabel(t("Selang (tahun)", "Interval (years)")), 2, 0)
        self.step = QSpinBox()
        self.step.setRange(1, 100)
        self.step.setValue(5)
        g.addWidget(self.step, 2, 1)
        g.setColumnStretch(1, 1)
        c.add(g)
        self.years_preview = hint("")
        c.add(self.years_preview)
        self.target.valueChanged.connect(self._update_preview)
        self.step.valueChanged.connect(self._update_preview)
        self.step.valueChanged.connect(lambda *_: self.dock.gate_changed())
        self.btn_project = secondary_button(t("Hitung Kuantitas Saja (Markov)", "Quantity Only (Markov)"),
                                            t("Luas tiap kelas tanpa peta. Berguna sebagai gambaran awal.", "Area by class without maps. Useful as a first look."))
        self.btn_project.clicked.connect(self.projection_requested.emit)
        c.add(row(self.btn_project, None))
        lay.addWidget(c)

        self.c_res = Card(t("Proyeksi Kuantitas", "Quantity Projection"))
        self.proj_table = make_table([""])
        self.c_res.add(self.proj_table)
        self.proj_warn = hint("")
        self.proj_warn.setVisible(False)
        self.c_res.add(self.proj_warn)
        self.proj_images = ImageGrid()
        self.c_res.add(self.proj_images)
        self.c_res.setVisible(False)
        lay.addWidget(self.c_res)

        # ---------------------------------------------------------- skenario
        c = Card(t("2. Skenario Kebijakan", "2. Policy Scenarios"),
                 t("Centang skenario yang dijalankan. Skenario baru bersifat netral sampai Anda mengisi nilainya sesuai studi kasus.",
                   "Tick the scenarios to run. New scenarios are neutral until you enter values for your case."))
        self.tbl = make_table([t("Jalankan", "Run"), t("Skenario", "Scenario"), t("Isi", "Settings")], stretch_col=2)
        self.tbl.doubleClicked.connect(lambda *_: self.edit())
        self.tbl.itemChanged.connect(self._checked)
        c.add(self.tbl)
        self.b_add = QToolButton()
        self.b_add.setText(t("Tambah", "Add"))
        self.b_add.setProperty("role", "secondary")
        self.b_add.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(self.b_add)
        m.setStyleSheet("QMenu { background: #FFFFFF; color: #1F2933; } QMenu::item:selected { background: #D6E4F5; }")
        for k in PRESET_KEYS:
            m.addAction(preset_label(k), lambda k=k: self.add(preset(k)))
        m.addSeparator()
        m.addAction(t("Skenario sendiri", "Custom scenario"), lambda: self.add(Scenario(t("Skenario baru", "New scenario"))))
        self.b_add.setMenu(m)
        b_edit, b_del = secondary_button(t("Ubah…", "Edit…")), secondary_button(t("Hapus", "Remove"))
        self.b_ex = secondary_button(t("Isi Contoh", "Load Example"), t("Angka contoh dari spesifikasi. Wajib disesuaikan dengan studi kasus.", "Example values from the specification. They must be adapted to your case."))
        b_edit.clicked.connect(self.edit)
        b_del.clicked.connect(self.remove)
        self.b_ex.clicked.connect(self.load_example)
        c.add(row(self.b_add, b_edit, b_del, self.b_ex, None))
        lay.addWidget(c)

        # ---------------------------------------------------------- tambahan
        c = Card(t("3. Pilihan Tambahan", "3. Options"))
        f = QFormLayout()
        self.mc = spin(0, 500, 0, t("0 = tidak dijalankan. 20-50 ulangan cukup untuk gambaran awal.", "0 = off. 20-50 runs are enough for a first view."), 10)
        self.mc_alpha = dspin(0.05, 5, 0.5, tip=t("Besarnya gangguan acak pada ulangan", "Strength of the random perturbation in the runs"))
        f.addRow(t("Ulangan Monte Carlo", "Monte Carlo runs"), self.mc)
        f.addRow(t("Gangguan acak (alpha)", "Perturbation (alpha)"), self.mc_alpha)
        c.add(f)
        c.add(hint(t("Menghasilkan peta peluang terbangun dan kesepakatan antarulangan. Waktu proses bertambah sebanding dengan jumlah ulangan.",
                     "Produces maps of built-up probability and agreement between runs. Processing time grows with the number of runs.")))
        self.mode_b = QCheckBox(t("Sertakan ML mandiri (Mode B, pembanding)", "Add standalone ML (Mode B, comparison)"))
        self.mode_b.setToolTip(t("ML memprediksi kelas langsung tanpa kendali kuantitas Markov", "ML predicts classes directly without Markov quantity control"))
        c.add(self.mode_b)
        lay.addWidget(c)

        self.gate = QLabel("")
        self.gate.setWordWrap(True)
        lay.addWidget(self.gate)
        self.btn_run = primary_button(t("Jalankan Simulasi", "Run Simulation"))
        self.btn_run.clicked.connect(self.dock.run_simulation)
        lay.addWidget(self.btn_run)

        # ---------------------------------------------------------- hasil
        self.c_sim = Card(t("Hasil Simulasi", "Simulation Results"))
        self.sim_info = QLabel("")
        self.sim_info.setWordWrap(True)
        self.c_sim.add(self.sim_info)
        self.sim_table = make_table([""])
        self.c_sim.add(self.sim_table)
        self.sim_images = ImageGrid()
        self.c_sim.add(self.sim_images)
        b = secondary_button(t("Lihat Semua Hasil", "See All Results"))
        b.clicked.connect(lambda: self.dock.tabs.setCurrentIndex(4))
        self.c_sim.add(row(b, None))
        self.c_sim.setVisible(False)
        lay.addWidget(self.c_sim)
        lay.addStretch(1)
        self._fill()
        self.set_analysis(None)

    # ------------------------------------------------------------------ skenario
    def _describe(self, s: Scenario) -> str:
        nm = {int(c): n for c, n in self.dock.classes()}
        def one(c):
            return t("semua", "all") if c in (None, "", "*") else nm.get(int(c), str(c))
        p = []
        if s.demand_mode != "trend":
            p.append({"target": "Target", "hybrid": "Hybrid"}[s.demand_mode] + ": " + ", ".join(f"{one(c)} {float(v):g} ha" for c, v in s.targets_ha.items()))
        p += [f"{one(m.get('from'))}→{one(m.get('to'))} ×{float(m['value']):g}" for m in s.multipliers if float(m["value"]) != 1]
        if s.rtrw_bonus or s.rtrw_strict:
            p.append("RTRW" + (f" +{s.rtrw_bonus:g}" if s.rtrw_bonus else "") + (t(" ketat", " strict") if s.rtrw_strict else ""))
        if s.elasticity_scale != 1:
            p.append(t("semua perubahan", "all changes") + f" ×{s.elasticity_scale:g}")
        if not s.protect_constraints:
            p.append(t("pembatas dilepas", "constraints released"))
        p += [a["name"] for a in s.attractors]
        return "; ".join(p) or t("netral (mengikuti tren historis)", "neutral (follows the historical trend)")

    def _fill(self) -> None:
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self.scenarios))
        for r, (s, on) in enumerate(self.scenarios):
            c = QTableWidgetItem("")
            c.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            c.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.tbl.setItem(r, 0, c)
            for j, x in ((1, s.name), (2, self._describe(s))):
                it = QTableWidgetItem(x)
                it.setToolTip(x)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.tbl.setItem(r, j, it)
        fit_table_height(self.tbl)
        self.tbl.blockSignals(False)

    def _checked(self, it) -> None:
        if it.column() == 0:
            s, _ = self.scenarios[it.row()]
            self.scenarios[it.row()] = (s, it.checkState() == Qt.CheckState.Checked)

    def _name(self, name: str, skip: int = -1) -> str:
        used = {s.name for i, (s, _) in enumerate(self.scenarios) if i != skip}
        out, k = name, 2
        while out in used:
            out, k = f"{name} {k}", k + 1
        return out

    def add(self, s: Scenario) -> None:
        s.name = self._name(s.name)
        self.scenarios.append((s, True))
        self._fill()
        self.tbl.selectRow(len(self.scenarios) - 1)

    def edit(self) -> None:
        r = self.tbl.currentRow()
        if not 0 <= r < len(self.scenarios):
            self.dock.push_message(t("Pilih satu skenario di tabel.", "Select a scenario in the table."), "Info")
            return
        cfg = self.dock.collect_config()
        res = self._result
        areas = dict(zip(res.codes, res.areas_ha[-1])) if res else {}
        base = res.years[-1] if res else self.target.value() - 1
        dlg = ScenarioDialog(self.scenarios[r][0], self.dock.classes(), areas, base, self.target.value(), any(z.get("classes") for z in cfg.zoning.get("rules", {}).values()),
                             bool(cfg.constraints), cfg.output_dir, self)
        if exec_dialog(dlg):
            dlg.sc.name = self._name(dlg.sc.name, r)
            self.scenarios[r] = (dlg.sc, self.scenarios[r][1])
            self._fill()

    def remove(self) -> None:
        r = self.tbl.currentRow()
        if 0 <= r < len(self.scenarios):
            del self.scenarios[r]
            self._fill()

    def load_example(self) -> None:
        r = self.tbl.currentRow()
        built = self.dock.tab_factors.built.currentData()
        if not 0 <= r < len(self.scenarios) or self.scenarios[r][0].key not in PRESET_KEYS[1:]:
            self.dock.push_message(t("Pilih skenario Moderat, Optimis, atau Pesimis di tabel.", "Select the Moderate, Optimistic or Pessimistic scenario in the table."), "Info")
            return
        if built is None:
            self.dock.push_message(t("Pilih kelas lahan terbangun di Tab 2 dulu.", "Select the built-up class on Tab 2 first."), "Warning")
            return
        cl = [(c, n) for c, n in self.dock.classes() if c != built]
        s = example_values(self.scenarios[r][0], int(built), [c for c, n in cl if FARM_CLASS.search(n)], [c for c, n in cl if FOREST_CLASS.search(n)])
        self.scenarios[r] = (s, self.scenarios[r][1])
        self._fill()
        self.dock.push_message(t("Contoh dimuat. Angkanya hanya ilustrasi; sesuaikan dengan studi kasus Anda.", "Example loaded. The numbers are illustrative only; adapt them to your case."), "Warning", 8)

    # ------------------------------------------------------------------ keadaan
    def set_analysis(self, res: Optional[AnalysisResult]) -> None:
        self._result = res
        ok = res is not None
        self.notice.setVisible(not ok)
        if ok:
            base = res.years[-1]
            self.base_label.setText(str(base))
            self.target.setMinimum(base + 1)
            if self.target.value() <= base:
                self.target.setValue(base + 20)
        else:
            self.base_label.setText("—")
        self._update_preview()
        self.set_busy(self._busy)

    def show_gate(self, state: str) -> None:
        txt, kind = {
            "none": (t("Terkunci: jalankan kalibrasi di Tab 3 dulu.", "Locked: run the calibration on Tab 3 first."), "warn"),
            "stale": (t("Terkunci: parameter berubah sejak kalibrasi terakhir. Ulangi kalibrasi di Tab 3.", "Locked: parameters changed since the last calibration. Repeat it on Tab 3."), "warn"),
            "review": (t("Terkunci: tinjau hasil kalibrasi di Tab 3 lalu pilih lanjut.", "Locked: review the calibration on Tab 3 and choose to continue."), "warn"),
            "passed": (t("Kalibrasi memenuhi ambang.", "The calibration meets the thresholds."), "ok"),
            "accepted": (t("Kalibrasi di bawah ambang, dilanjutkan atas keputusan Anda.", "The calibration is below threshold; continued by your decision."), "warn")}[state]
        set_status(self.gate, txt, kind)
        self._gate_open = state in ("passed", "accepted")
        self.set_busy(self._busy)

    def _update_preview(self) -> None:
        if self._result is None:
            self.years_preview.setText("")
            return
        try:
            years = markov.build_time_steps(self._result.years[-1], self.target.value(), self.step.value())
            self.years_preview.setText(t("Tahun keluaran: ", "Output years: ") + ", ".join(map(str, years)))
        except ValueError as exc:
            self.years_preview.setText(str(exc))

    def show_projection(self, res: AnalysisResult, proj: ProjectionResult) -> None:
        hdr = [t("Kelas", "Class")] + [str(y) for y in res.years] + [f"{y}*" for y in proj.years]
        hist, pa = np.array(res.areas_ha), np.array(proj.areas_ha)
        self.proj_table.setColumnCount(len(hdr))
        self.proj_table.setHorizontalHeaderLabels(hdr)
        fill_table(self.proj_table, [[nm] + [float(v) for v in hist[:, i]] + [float(v) for v in pa[:, i]] for i, nm in enumerate(res.names)])
        self.proj_table.setToolTip(t("* = proyeksi Markov (ha)", "* = Markov projection (ha)"))
        self.proj_warn.setText("\n".join("⚠ " + w for w in proj.warnings))
        self.proj_warn.setVisible(bool(proj.warnings))
        self.proj_images.set_images(proj.charts)
        self.c_res.setVisible(True)

    def show_simulation(self, sim: Optional[dict]) -> None:
        self.c_sim.setVisible(sim is not None)
        if sim is None:
            return
        y0, y1 = sim["from_year"], sim["target_year"]
        self.sim_table.setColumnCount(2 + len(sim["scenarios"]))
        self.sim_table.setHorizontalHeaderLabels([t("Kelas", "Class"), f"{y0} (ha)"] + [s["name"] for s in sim["scenarios"]])
        base = sim["history_areas_ha"][-1]
        fill_table(self.sim_table, [[n, float(base[i])] + [float(s["areas_ha"][-1][i]) for s in sim["scenarios"]] for i, n in enumerate(sim["class_names"])])
        w = [f"{s['name']}: {x}" for s in sim["scenarios"] for x in s["warnings"]] + sim["warnings"]
        self.sim_info.setText(t(f"Luas per kelas pada {y1}.", f"Area by class in {y1}.") + ("\n" + "\n".join("⚠ " + x for x in w) if w else ""))
        ch = sim["charts"]
        self.sim_images.set_images([c for c in ch if "10_area" in c or "11_net" in c] + [c for c in ch if f"_map_{y1}" in c and "/20_" in c.replace("\\", "/")][:4])

    # ------------------------------------------------------------------ konfigurasi
    def to_config(self, cfg: ProjectConfig) -> None:
        cfg.target_year = self.target.value()
        cfg.step_years = self.step.value()
        cfg.scenarios = [{**s.to_dict(), "run": on} for s, on in self.scenarios]
        cfg.monte_carlo = {"runs": self.mc.value(), "alpha": self.mc_alpha.value()}
        cfg.standalone_ml = self.mode_b.isChecked()

    def from_config(self, cfg: ProjectConfig) -> None:
        if cfg.scenarios:
            self.scenarios = [(Scenario.from_dict(d), bool(d.get("run", True))) for d in cfg.scenarios]
        m = cfg.monte_carlo or {}
        self.mc.setValue(int(m.get("runs") or 0))
        self.mc_alpha.setValue(float(m.get("alpha") or 0.5))
        self.mode_b.setChecked(bool(cfg.standalone_ml))
        self._fill()

    _gate_open = False

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        ok = not busy and self._result is not None
        self.btn_project.setEnabled(ok)
        self.btn_run.setEnabled(ok and self._gate_open)
