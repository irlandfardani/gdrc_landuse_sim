"""Tab 6 - Laporan templat empat bagian dan narasi AI opsional."""
from __future__ import annotations

from typing import Optional

from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..compat import exec_dialog
from ..core import ai, report
from ..core.project import ProjectConfig
from ..i18n import current_lang, t
from . import secrets
from .widgets import Card, fill_table, hint, make_table, open_path, primary_button, row, secondary_button, set_status


class ReportTab(QWidget):
    def __init__(self, dock, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dock = dock
        self.files: dict = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)
        c = Card(t("1. Identitas Laporan", "1. Report Details"),
                 t("Laporan berisi (A) data, (B) metode dan rujukan, (C) hasil dan statistik, (D) kesimpulan dan implikasi. Semua angka berasal dari plugin.",
                   "The report covers (A) data, (B) methods and references, (C) results and statistics, (D) conclusions and implications. All numbers come from the plugin."))
        f = QFormLayout()
        self.f = {k: QLineEdit() for k in ("title", "region", "author", "institution", "lulc_source")}
        self.f["title"].setPlaceholderText(t("Laporan Prediksi Tutupan Lahan", "Land Cover Prediction Report"))
        self.f["region"].setPlaceholderText(t("mis. Kota Bandung", "e.g. Bandung City"))
        self.f["lulc_source"].setPlaceholderText(t("mis. Esri Land Cover 10 m", "e.g. Esri Land Cover 10 m"))
        for k, lab in (("title", t("Judul", "Title")), ("region", t("Wilayah studi", "Study area")), ("author", t("Penyusun", "Author")), ("institution", t("Institusi", "Institution")), ("lulc_source", t("Sumber peta tutupan lahan", "Land cover source"))):
            f.addRow(lab, self.f[k])
        c.add(f)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        c.add(self.status)
        lay.addWidget(c)

        c = Card(t("2. Narasi AI (opsional)", "2. AI Narrative (optional)"),
                 t("Laporan lengkap tetap tersusun tanpa AI. Bila diaktifkan, AI menambah narasi analisis dan implikasi, lalu setiap angkanya diperiksa terhadap data.",
                   "The full report is built without AI. When enabled, AI adds analytical and implication paragraphs, and every number in them is checked against the data."))
        self.use_ai = QCheckBox(t("Tambahkan narasi AI", "Add an AI narrative"))
        self.use_ai.toggled.connect(self._sync)
        c.add(self.use_ai)
        self.w = QWidget()
        f = QFormLayout(self.w)
        f.setContentsMargins(0, 0, 0, 0)
        self.prov = QComboBox()
        for k, p in ai.PROVIDERS.items():
            self.prov.addItem(p["title"], k)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.b_models = secondary_button(t("Muat Model", "Refresh Models"), t("Ambil daftar model dari penyedia", "Get the model list from the provider"))
        self.b_models.clicked.connect(self._models)
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.b_save = secondary_button(t("Simpan Kunci", "Save Key"), t("Disimpan terenkripsi di pengelola autentikasi QGIS", "Stored encrypted in the QGIS authentication manager"))
        self.b_forget = secondary_button(t("Hapus Kunci", "Delete Key"))
        self.b_save.clicked.connect(self._save_key)
        self.b_forget.clicked.connect(self._forget)
        self.prompt = QPlainTextEdit()
        self.prompt.setTabChangesFocus(True)
        self.prompt.setMinimumHeight(150)
        self.prompt.setPlaceholderText(t("Contoh:\n- Fokus pada alih fungsi lahan pertanian dan dampaknya bagi RDTR\n- Bandingkan setiap skenario secara rinci, termasuk per zona\n- Tambahkan rekomendasi untuk pemerintah daerah dalam bentuk butir\n- Bahasa untuk laporan dinas, sekitar 8 paragraf",
                                         "Example:\n- Focus on the loss of farmland and what it means for the detailed spatial plan\n- Compare every scenario in detail, including by zone\n- Add recommendations for the local government as bullets\n- Write for a government report, about 8 paragraphs"))
        b_prev = secondary_button(t("Lihat Prompt dan Data", "Preview Prompt and Data"), t("Seluruh teks yang dikirim ke AI", "Everything that is sent to the AI"))
        b_prev.clicked.connect(self._preview)
        f.addRow(t("Penyedia", "Provider"), self.prov)
        f.addRow("Model", row(self.model, self.b_models))
        f.addRow(t("Kunci API", "API key"), self.key)
        f.addRow("", row(self.b_save, self.b_forget, None))
        lab = QLabel(t("Perintah untuk AI (opsional)", "Instructions for the AI (optional)"))
        lab.setBuddy(self.prompt)
        f.addRow(lab)
        f.addRow(self.prompt)
        f.addRow(hint(t("Atur fokus, kedalaman, panjang, gaya bahasa, atau topik tambahan. Fakta dan angka yang Anda tulis di sini boleh dipakai AI. Aturan dasar tetap berlaku: AI tidak boleh mengarang angka atau menyembunyikan akurasi yang rendah.",
                        "Set the focus, depth, length, tone or extra topics. The AI may use facts and numbers you write here. The basic rules still apply: the AI must not invent numbers or hide low accuracy.")))
        f.addRow(row(b_prev, None))
        c.add(self.w)
        c.add(hint(t("Yang dikirim hanya angka agregat, nama wilayah studi, kelas, faktor, zona, dan skenario, serta perintah yang Anda tulis. Raster, vektor, koordinat, dan lokasi berkas tidak dikirim. Biaya pemakaian API ditagih penyedia ke akun Anda.",
                     "Only aggregate numbers, the names of the study area, classes, factors, zones and scenarios, and the instructions you write are sent. Rasters, vectors, coordinates and file paths are not. The provider bills API use to your account.")))
        self.prov.currentIndexChanged.connect(self._provider)
        lay.addWidget(c)

        self.btn = primary_button(t("Buat Laporan", "Create Report"))
        self.btn.clicked.connect(self.dock.create_report)
        lay.addWidget(self.btn)
        self.c_out = Card(t("Laporan", "Report"))
        self.out = QLabel("")
        self.out.setWordWrap(True)
        self.c_out.add(self.out)
        self.b_docx, b_md, b_dir = secondary_button(t("Buka Word", "Open Word")), secondary_button("Markdown"), secondary_button("Folder")
        self.b_docx.clicked.connect(lambda: open_path(self.files.get("docx", "")))
        b_md.clicked.connect(lambda: open_path(self.files.get("md", "")))
        b_dir.clicked.connect(lambda: open_path(self.files.get("dir", "")))
        self.c_out.add(row(self.b_docx, b_md, b_dir, None))
        self.tbl = make_table([t("Angka", "Number"), t("Bagian", "Section"), t("Konteks", "Context")], stretch_col=2)
        self.c_out.add(self.tbl)
        self.c_out.setVisible(False)
        lay.addWidget(self.c_out)
        lay.addStretch(1)
        self._provider()
        self._sync()

    def _sync(self, *_):
        self.w.setVisible(self.use_ai.isChecked())

    def _provider(self, *_):
        p = self.prov.currentData()
        self.model.clear()
        self.model.addItems(ai.PROVIDERS[p]["models"])
        self.model.setCurrentText(ai.PROVIDERS[p]["default"])
        self.key.clear()
        saved = secrets.has_key(p)
        self.key.setPlaceholderText(t("(tersimpan)", "(saved)") if saved else t("tempel kunci API", "paste your API key"))
        self.b_forget.setEnabled(saved)

    def instructions(self) -> str:
        """Perintah tambahan pengguna untuk narasi AI."""
        return self.prompt.toPlainText().strip()

    def api_key(self) -> str:
        return self.key.text().strip() or secrets.load_key(self.prov.currentData())

    def _save_key(self) -> None:
        if not self.key.text().strip():
            return
        if secrets.save_key(self.prov.currentData(), self.key.text().strip()):
            self.dock.push_message(t("Kunci API disimpan terenkripsi.", "API key saved encrypted."), "Success")
            self._provider()
        else:
            self.dock.push_message(t("Kunci tidak disimpan. Anda tetap dapat memakainya untuk sesi ini.", "The key was not saved. You can still use it for this session."), "Warning")

    def _forget(self) -> None:
        secrets.forget_key(self.prov.currentData())
        self._provider()

    def _models(self) -> None:
        k, p = self.api_key(), self.prov.currentData()
        if not k:
            self.dock.push_message(t("Isi kunci API dulu.", "Enter the API key first."), "Warning")
            return

        def done(names):
            cur = self.model.currentText()
            self.model.clear()
            self.model.addItems(names)
            self.model.setCurrentText(cur if cur in names else (names[0] if names else cur))
            self.dock.push_message(t(f"{len(names)} model dimuat.", f"{len(names)} models loaded."), "Success")
        self.dock.start_task(t("Memuat daftar model", "Loading the model list"), lambda prog, c: ai.list_models(p, k), done)

    def _preview(self) -> None:
        data = self.dock.ai_payload()
        if data is None:
            return
        d = QDialog(self)
        d.setWindowTitle(t("Prompt dan data yang dikirim ke AI", "Prompt and data sent to the AI"))
        d.resize(620, 560)
        v = QVBoxLayout(d)
        system, user = ai.build_prompt(data, current_lang(), self.instructions())
        e = QPlainTextEdit(t("ATURAN BAWAAN PLUGIN", "BUILT-IN RULES OF THE PLUGIN") + f"\n{system}\n\n" + "-" * 40 + f"\n{user}")
        e.setReadOnly(True)
        v.addWidget(e)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        b.rejected.connect(d.reject)
        v.addWidget(b)
        exec_dialog(d)

    def show_inputs(self, ana: bool, cal: bool, sim: bool) -> None:
        yes, no = "✔ ", "✖ "
        set_status(self.status, "   ".join(((yes if ok else no) + n) for ok, n in ((ana, t("Analisis", "Analysis")), (cal, t("Kalibrasi", "Calibration")), (sim, t("Simulasi", "Simulation")))), "ok" if ana and cal and sim else "warn")
        err = report.docx_error()
        self.status.setToolTip(t("python-docx belum dapat dimuat; laporan ditulis sebagai Markdown. ", "python-docx cannot be loaded; the report is written as Markdown. ") + err if err else "")

    def show_files(self, files: dict, narrative: Optional[dict]) -> None:
        self.files = files
        self.b_docx.setVisible(bool(files["docx"]))
        msg = t("Laporan disimpan di ", "Report saved in ") + files["dir"]
        if files["docx_error"]:
            msg += "\n" + t(f"Berkas Word tidak dibuat karena python-docx gagal dimuat ({files['docx_error']}). Pasang lewat Tentang.", f"No Word file because python-docx could not be loaded ({files['docx_error']}). Install it from About.")
        n = len(narrative["issues"]) if narrative else 0
        if narrative:
            k = len(narrative.get("author_numbers") or [])
            own = t(f" {k} angka berasal dari perintah Anda, bukan dari data plugin.", f" {k} number(s) come from your instructions, not from the plugin's data.") if k else ""
            msg += "\n" + (t(f"Pemeriksa angka menandai {n} angka pada narasi AI. Periksa sebelum laporan dipakai.", f"The number checker flagged {n} number(s) in the AI narrative. Check them before using the report.") + own if n
                           else t("Tidak ada angka yang ditandai pemeriksa.", "The number checker flagged nothing.") + own + t(" Kalimatnya tetap perlu Anda baca.", " You still need to read the text."))
            if narrative.get("truncated"):
                msg += "\n⚠ " + t("Jawaban AI terpotong karena terlalu panjang, jadi bagian akhirnya bisa hilang. Minta narasi yang lebih pendek lalu buat laporan lagi.", "The AI's answer was cut off because it was too long, so its last part may be missing. Ask for a shorter narrative and create the report again.")
        self.out.setText(msg)
        fill_table(self.tbl, [[i["number"], i["section"], i["context"]] for i in narrative["issues"]] if n else [])
        self.tbl.setVisible(bool(n))
        self.c_out.setVisible(True)

    def to_config(self, cfg: ProjectConfig) -> None:
        cfg.report = {k: w.text().strip() for k, w in self.f.items()}
        cfg.report.update({"ai": self.use_ai.isChecked(), "provider": self.prov.currentData(), "model": self.model.currentText().strip(), "instructions": self.instructions()})

    def from_config(self, cfg: ProjectConfig) -> None:
        r = cfg.report or {}
        for k, w in self.f.items():
            w.setText(r.get(k, ""))
        self.prompt.setPlainText(r.get("instructions", ""))
        self.use_ai.setChecked(bool(r.get("ai")))
        if r.get("provider") in ai.PROVIDERS:
            self.prov.setCurrentIndex(self.prov.findData(r["provider"]))
            if r.get("model"):
                self.model.setCurrentText(r["model"])

    def set_busy(self, busy: bool) -> None:
        self.btn.setEnabled(not busy and self.dock.state.result is not None)
        self.b_models.setEnabled(not busy)
