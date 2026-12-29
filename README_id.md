# GDRC Landuse/Landcover Prediction

**QGIS Spatio-Temporal LULC Prediction & Spatial Policy Plugin**
Geospatial and Disaster Research Center (GDRC) · *Design by Irland Fardani @2026*

Versi saat ini: **0.10.3** · Bahasa bawaan antarmuka: **Inggris** (Indonesia dapat dipilih di header) · QGIS 3.28 s.d. 4.x (utama: QGIS 3.40 LTR) · Lisensi GNU GPL v2+ · [English README](README.md)

---

## 1. Instalasi

### A. Pengguna (ZIP)
1. Buka QGIS 3.40 → **Plugins → Manage and Install Plugins → Install from ZIP**.
2. Pilih `dist/gdrc_landuse_sim-0.10.3.zip` → **Install Plugin**.
3. Centang **GDRC Landuse/Landcover Prediction** di tab *Installed*. Ikon GDRC muncul di toolbar dan di menu **Raster → GDRC Landuse/Landcover Prediction**.

### B. Pengembang (kode langsung dari folder repositori)
1. Klik ganda `scripts/install_dev_windows.bat` (untuk QGIS 4: jalankan `install_dev_windows.bat qgis4` dari Command Prompt).
   Skrip membuat *junction* dari folder plugin profil QGIS ke `gdrc_landuse_sim/` di folder ini.
2. Aktifkan plugin di Plugin Manager, lalu pasang plugin **Plugin Reloader**. Setiap kali kode diubah, muat ulang
   plugin lewat Plugin Reloader tanpa menutup QGIS.

> Nama paket Python tetap `gdrc_landuse_sim` (tidak terlihat pengguna) agar instalasi dan junction yang sudah ada tidak rusak.

> Jangan memasang versi ZIP dan versi junction bersamaan, karena keduanya memakai nama folder yang sama.

## 2. Pustaka Python

| Pustaka | Status | Dipakai untuk |
| --- | --- | --- |
| numpy, GDAL, matplotlib, scipy, Pillow | Bawaan installer QGIS Windows | Seluruh inti: analisis, simulasi, ML bawaan, GIF |
| python-docx | Opsional | Laporan Word (Markdown selalu dibuat) |
| openpyxl | Opsional | Tabel Excel (CSV selalu dibuat) |
| earthengine-api | Opsional | Unduhan Google Earth Engine |
| scikit-learn, xgboost | Opsional | ML lebih cepat, HistGB, XGBoost. Tanpa ini Random Forest, MLP, dan regresi logistik memakai mesin bawaan |

Pasang lewat **Tentang → Pasang ke Python QGIS**. Perintahnya mengunci versi numpy dan scipy milik QGIS supaya tidak
tergantikan.

## 3. Alur kerja

1. **Data**: peta T0 (disarankan), T1, T2, legenda, folder keluaran → *Jalankan Analisis Perubahan*. Peta dapat diunduh dari Earth Engine.
2. **Faktor**: faktor pendorong, pembatas, matriks konversi 0/1, RTRW, KRB.
3. **Model**: tanpa peta potensi, multikriteria, atau machine learning → *Jalankan Kalibrasi* → tinjau gerbang.
4. **Simulasi**: tahun target, skenario, Monte Carlo, Mode B → *Jalankan Simulasi*.
5. **Hasil**: peta, grafik, tabel, GIF. 6. **Laporan**: Word dan Markdown, narasi AI opsional dengan kotak perintah.

Tombol **Berikutnya** di bawah tab aktif setelah syarat tab terpenuhi (analisis, minimal satu faktor, kalibrasi diterima, simulasi).

Panduan lengkap ada di tombol **Bantuan** (`gdrc_landuse_sim/help`).

```text
<folder keluaran>/runs/<waktu>_analysis | _calibration | _simulation_<tahun>
    harmonized/ atau maps/   charts/   tables/   summary.json   run_config.json   run.log   *_animation.gif   animations/
<folder keluaran>/downloads/   unduhan GEE dan OSM
<folder keluaran>/reports/     report.docx, report.md, images/
```

## 4. Struktur kode

```text
gdrc_landuse_sim/
├── core/                    TANPA import QGIS (diuji pytest, dapat dipakai di Jupyter)
│   ├── legend, raster_io, harmonize, markov, stats, charts, project, runner   fondasi v0.1
│   ├── spatial.py           jarak, ketetanggaan, rasterisasi, turunan DEM, zona
│   ├── drivers.py fuzzy.py mce.py constraints.py conversion.py demand.py ca_engine.py animation.py    v0.2
│   ├── validation.py simulation.py charts_sim.py                                        v0.3 (kalibrasi + simulasi)
│   ├── ml_numpy.py ml_models.py association.py                                          v0.4
│   ├── scenarios.py planning.py landscape.py                                            v0.5
│   ├── gee.py osm.py http_client.py                                                     v0.6
│   └── report.py references.py ai.py                                                    v0.7
├── tasks/worker.py          QgsTask umum (latar belakang, dapat dibatalkan)
├── ui/                      dock, tab_data, tab_factors, tab_model, tab_simulation, tab_results, tab_report,
│                            dialog faktor/skenario/unduhan, alat AOI, penyimpanan kunci API
├── resources/  help/
tests/                       pytest: inti, laporan/AI/unduhan, integrasi QGIS (offscreen)
scripts/                     make_zip.py, install_dev_windows.bat
```

Contoh memakai inti tanpa QGIS:

```python
from gdrc_landuse_sim.core.project import ProjectConfig
from gdrc_landuse_sim.core.legend import Legend
from gdrc_landuse_sim.core.runner import run_change_analysis
from gdrc_landuse_sim.core.simulation import run_calibration, run_simulation

cfg = ProjectConfig.load("proyek.gdrcproj")
legend = Legend.from_dict(cfg.legend)
result = run_change_analysis(cfg, legend)
kalibrasi = run_calibration(cfg, result, legend.included())
simulasi = run_simulation(cfg, result, legend.included())
```

## 5. Pengujian

```bat
python -m pip install --user pytest mock
python -m pytest tests -q
```

Status 0.10.3: **89 tes lulus** di QGIS 3.34 (Qt 5) dan QGIS 4.4 (Qt 6), Linux offscreen, termasuk alur GUI lengkap dari data sampai laporan.
Pembelajar bawaan dibandingkan dengan scikit-learn, dan Kappa serta AUC dicocokkan dengan perhitungan scikit-learn.

v0.9.0 sudah dijalankan di Windows dengan data Jatisrono, termasuk unduhan OSM dan narasi AI (Gemini). Belum diuji: v0.10.x di Windows,
unduhan Earth Engine sungguhan, serta kotak perintah AI dengan layanan asli (tes memakai server tiruan).

Membuat ZIP: `python scripts/make_zip.py` → `dist/`.

## 6. Peta jalan

| Versi | Isi |
| --- | --- |
| v0.1 | Fondasi: GUI, harmonisasi, legenda, analisis perubahan, Markov ✔ |
| v0.2 s.d. v0.7 | CA-Markov spasial, gerbang kalibrasi, ML, skenario, RTRW/KRB, GEE/OSM, laporan dan AI ✔ (dirilis bersama sebagai 0.7.0) |
| v0.7.1 | Perbaikan OSM: area unduhan mengikuti peta Tab 1, data salah wilayah ditolak, jarak ke fitur jauh ✔ |
| v0.8.0 | Matriks konversi antarkelas berisi peluang transisi dari Tab 1 (diganti kembali menjadi 0/1 di v0.10.0) ✔ |
| v0.9.0 | Pembuat animasi: pilihan tahun, delay, loop count, format GIF/APNG/WebP/PNG ✔ |
| v0.10.0 | Matriks konversi kembali 0/1, tombol Berikutnya antartab, kotak perintah untuk narasi AI ✔ |
| v0.10.1 | Logo PWK Unisba di panel, jendela Tentang, peta, animasi, dan laporan ✔ |
| v0.10.2 | Persiapan portal plugin QGIS: pemindai keamanan bersih, tautan, README Inggris, lulus tes di QGIS 4.4 ✔ |
| v0.10.3 | Enum bergaya lama dihapus supaya lolos pemeriksaan Qt6 portal ✔ |
| v0.10.x | Uji lapangan dengan data nyata di Windows, perbaikan temuan, percepatan |
| v1.0 | Rilis ke QGIS Plugin Repository |

## 7. Mengunggah versi baru ke portal plugin QGIS

1. Naikkan `version` di `metadata.txt` dan `__init__.py`, tambahkan catatan di `changelog`.
2. Jalankan `python -m pytest tests -q`, lalu `bandit -r gdrc_landuse_sim` dan `detect-secrets scan --all-files gdrc_landuse_sim`. Portal memblokir versi yang masih punya temuan.
3. Kirim perubahan ke GitHub supaya isinya sama dengan ZIP.
4. Buat ZIP dengan `python scripts/make_zip.py`, lalu unggah di plugins.qgis.org.
