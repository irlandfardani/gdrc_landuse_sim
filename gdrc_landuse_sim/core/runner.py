"""Orkestrasi analisis v0.1: harmonisasi -> luas per kelas -> transisi Markov -> tabel & grafik.

Fungsi di sini tidak bergantung pada QGIS, sehingga dapat dijalankan dari QgsTask,
skrip, maupun pytest. Progres dilaporkan lewat callback ``progress(persen, pesan)``.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import charts, markov, stats
from .harmonize import check_alignment, harmonize
from .legend import Legend
from .project import ProjectConfig
from .raster_io import choose_dtype_nodata, read_raster, write_raster
from .text import set_lang as _set_core_lang
from .text import tx

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

TITLES = {
    "id": {
        "area": "Luas Tutupan Lahan per Kelas",
        "comp": "Komposisi Tutupan Lahan",
        "trans": "Matriks Probabilitas Transisi {a}–{b}",
        "gl": "Perubahan Tutupan Lahan {a}–{b}",
        "map": "Peta Tutupan Lahan {y}",
        "proj": "Proyeksi Kuantitas Tutupan Lahan (Rantai Markov)",
        "proj_bar": "Luas per Kelas: Historis dan Proyeksi",
        "sub_area": "Luas dalam hektare pada area yang valid di semua tahun",
        "sub_trans": "Baris = kelas asal, kolom = kelas tujuan; angka bawah = luas (ha)",
        "sub_proj": "Garis putus-putus = proyeksi kuantitas (non-spasial) rantai Markov",
    },
    "en": {
        "area": "Land Cover Area by Class",
        "comp": "Land Cover Composition",
        "trans": "Transition Probability Matrix {a}–{b}",
        "gl": "Land Cover Change {a}–{b}",
        "map": "Land Cover Map {y}",
        "proj": "Land Cover Quantity Projection (Markov Chain)",
        "proj_bar": "Area by Class: Historical and Projected",
        "sub_area": "Area in hectares over cells valid in every year",
        "sub_trans": "Rows = from class, columns = to class; lower number = area (ha)",
        "sub_proj": "Dashed lines = non-spatial Markov chain quantity projection",
    },
}


def _headers(lang: str) -> dict:
    if lang == "id":
        return {"code": "kode", "class": "kelas", "pers": "persisten (ha)", "gain": "bertambah (ha)",
                "loss": "berkurang (ha)", "net": "bersih (ha)", "swap": "swap (ha)",
                "area_sheet": "Luas per kelas", "proj_sheet": "Proyeksi Markov"}
    return {"code": "code", "class": "class", "pers": "persistence (ha)", "gain": "gain (ha)",
            "loss": "loss (ha)", "net": "net change (ha)", "swap": "swap (ha)",
            "area_sheet": "Area by class", "proj_sheet": "Markov projection"}


class Canceled(Exception):
    """Dilempar bila pengguna membatalkan proses."""


@dataclass
class AnalysisResult:
    run_dir: str
    roles: list[str]
    years: list[int]
    harmonized: dict[str, str]
    grid: dict
    pixel_area_m2: float
    codes: list[int]
    names: list[str]
    areas_ha: list[list[float]]           # (tahun, kelas)
    excluded_ha: float
    unknown_codes: list[int]
    periods: list[dict]                   # tiap periode: from/to tahun, area matriks (ha), P
    excluded_classes: list = field(default_factory=list)   # kelas tidak dimodelkan + luasnya
    tables: list[str] = field(default_factory=list)
    charts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_ha(self) -> float:
        return float(np.sum(self.areas_ha[-1])) if self.areas_ha else 0.0

    def period(self, a: int, b: int) -> Optional[dict]:
        for p in self.periods:
            if p["from_year"] == a and p["to_year"] == b:
                return p
        return None

    def main_period(self) -> dict:
        """Periode T1->T2 (dasar Markov)."""
        return self.periods[-1]

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def save(self) -> Path:
        path = Path(self.run_dir) / "summary.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, run_dir: str | Path) -> "AnalysisResult":
        data = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
        return cls(**data)


def new_run_dir(output_dir: str, label: str) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    d = Path(output_dir) / "runs" / f"{stamp}_{label}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def run_change_analysis(cfg: ProjectConfig, legend: Legend, progress: Optional[ProgressFn] = None,
                        is_canceled: Optional[CancelFn] = None, logo_path: Optional[str] = None) -> AnalysisResult:
    """Jalankan analisis perubahan tutupan lahan historis (v0.1)."""
    progress = progress or (lambda p, m: None)
    is_canceled = is_canceled or (lambda: False)
    lang = cfg.lang if cfg.lang in TITLES else "en"
    _set_core_lang(lang)
    T = TITLES[lang]

    def check():
        if is_canceled():
            raise Canceled()

    errors = cfg.validate_inputs()
    if errors:
        raise ValueError("\n".join(errors))
    full_legend = legend
    legend = full_legend.included()          # hanya kelas yang dimodelkan
    excluded_classes = full_legend.excluded()
    if len(legend) < 2:
        raise ValueError(tx("Legenda minimal berisi 2 kelas. Baca kelas dari raster atau pilih preset.", "The legend needs at least 2 classes. Read classes from the rasters or choose a preset."))

    roles = cfg.filled_roles()
    inputs = {r: cfg.input(r).path for r in roles}
    years = [cfg.input(r).year for r in roles]
    run_dir = new_run_dir(cfg.output_dir, "analysis")
    notes: list[str] = []
    warnings: list[str] = []
    log_lines: list[str] = []

    def log(p: float, msg: str) -> None:
        log_lines.append(f"[{_dt.datetime.now():%H:%M:%S}] {msg}")
        progress(p, msg)

    # 1. keselarasan -------------------------------------------------------
    log(2, tx("Memeriksa keselarasan raster", "Checking raster alignment"))
    report = check_alignment(inputs, "T2")
    warnings += report.warnings
    (run_dir / "alignment_report.json").write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    check()

    # 2. harmonisasi -------------------------------------------------------
    gdal_type, out_nodata = choose_dtype_nodata(legend.codes)
    harm_dir = run_dir / "harmonized"
    harmonized, tgrid, hnotes = harmonize(
        inputs, str(harm_dir), "T2", cfg.target_epsg, cfg.resolution, out_nodata,
        progress=lambda f, m: log(5 + 30 * f, m),
    )
    notes += hnotes
    grid = tgrid.grid
    check()

    # 3. baca & indeks kelas ----------------------------------------------
    log(38, tx("Membaca peta dan menyusun masker area valid", "Reading maps and building the valid-area mask"))
    codes = legend.codes
    n = len(codes)
    idx_maps: list[np.ndarray] = []
    common = np.ones((grid.height, grid.width), dtype=bool)
    excl_masks = {c.code: np.zeros((grid.height, grid.width), dtype=bool) for c in excluded_classes}
    unknown: set[int] = set()
    for r in roles:
        rd = read_raster(harmonized[r])
        valid = rd.valid_mask()
        mapped = full_legend.remap(rd.array)          # nilai asli -> kode urut legenda
        not_mapped = valid & (mapped < 0)
        if not_mapped.any():
            vals = np.unique(rd.array[not_mapped])
            unknown.update(int(v) for v in vals if np.isfinite(v))
        for code, m in excl_masks.items():
            m |= valid & (mapped == code)
        idx = markov.to_index(mapped, codes)          # kelas tidak dimodelkan -> -1
        common &= valid & (idx >= 0)
        idx_maps.append(idx)
        del rd, mapped
        check()
    if unknown:
        warnings.append(tx("Nilai berikut ada di raster tetapi tidak ada di legenda dan diabaikan: ",
                           "These raster values are not in the legend and were ignored: ")
                        + ", ".join(str(u) for u in sorted(unknown)))
    excluded_report = []
    pixel_area = grid.pixel_area_m2()
    for c in excluded_classes:
        ha = float(excl_masks[c.code].sum() * pixel_area / stats.M2_PER_HA)
        excluded_report.append({"code": c.code, "name": c.name, "ha": ha})
    if excluded_classes:
        notes.append(tx("Kelas tidak dimodelkan (dikeluarkan dari perhitungan): ",
                        "Classes not modelled (excluded from the calculation): ")
                     + "; ".join(f"{e['name']} {e['ha']:.2f} ha" for e in excluded_report)
                     + tx(" (sel tempat kelas ini muncul di tahun mana pun).", " (cells where the class occurs in any year)."))
    del excl_masks
    total_cells = grid.width * grid.height
    excluded_ha = (total_cells - int(common.sum())) * pixel_area / stats.M2_PER_HA
    if common.sum() == 0:
        raise ValueError(tx("Tidak ada piksel yang valid di semua tahun. Periksa NoData, legenda, dan keselarasan peta.", "No cell is valid in every year. Check NoData, the legend and map alignment."))

    # 4. luas per kelas ----------------------------------------------------
    log(48, tx("Menghitung luas per kelas", "Computing area by class"))
    areas = np.array([stats.counts_to_ha(markov.class_counts(ix, n, common), pixel_area) for ix in idx_maps])

    # 5. transisi per periode ---------------------------------------------
    periods = []
    for k in range(len(roles) - 1):
        a, b = years[k], years[k + 1]
        log(55 + 10 * k, tx(f"Tabulasi silang {a}→{b}", f"Cross-tabulating {a}→{b}"))
        counts = markov.cross_tab(idx_maps[k], idx_maps[k + 1], n, common)
        area_m = stats.counts_to_ha(counts, pixel_area)
        P = markov.transition_matrix(counts)
        summ = markov.change_summary(area_m)
        periods.append({
            "from_role": roles[k], "to_role": roles[k + 1], "from_year": a, "to_year": b,
            "area_matrix_ha": area_m.tolist(), "P": P.tolist(), "summary": summ.to_dict(),
        })
        check()

    # 6. raster harmonisasi berlegenda (untuk QGIS) -------------------------
    log(72, tx("Menulis raster kerja berlegenda", "Writing styled working rasters"))
    styled: dict[str, str] = {}
    lut = np.array(codes, dtype=np.int64)
    for r, ix in zip(roles, idx_maps):
        out = np.where(common, lut[np.clip(ix, 0, n - 1)], out_nodata)
        p = write_raster(harm_dir / f"lulc_{r}_{cfg.input(r).year}.tif", out.astype(_np_dtype(gdal_type)), grid,
                         out_nodata, gdal_type, legend, f"LULC {cfg.input(r).year}")
        styled[r] = str(p)
    check()

    # 7. tabel -------------------------------------------------------------
    log(78, tx("Menulis tabel statistik", "Writing statistical tables"))
    tdir = run_dir / "tables"
    tables: list[Path] = []
    pct = stats.percent(areas)
    H = _headers(lang)
    head = [H["code"], H["class"]] + [f"{y} (ha)" for y in years] + [f"{y} (%)" for y in years]
    rows = [[c, nm] + list(areas[:, i]) + list(pct[:, i]) for i, (c, nm) in enumerate(zip(codes, legend.names))]
    rows.append(["", "TOTAL"] + list(areas.sum(axis=1)) + [100.0] * len(years))
    tables += stats.write_table(tdir / "area_by_class", head, rows, H["area_sheet"])
    for p in periods:
        a, b = p["from_year"], p["to_year"]
        am = np.array(p["area_matrix_ha"])
        Pm = np.array(p["P"])
        hdr = [f"{a} \\ {b}"] + legend.names + ["Total"]
        tables += stats.write_table(tdir / f"area_matrix_{a}_{b}", hdr,
                                    [[nm] + list(am[i]) + [am[i].sum()] for i, nm in enumerate(legend.names)]
                                    + [["Total"] + list(am.sum(axis=0)) + [am.sum()]], f"Area {a}-{b}")
        tables += stats.write_table(tdir / f"probability_matrix_{a}_{b}", [f"{a} \\ {b}"] + legend.names,
                                    [[nm] + list(Pm[i]) for i, nm in enumerate(legend.names)], f"P {a}-{b}")
        s = p["summary"]
        tables += stats.write_table(
            tdir / f"gain_loss_{a}_{b}",
            [H["code"], H["class"], H["pers"], H["gain"], H["loss"], H["net"], H["swap"]],
            [[c, nm, s["persistence"][i], s["gains"][i], s["losses"][i], s["net"][i], s["swap"][i]]
             for i, (c, nm) in enumerate(zip(codes, legend.names))], f"Gain-loss {a}-{b}")
    check()

    # 8. grafik --------------------------------------------------------------
    log(84, tx("Membuat grafik", "Drawing charts"))
    cdir = run_dir / "charts"
    chart_paths: list[Path] = []
    chart_paths.append(charts.plot_area_by_year(years, areas, legend, cdir / "01_area_by_class.png",
                                                T["area"], T["sub_area"], lang))
    chart_paths.append(charts.plot_composition(years, areas, legend, cdir / "02_composition.png",
                                               T["comp"], T["sub_area"], lang))
    for i, p in enumerate(periods):
        a, b = p["from_year"], p["to_year"]
        chart_paths.append(charts.plot_transition_heatmap(
            np.array(p["P"]), legend, cdir / f"03_transition_{a}_{b}.png", T["trans"].format(a=a, b=b),
            T["sub_trans"], np.array(p["area_matrix_ha"]), lang))
        s = p["summary"]
        chart_paths.append(charts.plot_gain_loss(np.array(s["gains"]), np.array(s["losses"]), legend,
                                                 cdir / f"04_gain_loss_{a}_{b}.png", T["gl"].format(a=a, b=b),
                                                 "", lang))
        check()
    for j, (r, ix) in enumerate(zip(roles, idx_maps)):
        log(90 + 2 * j, tx(f"Membuat peta {years[j]}", f"Drawing map {years[j]}"))
        shown = np.where(common, ix, -1)
        chart_paths.append(charts.plot_lulc_map(
            shown, legend, grid.extent, cdir / f"05_map_{years[j]}.png", T["map"].format(y=years[j]),
            grid.crs_label, grid.is_projected, grid.linear_unit_to_m, lang, logo_path=logo_path))
        check()

    result = AnalysisResult(
        run_dir=str(run_dir), roles=roles, years=years, harmonized=styled, grid=grid.to_dict(),
        pixel_area_m2=pixel_area, codes=codes, names=legend.names, areas_ha=areas.tolist(),
        excluded_ha=float(excluded_ha), unknown_codes=sorted(unknown), periods=periods,
        excluded_classes=excluded_report,
        tables=[str(t) for t in tables], charts=[str(c) for c in chart_paths], notes=notes, warnings=warnings,
    )
    legend.save_json(run_dir / "legend.json")
    full_legend.save_json(run_dir / "legend_full.json")
    cfg_copy = ProjectConfig.from_dict(cfg.to_dict())
    cfg_copy.last_run_dir = str(run_dir)
    (run_dir / "run_config.json").write_text(json.dumps(cfg_copy.to_dict(), indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    result.save()
    log(100, tx("Analisis selesai", "Analysis finished"))
    (run_dir / "run.log").write_text("\n".join(log_lines + [""] + [tx("CATATAN: ", "NOTE: ") + x for x in notes]
                                               + [tx("PERINGATAN: ", "WARNING: ") + x for x in warnings]), encoding="utf-8")
    return result


def _np_dtype(gdal_type: int):
    from osgeo import gdal
    return {gdal.GDT_Byte: np.uint8, gdal.GDT_UInt16: np.uint16}.get(gdal_type, np.int32)


@dataclass
class ProjectionResult:
    years: list[int]
    areas_ha: list[list[float]]
    tables: list[str]
    charts: list[str]
    warnings: list[str]


def run_markov_projection(result: AnalysisResult, legend: Legend, target_year: int, step_years: int,
                          lang: str = "en") -> ProjectionResult:
    """Proyeksi kuantitas (non-spasial) dari periode T1->T2 ke tahun target."""
    lang = lang if lang in TITLES else "en"
    _set_core_lang(lang)
    T = TITLES[lang]
    H = _headers(lang)
    period = result.main_period()
    P = np.array(period["P"])
    base_year = period["to_year"]
    interval = period["to_year"] - period["from_year"]
    years = markov.build_time_steps(base_year, int(target_year), int(step_years))
    hist = np.array(result.areas_ha)
    proj = markov.project_areas(hist[-1], P, base_year, interval, years)
    run_dir = Path(result.run_dir)
    tdir, cdir = run_dir / "tables", run_dir / "charts"
    head = [H["code"], H["class"]] + [str(y) for y in result.years] + [f"{y}*" for y in years]
    rows = [[c, nm] + list(hist[:, i]) + list(proj.areas[:, i]) for i, (c, nm) in enumerate(zip(result.codes, legend.names))]
    rows.append(["", "TOTAL"] + list(hist.sum(axis=1)) + list(proj.areas.sum(axis=1)))
    tables = stats.write_table(tdir / f"markov_projection_{base_year}_{target_year}", head, rows, H["proj_sheet"])
    ch = [
        charts.plot_projection(result.years, hist, years, proj.areas, legend,
                               cdir / f"06_markov_projection_{target_year}.png", T["proj"], T["sub_proj"], lang),
        charts.plot_area_by_year(list(result.years) + years, np.vstack([hist, proj.areas]), legend,
                                 cdir / f"07_area_historical_projected_{target_year}.png", T["proj_bar"],
                                 T["sub_proj"], lang),
    ]
    (run_dir / f"markov_projection_{target_year}.json").write_text(
        json.dumps(proj.to_dict(result.codes, legend.names), indent=2, ensure_ascii=False), encoding="utf-8")
    return ProjectionResult(years, proj.areas.tolist(), [str(t) for t in tables], [str(c) for c in ch], proj.warnings)
