"""Orkestrasi kalibrasi, simulasi multi-skenario, dan ML mandiri (Mode B).

Semua fungsi bebas QGIS dan dapat dijalankan di thread latar atau dari skrip.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from . import association, charts, markov, ml_models, stats
from . import charts_sim as cs
from . import validation as va
from .animation import make_gif
from .ca_engine import CAParams, DemandPlan, SimulationCanceled, simulate
from .constraints import ConstraintSpec, build_constraints
from .conversion import allowed_mask, apply_bans, bans_from_config, scale_changes
from .drivers import DriverSpec, DriverStack
from .landscape import landscape_metrics
from .legend import Legend
from .mce import suggest_weights, wlc
from .ml_models import MLParams
from .planning import HazardSpec, Zoning, ZoningSpec, evaluate_plan
from .project import ProjectConfig
from .raster_io import choose_dtype_nodata, read_grid, read_raster, write_raster
from .runner import AnalysisResult, Canceled, _np_dtype, new_run_dir
from .scenarios import Scenario, preset, weight_function
from .spatial import zone_raster
from .text import fmt_int, fmt_num, set_lang, tx

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]
BUILT_WORDS = re.compile(r"built|terbangun|permukiman|urban|settlement|impervious|bangunan", re.I)


def guess_built(codes: Sequence[int], names: Sequence[str]) -> Optional[int]:
    for c, n in zip(codes, names):
        if BUILT_WORDS.search(n):
            return int(c)
    return None


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()[:40] or "scenario"


def weights_matrix(cfg: ProjectConfig, driver_names: Sequence[str], codes: Sequence[int]) -> np.ndarray:
    W = np.zeros((len(driver_names), len(codes)))
    for d, nm in enumerate(driver_names):
        row = cfg.weights.get(nm) or {}
        for k, c in enumerate(codes):
            W[d, k] = float(row.get(str(c), row.get(c, 0)) or 0)
    return W


class Workspace:
    """Peta, driver, dan pembatas yang dipakai bersama oleh kalibrasi dan simulasi."""

    def __init__(self, cfg: ProjectConfig, result: AnalysisResult, legend: Legend, progress: ProgressFn, cancel: CancelFn) -> None:
        self.cfg, self.result, self.legend = cfg, result, legend
        self.codes = [int(c) for c in result.codes]
        self.names = list(result.names)
        self.n = len(self.codes)
        self.cancel = cancel
        self.maps: dict[str, np.ndarray] = {}
        for r in result.roles:
            if cancel():
                raise Canceled()
            path = result.harmonized[r]
            if not Path(path).exists():
                raise FileNotFoundError(tx(f"Berkas hasil analisis tidak ditemukan: {path}. Jalankan ulang analisis.",
                                           f"Analysis output not found: {path}. Run the analysis again."))
            self.maps[r] = markov.to_index(read_raster(path).array, self.codes).astype(np.int16)
        self.grid = read_grid(result.harmonized[result.roles[-1]])
        valid = np.ones((self.grid.height, self.grid.width), dtype=bool)
        for m in self.maps.values():
            valid &= m >= 0
        self.valid = valid
        self.cells = np.flatnonzero(valid.ravel())
        self.shape = valid.shape
        self.pixel_area = self.grid.pixel_area_m2()
        self.years = dict(zip(result.roles, result.years))
        self.params = CAParams.from_dict(cfg.ca)
        self.params.check()
        self.built = cfg.built_code if cfg.built_code in self.codes else guess_built(self.codes, self.names)
        self.warnings: list[str] = []
        self.specs = [DriverSpec.from_dict(d) for d in cfg.drivers]
        if cfg.potential not in ("none", "mce", "ml"):
            raise ValueError(tx("Jenis peta potensi tidak dikenal.", "Unknown potential type."))
        self.use_drivers = cfg.potential != "none"
        if self.use_drivers and not self.specs:
            raise ValueError(tx("Belum ada faktor pendorong. Tambahkan di tab Faktor Pendorong, atau pilih 'Tanpa peta potensi' di tab Model.",
                                "No driving factors yet. Add them in the Driving Factors tab, or choose 'No potential map' in the Model tab."))
        self.stack = None
        if self.specs:
            self.stack = DriverStack(self.specs, self.grid, valid, self.codes, progress)
            self.warnings += self.stack.warnings
        self.cons = [ConstraintSpec.from_dict(c) for c in cfg.constraints]
        self.C, self.cons_info = build_constraints(self.cons, self.grid, self.cells, self.codes)
        self.bans = {k for k in bans_from_config(cfg.elasticity) if set(k) <= set(self.codes)}
        self.E = allowed_mask(self.codes, self.bans).astype(float)       # matriks konversi: 0 = dilarang, 1 = boleh

    def flat(self, role: str) -> np.ndarray:
        return self.maps[role].ravel()[self.cells]

    def full(self, flat: np.ndarray, fill=-1, dtype=np.int16) -> np.ndarray:
        out = np.full(self.shape[0] * self.shape[1], fill, dtype=dtype)
        out[self.cells] = flat
        return out.reshape(self.shape)

    def write_lulc(self, path: Path, flat: np.ndarray, label: str) -> str:
        gdal_type, nod = choose_dtype_nodata(self.codes)
        lut = np.array(self.codes, dtype=np.int64)
        arr = self.full(lut[flat], nod, np.int64).astype(_np_dtype(gdal_type))
        return str(write_raster(path, arr, self.grid, nod, gdal_type, self.legend, label))

    def write_codes(self, path: Path, flat: np.ndarray, labels, colors, label: str) -> str:
        """Raster kategori 0..n-1 (255 kosong) dengan legenda."""
        from osgeo import gdal

        from .legend import LandClass
        leg = Legend([LandClass(i, a, b) for i, (a, b) in enumerate(zip(labels, colors))])
        return str(write_raster(path, self.full(flat, 255, np.uint8), self.grid, 255, gdal.GDT_Byte, leg, label))

    def write_float(self, path: Path, flat: np.ndarray, label: str) -> str:
        from osgeo import gdal
        return str(write_raster(path, self.full(flat, -9999, np.float32), self.grid, -9999, gdal.GDT_Float32, None, label))

    def areas_ha(self, flat: np.ndarray) -> np.ndarray:
        return np.bincount(flat, minlength=self.n) * self.pixel_area / stats.M2_PER_HA

    # ----------------------------------------------------------------- potensi
    def potential(self, frm: str, to: str, eligible: Optional[np.ndarray], progress: ProgressFn) -> "Potential":
        return Potential(self, frm, to, eligible, progress)


class Potential:
    """Peta potensi per kelas dari MCE atau ML; None bila tidak dipakai."""

    def __init__(self, ws: Workspace, frm: str, to: str, eligible: Optional[np.ndarray], progress: ProgressFn) -> None:
        self.ws, self.kind = ws, ws.cfg.potential
        self.model = None
        self.report: Optional[dict] = None
        self.diagnostics: Optional[dict] = None
        self.drivers: list[dict] = []
        self._static: Optional[np.ndarray] = None
        if ws.stack is None:
            return
        X = ws.stack.matrix(ws.maps[frm])
        a, b = ws.flat(frm), ws.flat(to)
        ws.stack.memberships(ws.maps[frm], X)          # kunci titik kontrol fuzzy
        self.drivers = ws.stack.describe(X)
        self.diagnostics = association.driver_diagnostics(X, a, b, ws.stack.names, ws.n)
        if self.kind == "mce":
            self.W = weights_matrix(ws.cfg, ws.stack.names, ws.codes)
            if not np.abs(self.W).sum():
                raise ValueError(tx("Tabel bobot MCE masih kosong. Isi bobot, pakai AHP, atau klik 'Sarankan dari data'.",
                                    "The MCE weight table is empty. Enter weights, use AHP, or click 'Suggest from data'."))
        elif self.kind == "ml":
            p = MLParams.from_dict(ws.cfg.ml)
            self.model, rep = ml_models.train(X, a, b, ws.cells, ws.shape, ws.stack.names, p, ws.n, eligible, progress, ws.cancel)
            self.report = rep.to_dict()

    def __call__(self, cur: np.ndarray) -> Optional[np.ndarray]:
        if self.kind == "none" or self.ws.stack is None:
            return None
        if self._static is not None:
            return self._static
        m = self.ws.full(cur)
        X = self.ws.stack.matrix(m)
        if self.kind == "mce":
            out = wlc(self.ws.stack.memberships(m, X), self.W)
        else:
            out = self.model.predict_proba(X, cancel=self.ws.cancel)
            np.maximum(out, 1e-6, out=out)      # sel tetap dapat dipilih bila hanya itu yang tersisa
        if not self.ws.stack.has_dynamic:
            self._static = out
        return out


def suggest_mce_weights(cfg: ProjectConfig, result: AnalysisResult, legend: Legend, progress: Optional[ProgressFn] = None,
                        cancel: CancelFn = lambda: False) -> dict:
    """Bobot awal per kelas dari korelasi faktor dengan pertambahan kelas pada periode terakhir."""
    ws = Workspace(cfg, result, legend, progress or (lambda f, m: None), cancel)
    if ws.stack is None:
        raise ValueError(tx("Tambahkan faktor pendorong lebih dahulu.", "Add driving factors first."))
    a, b = result.roles[-2], result.roles[-1]
    M = ws.stack.memberships(ws.maps[a])
    W = suggest_weights(M, ws.flat(a), ws.flat(b), ws.n)
    return {nm: {str(c): round(float(W[d, k]), 3) for k, c in enumerate(ws.codes)} for d, nm in enumerate(ws.stack.names)}


# --------------------------------------------------------------------- kalibrasi
def _historical(ws: Workspace, cm: np.ndarray) -> np.ndarray:
    """Matriks transisi periode latih dengan larangan dari matriks konversi."""
    return apply_bans(markov.transition_matrix(cm), ws.codes, ws.bans)


def _calibration_setup(ws: Workspace) -> dict:
    """Pilih rancangan validasi: temporal (ada T0) atau hold-out blok spasial (hanya T1/T2)."""
    roles = ws.result.roles
    if "T0" in roles:
        frm, to, act = "T0", "T1", "T2"
        cm = markov.cross_tab(ws.flat(frm), ws.flat(to), ws.n)
        return {"design": "temporal", "train": (frm, to), "start": to, "actual": act,
                "P": _historical(ws, cm), "interval": ws.years[to] - ws.years[frm], "eligible": None, "test": None}
    a, b = roles[-2], roles[-1]
    block = ml_models.spatial_blocks(ws.cells, ws.shape, 8)
    ids = np.unique(block)
    rng = np.random.default_rng(ws.params.seed)
    test_ids = rng.permutation(ids)[:max(1, round(0.3 * ids.size))]
    test = np.isin(block, test_ids)
    cm = markov.cross_tab(ws.flat(a), ws.flat(b), ws.n)
    return {"design": "holdout", "train": (a, b), "start": a, "actual": b, "P": _historical(ws, cm),
            "interval": ws.years[b] - ws.years[a], "eligible": ~test, "test": test}


def design_note(design: str) -> str:
    if design == "temporal":
        return tx("Validasi temporal: model dilatih pada T0-T1, lalu memprediksi T2 dan dibandingkan dengan peta T2 aktual.",
                  "Temporal validation: the model is trained on T0-T1, then predicts T2, which is compared with the actual T2 map.")
    return tx("Validasi terbatas: hanya ada dua peta. Model dilatih pada 70% blok wilayah dan dinilai pada 30% blok yang tidak dipakai melatih; kuantitas perubahan diambil dari data, sehingga yang diuji adalah lokasinya. Tambahkan peta T0 untuk validasi temporal penuh.",
              "Limited validation: only two maps are available. The model is trained on 70% of the spatial blocks and assessed on the 30% held out; the quantity of change is taken from the data, so only its location is tested. Add a T0 map for full temporal validation.")


def _simulate_calibration(ws: Workspace, s: dict, pot: Potential, params: CAParams) -> np.ndarray:
    y0, y1 = ws.years[s["start"]], ws.years[s["actual"]]
    years = markov.build_time_steps(y0, y1, ws.cfg.step_years or (y1 - y0))
    cur = None
    for cur, rep in simulate(ws.flat(s["start"]), ws.cells, ws.shape, s["P"], s["interval"], y0, years, params, ws.E,
                             DemandPlan(), pot if pot.kind != "none" else None, ws.C, None, ws.cancel):
        for w in rep.warnings:
            if w not in ws.warnings:
                ws.warnings.append(w)
    return cur


def _score(ws: Workspace, s: dict, sim: np.ndarray) -> dict:
    ref, act = ws.flat(s["start"]), ws.flat(s["actual"])
    m = s["test"] if s["test"] is not None else slice(None)
    return va.evaluate(ref[m], act[m], sim[m], ws.names, ws.pixel_area)


def run_calibration(cfg: ProjectConfig, result: AnalysisResult, legend: Legend, progress: Optional[ProgressFn] = None,
                    is_canceled: Optional[CancelFn] = None, logo_path: Optional[str] = None,
                    grid: Optional[dict] = None) -> dict:
    """Kalibrasi dan validasi. ``grid`` opsional: {"window": [...], "neighbourhood_weight": [...]}."""
    set_lang(cfg.lang)
    say = progress or (lambda p, m: None)
    cancel = is_canceled or (lambda: False)
    log: list[str] = []

    def note(p, m):
        log.append(m)
        say(p, m)

    try:
        note(2, tx("Menyiapkan data kalibrasi", "Preparing calibration data"))
        ws = Workspace(cfg, result, legend, lambda f, m: note(3 + 12 * f, m), cancel)
        s = _calibration_setup(ws)
        a, b = s["train"]
        pot = ws.potential(a, b, s["eligible"], lambda f, m: note(15 + 40 * f, m))
        trials = []
        params = ws.params
        if grid:
            combos = [(w, q) for w in grid.get("window", [params.window]) for q in grid.get("neighbourhood_weight", [params.neighbourhood_weight])]
            best = None
            for i, (w, q) in enumerate(combos):
                note(55 + 20 * i / len(combos), tx(f"Pencarian parameter {i + 1}/{len(combos)}: filter {w}x{w}, bobot {q:g}",
                                                   f"Parameter search {i + 1}/{len(combos)}: filter {w}x{w}, weight {q:g}"))
                p = CAParams.from_dict({**params.to_dict(), "window": int(w), "neighbourhood_weight": float(q)})
                m = _score(ws, s, _simulate_calibration(ws, s, pot, p))
                trials.append({"window": int(w), "neighbourhood_weight": float(q), "fom": m["fom"], "ad": m["ad"], "qd": m["qd"], "kappa": m["kappa"], "oa": m["oa"]})
                if best is None or m["fom"] > best[0]:
                    best = (m["fom"], p)
            params = best[1]
        note(76, tx("Menyimulasikan tahun validasi", "Simulating the validation year"))
        sim = _simulate_calibration(ws, s, pot, params)
        note(82, tx("Menghitung statistik validasi", "Computing validation statistics"))
        metrics = _score(ws, s, sim)
        ref, act = ws.flat(s["start"]), ws.flat(s["actual"])
        test_mask = None if s["test"] is None else ws.full(s["test"], False, bool)
        metrics["fuzzy"] = va.fuzzy_similarity(ws.maps[s["start"]], ws.maps[s["actual"]], ws.full(sim), ws.n, mask=test_mask)
        # skor lokasi untuk AUC: potensi yang dipakai alokasi, P x ketetanggaan
        from .ca_engine import CAEngine
        eng = CAEngine(ws.shape, ws.cells, ws.n, params, ws.E, ws.C)
        P0 = pot(ref)
        score = np.empty((ref.size, ws.n), dtype=np.float32)
        for k in range(ws.n):
            score[:, k] = eng.omega(ref, k) * (P0[:, k] if P0 is not None else 1)
        m = s["test"] if s["test"] is not None else slice(None)
        roc = va.gain_auc(ref[m], act[m], score[m], ws.names)
        ev = np.array([r["events"] for r in roc], float)
        metrics["auc"] = float((np.array([r["auc"] for r in roc]) * ev).sum() / ev.sum()) if roc else float("nan")
        metrics["auc_by_class"] = [{k: r[k] for k in ("class", "auc", "events")} for r in roc]
        if pot.report:
            metrics["cv_auc"] = float(np.nanmean([c["auc"] for c in pot.report["cv"]])) if pot.report["cv"] else None
            metrics["mcfadden"] = float(np.nanmean([c["mcfadden"] for c in pot.report["cv"]])) if pot.report["cv"] else None
        passed, judged = va.judge(metrics, cfg.thresholds)
        if cancel():
            raise Canceled()

        # ------------------------------------------------------------ keluaran
        run_dir = new_run_dir(cfg.output_dir, "calibration")
        md, cd, td = run_dir / "maps", run_dir / "charts", run_dir / "tables"
        y0, y1 = ws.years[s["start"]], ws.years[s["actual"]]
        note(86, tx("Menulis peta dan grafik validasi", "Writing validation maps and charts"))
        maps = {"simulated": ws.write_lulc(md / f"lulc_{y1}_simulated.tif", sim, f"LULC {y1} simulated"),
                "hits": ws.write_codes(md / f"hits_misses_{y1}.tif", va.hit_map(ref, act, sim), cs.hit_labels(), cs.HIT_COLORS, "Hits and misses")}
        g = ws.grid
        sub = design_note(s["design"]).split(".")[0] + "."
        mk = dict(projected=g.is_projected, unit_to_m=g.linear_unit_to_m, lang=cfg.lang, logo_path=logo_path)
        ch = [cs.plot_gate(judged, metrics, cd / "01_calibration_gate.png", tx(f"Hasil Kalibrasi {y0}-{y1}", f"Calibration Result {y0}-{y1}"), sub),
              cs.plot_code_map(ws.full(va.hit_map(ref, act, sim)), cs.hit_labels(), cs.HIT_COLORS, g.extent, cd / "02_hits_misses.png",
                               tx("Peta Ketepatan Perubahan", "Change Accuracy Map"),
                               f"FoM {metrics['fom']:.1%}  |  hits {fmt_int(metrics['hits'])}  misses {fmt_int(metrics['misses'])}  false alarms {fmt_int(metrics['false_alarms'])}", **mk),
              charts.plot_lulc_map(ws.maps[s["actual"]], legend, g.extent, cd / f"03_actual_{y1}.png", tx(f"Peta Aktual {y1}", f"Actual Map {y1}"), g.crs_label, g.is_projected, g.linear_unit_to_m, cfg.lang, logo_path=logo_path),
              charts.plot_lulc_map(ws.full(sim), legend, g.extent, cd / f"04_simulated_{y1}.png", tx(f"Peta Simulasi {y1}", f"Simulated Map {y1}"), g.crs_label, g.is_projected, g.linear_unit_to_m, cfg.lang, logo_path=logo_path),
              cs.plot_confusion(np.array(metrics["confusion"]), legend, cd / "05_confusion_matrix.png", tx("Matriks Konfusi", "Confusion Matrix"), f"OA {metrics['oa']:.1%}  Kappa {metrics['kappa']:.3f}"),
              cs.plot_actual_vs_sim(metrics["area_actual_ha"], metrics["area_sim_ha"], legend, cd / "06_area_actual_simulated.png",
                                    tx("Luas Aktual dan Simulasi", "Actual and Simulated Area"), f"R² {metrics['area']['r2']:.4f}  RMSE {fmt_num(metrics['area']['rmse_ha'], 1)} ha"),
              cs.plot_fuzzy(metrics["fuzzy"], cd / "07_fuzzy_similarity.png", tx("Kesamaan Fuzzy Multi-jendela", "Multi-window Fuzzy Similarity"), tx("Dihitung pada sel yang berubah", "Computed on changed cells"))]
        if roc:
            ch.append(cs.plot_roc(roc, legend, cd / "08_roc.png", tx("Kurva ROC Pertambahan Kelas", "ROC Curves of Class Gain"), tx("Potensi alokasi terhadap pertambahan aktual", "Allocation potential against observed gain")))
        if pot.diagnostics:
            ch.append(cs.plot_association(pot.diagnostics["rows"], cd / "09_driver_association.png", tx("Hubungan Faktor Pendorong", "Driving Factor Association"),
                                          tx("V > 0,10 berpengaruh; V < 0,05 lemah; VIF > 10 kolinear", "V > 0.10 influential; V < 0.05 weak; VIF > 10 collinear")))
        if pot.report and pot.report["importance"]:
            ch.append(cs.plot_importance(pot.report["importance"], cd / "10_factor_importance.png", tx("Kepentingan Faktor Pendorong", "Driving Factor Importance"),
                                         f"{ml_models.algorithm_label(pot.report['algorithm'])}, permutation importance"))
        tabs = _calibration_tables(td, ws, metrics, judged, trials, pot, legend)
        out = {
            "kind": "calibration", "run_dir": str(run_dir), "design": s["design"], "design_note": design_note(s["design"]),
            "train_years": [ws.years[a], ws.years[b]], "from_year": y0, "to_year": y1, "passed": bool(passed), "judged": judged,
            "metrics": metrics, "params": params.to_dict(), "potential": cfg.potential, "ml": pot.report, "drivers": pot.drivers,
            "diagnostics": pot.diagnostics, "trials": trials, "interpretation": va.interpretation(metrics), "warnings": ws.warnings,
            "constraints": ws.cons_info, "maps": maps, "charts": [str(c) for c in ch], "tables": tabs, "class_names": ws.names,
            "test_share": None if s["test"] is None else float(np.mean(s["test"])),
        }
        _finish(run_dir, out, cfg, legend, log)
        note(100, tx("Kalibrasi selesai", "Calibration finished"))
        return out
    except SimulationCanceled:
        raise Canceled() from None


def _calibration_tables(td: Path, ws: Workspace, m: dict, judged, trials, pot, legend) -> list[str]:
    t: list = []
    val = tx("nilai", "value")
    rows = [[r["label"], r["value"], r["threshold"], "" if r["ok"] is None else (tx("ya", "yes") if r["ok"] else tx("tidak", "no"))] for r in judged]
    rows += [["Quantity Disagreement", m["qd"], "", ""], ["Allocation Disagreement", m["ad"], "", ""], ["Kno", m["kno"], "", ""],
             ["Klocation", m["klocation"], "", ""], ["Khistogram", m["khisto"], "", ""],
             [tx("PA perubahan", "PA of change"), m["pa_change"], "", ""], [tx("UA perubahan", "UA of change"), m["ua_change"], "", ""],
             [tx("Perubahan aktual (proporsi)", "Observed change (share)"), m["observed_change"], "", ""],
             [tx("Perubahan simulasi (proporsi)", "Simulated change (share)"), m["simulated_change"], "", ""],
             ["Hits", m["hits"], "", ""], ["Misses", m["misses"], "", ""], ["False alarms", m["false_alarms"], "", ""], ["Wrong hits", m["wrong_hits"], "", ""],
             [tx("R² luas per kelas (garis 1:1)", "R² of class area (1:1 line)"), m["area"]["r2"], "", ""], ["RMSE (ha)", m["area"]["rmse_ha"], "", ""],
             ["MAPE (%)", m["area"]["mape"], "", ""], [tx("OA model tanpa perubahan", "OA of the no-change model"), m["null_oa"], "", ""],
             [tx("Kappa model tanpa perubahan", "Kappa of the no-change model"), m["null_kappa"], "", ""]]
    rows += [[f"Fuzzy similarity {f['window']}x{f['window']}", f["similarity"], "", ""] for f in m["fuzzy"]]
    if m.get("mcfadden") is not None:
        rows += [["McFadden pseudo-R² (CV)", m["mcfadden"], "", ""], ["AUC (CV)", m.get("cv_auc"), "", ""]]
    t += stats.write_table(td / "validation_metrics", [tx("metrik", "metric"), val, tx("ambang", "threshold"), tx("memenuhi", "meets")], rows, "Validation")
    cm = np.array(m["confusion"])
    t += stats.write_table(td / "confusion_matrix", [tx("simulasi \\ aktual", "simulated \\ actual")] + legend.names + ["Total", "UA"],
                           [[nm] + cm[i].tolist() + [int(cm[i].sum()), m["ua"][i]] for i, nm in enumerate(legend.names)]
                           + [["Total"] + cm.sum(0).tolist() + [int(cm.sum()), ""], ["PA"] + m["pa"] + ["", m["oa"]]], "Confusion")
    if m["auc_by_class"]:
        t += stats.write_table(td / "auc_by_class", [tx("kelas", "class"), "AUC", tx("sel bertambah", "gain cells")], [[r["class"], r["auc"], r["events"]] for r in m["auc_by_class"]], "AUC")
    if pot.diagnostics:
        t += stats.write_table(td / "driver_association", [tx("faktor", "factor"), "Cramer V (LULC)", "Cramer V (" + tx("perubahan", "change") + ")", "VIF"],
                               [[r["name"], r["v_landcover"], r["v_change"], r["vif"]] for r in pot.diagnostics["rows"]], "Association")
    if pot.report:
        t += stats.write_table(td / "ml_cross_validation", ["fold", "n", tx("akurasi", "accuracy"), "AUC", "McFadden"],
                               [[c["fold"], c["n"], c["accuracy"], c["auc"], c["mcfadden"]] for c in pot.report["cv"]], "CV")
        t += stats.write_table(td / "factor_importance", [tx("faktor", "factor"), tx("rerata", "mean"), "std"], [[r["name"], r["mean"], r["std"]] for r in pot.report["importance"]], "Importance")
    if trials:
        t += stats.write_table(td / "parameter_search", ["filter", "w", "FoM", "AD", "QD", "Kappa", "OA"],
                               [[f"{r['window']}x{r['window']}", r["neighbourhood_weight"], r["fom"], r["ad"], r["qd"], r["kappa"], r["oa"]] for r in trials], "Search")
    return [str(x) for x in t]


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _finish(run_dir: Path, out: dict, cfg: ProjectConfig, legend: Legend, log: list[str]) -> None:
    legend.save_json(run_dir / "legend.json")
    (run_dir / "run_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(_json_safe(out), indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "run.log").write_text("\n".join(log + [tx("PERINGATAN: ", "WARNING: ") + w for w in out.get("warnings", [])]), encoding="utf-8")


def load_summary(run_dir: str | Path) -> dict:
    return json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------- simulasi
def run_simulation(cfg: ProjectConfig, result: AnalysisResult, legend: Legend, progress: Optional[ProgressFn] = None,
                   is_canceled: Optional[CancelFn] = None, logo_path: Optional[str] = None) -> dict:
    """Simulasikan setiap skenario dari tahun peta terakhir ke tahun target."""
    set_lang(cfg.lang)
    say = progress or (lambda p, m: None)
    cancel = is_canceled or (lambda: False)
    log: list[str] = []

    def note(p, m):
        log.append(m)
        say(p, m)

    try:
        scs = [Scenario.from_dict(d) for d in cfg.scenarios if d.get("run", True)] or [preset("bau")]
        if len({slug(x.name) for x in scs}) != len(scs):
            raise ValueError(tx("Nama skenario tidak boleh sama.", "Scenario names must be unique."))
        note(1, tx("Menyiapkan data simulasi", "Preparing simulation data"))
        ws = Workspace(cfg, result, legend, lambda f, m: note(2 + 6 * f, m), cancel)
        a, b = result.roles[-2], result.roles[-1]
        y0, y1 = ws.years[b], int(cfg.target_year or ws.years[b] + (ws.years[b] - ws.years[a]))
        if y1 <= y0:
            raise ValueError(tx("Tahun target harus setelah peta terakhir.", "The target year must be after the latest map."))
        P_hist = np.array(result.main_period()["P"])
        P = apply_bans(P_hist, ws.codes, ws.bans)
        interval = y0 - ws.years[a]
        years = markov.build_time_steps(y0, y1, cfg.step_years)
        pot = ws.potential(a, b, None, lambda f, m: note(8 + 14 * f, m))
        pf = pot if pot.kind != "none" else None
        start = ws.flat(b)
        run_dir = new_run_dir(cfg.output_dir, f"simulation_{y1}")
        md, cd, td = run_dir / "maps", run_dir / "charts", run_dir / "tables"
        zoning = None
        zs = ZoningSpec.from_dict(cfg.zoning)
        if zs.ready:
            zoning = Zoning(zs, ws.grid, ws.cells, ws.codes)
        elif any(x.rtrw_bonus or x.rtrw_strict for x in scs):
            ws.warnings.append(tx("Skenario memakai RTRW, tetapi peta RTRW atau tabel padanannya belum diisi, sehingga pengaruhnya diabaikan.",
                                  "A scenario uses the spatial plan, but its map or matching table is empty, so that effect was ignored."))
        hazard = None
        hs = HazardSpec.from_dict(cfg.hazard)
        if hs.path:
            z, vals = zone_raster(hs.path, hs.field or None, ws.grid)
            z = z.ravel()[ws.cells]
            hazard = z >= 0 if not hs.classes else np.isin(z, [i for i, v in enumerate(vals) if v in {str(c) for c in hs.classes}])
        g = ws.grid
        mk = dict(projected=g.is_projected, unit_to_m=g.linear_unit_to_m, lang=cfg.lang, logo_path=logo_path)
        k_built = ws.codes.index(ws.built) if ws.built in ws.codes else None
        u = g.linear_unit_to_m
        lm0 = landscape_metrics(ws.maps[b], ws.n, g.pixel_width * u, g.pixel_height * u, ws.names)
        ch: list[Path] = []
        tabs: list = []
        out_sc: list[dict] = []
        frames_hist = _frames(ws, run_dir, [(ws.years[r], ws.flat(r)) for r in result.roles], "hist", legend, cfg.lang)
        mc = cfg.monte_carlo or {}
        n_mc = int(mc.get("runs") or 0)
        span = 66.0 / len(scs)
        for si, sc in enumerate(scs):
            sg = slug(sc.name)
            p0 = 22 + si * span
            note(p0, tx(f"Skenario {sc.name}", f"Scenario {sc.name}"))
            plan = sc.demand_plan(ws.codes, ws.pixel_area)
            Ps, E = scale_changes(P, sc.elasticity_scale), ws.E if sc.elasticity_scale > 0 else np.eye(ws.n)
            C = ws.C if sc.protect_constraints else None
            W = weight_function(sc, g, ws.cells, ws.codes, zoning.allowed() if zoning is not None else None)
            maps, areas, lms, warns, shortfall, sims = {}, [], [], [], [], []
            total = len(years) * (1 + n_mc)
            for j, (cur, rep) in enumerate(simulate(start, ws.cells, ws.shape, Ps, interval, y0, years, ws.params, E, plan, pf, C, W, cancel)):
                note(p0 + span * 0.85 * (j + 1) / total, tx(f"{sc.name}: {rep.year}", f"{sc.name}: {rep.year}"))
                maps[rep.year] = ws.write_lulc(md / f"{sg}_lulc_{rep.year}.tif", cur, f"LULC {rep.year} {sc.name}")
                areas.append(ws.areas_ha(cur))
                lms.append(landscape_metrics(ws.full(cur), ws.n, g.pixel_width * u, g.pixel_height * u, ws.names))
                warns += [w for w in rep.warnings if w not in warns]
                shortfall.append(rep.shortfall.tolist())
                sims.append((rep.year, cur.copy()))
            end = sims[-1][1]
            res = {"name": sc.name, "slug": sg, "scenario": sc.to_dict(), "neutral": sc.is_neutral, "years": years, "maps": {str(k): v for k, v in maps.items()},
                   "areas_ha": np.array(areas).tolist(), "landscape": lms, "warnings": warns, "shortfall_cells": shortfall}
            cm = markov.cross_tab(start, end, ws.n) * ws.pixel_area / stats.M2_PER_HA
            res["transition_ha"] = cm.tolist()
            for y, m in (sims if len(sims) <= 4 else [sims[0], sims[len(sims) // 2], sims[-1]]):
                ch.append(charts.plot_lulc_map(ws.full(m), legend, g.extent, cd / f"20_{sg}_map_{y}.png", tx(f"Prediksi {y}: {sc.name}", f"Prediction {y}: {sc.name}"),
                                               g.crs_label, g.is_projected, g.linear_unit_to_m, cfg.lang, logo_path=logo_path))
            ch.append(charts.plot_gain_loss(cm.sum(0) - np.diag(cm), cm.sum(1) - np.diag(cm), legend, cd / f"21_{sg}_gain_loss.png",
                                            tx(f"Perubahan {y0}-{y1}: {sc.name}", f"Change {y0}-{y1}: {sc.name}"), "", cfg.lang))
            fr = frames_hist + _frames(ws, run_dir, sims, sg, legend, cfg.lang, sc.name)
            res["gif"] = make_gif(fr, str(run_dir / f"{sg}_animation.gif"), colors=legend.colors)
            # ketidakpastian Monte Carlo
            if n_mc > 1:
                res["monte_carlo"] = _monte_carlo(ws, start, Ps, interval, y0, years, E, plan, pf, C, W, end, k_built, n_mc,
                                                  float(mc.get("alpha") or 0.5), md, cd, sg, sc.name,
                                                  lambda i: note(p0 + span * 0.85 * len(years) * (1 + i) / total, tx(f"{sc.name}: Monte Carlo {i}/{n_mc}", f"{sc.name}: Monte Carlo {i}/{n_mc}")), cancel, ch)
            # RTRW dan KRB
            if zoning is not None or hazard is not None:
                ev = evaluate_plan(zoning, hazard, start, end, k_built, ws.names, ws.pixel_area)
                code = ev.pop("code")
                lab = [tx("Tidak dinilai", "Not rated"), tx("Sesuai peruntukan", "Conforms to plan"), tx("Penyimpangan", "Deviation"), tx("Terbangun baru di zona rawan", "New built-up in hazard zone")]
                col = ["#E6EBF0", "#2E9F5B", "#F28E2B", "#C62828"]
                ev["map"] = ws.write_codes(md / f"{sg}_plan_conformity_{y1}.tif", code, lab, col, "Plan conformity")
                ch.append(cs.plot_code_map(ws.full(code), lab, col, g.extent, cd / f"22_{sg}_plan_map.png", tx(f"Kesesuaian Ruang {y1}: {sc.name}", f"Plan Conformity {y1}: {sc.name}"), "", **mk))
                if ev["zones"]:
                    ch.append(cs.plot_conformity(ev["zones"], cd / f"23_{sg}_conformity.png", tx(f"Kesesuaian per Zona RTRW: {sc.name}", f"Conformity by Plan Zone: {sc.name}"), f"{y0}-{y1}"))
                    tabs += stats.write_table(td / f"{sg}_plan_conformity", [tx("zona", "zone"), tx("lindung", "protected"), tx("luas (ha)", "area (ha)"), tx("sesuai awal (%)", "conform start (%)"),
                                                                             tx("sesuai akhir (%)", "conform end (%)"), tx("penyimpangan (ha)", "deviation (ha)"), tx("penyimpangan baru (ha)", "new deviation (ha)")],
                                              [[z["zone"], tx("ya", "yes") if z["protected"] else "", z["area_ha"], 100 * z["conform_start"], 100 * z["conform_end"], z["deviation_ha"], z["new_deviation_ha"]] for z in ev["zones"]], "RTRW")
                res["planning"] = ev
            hist = np.array(result.areas_ha)
            head = [tx("kode", "code"), tx("kelas", "class")] + [str(y) for y in result.years] + [f"{y}*" for y in years]
            A = np.array(areas)
            tabs += stats.write_table(td / f"{sg}_area_by_year", head, [[c, nm] + list(hist[:, i]) + list(A[:, i]) for i, (c, nm) in enumerate(zip(ws.codes, ws.names))]
                                      + [["", "TOTAL"] + list(hist.sum(1)) + list(A.sum(1))], sc.name[:28])
            tabs += stats.write_table(td / f"{sg}_transition_{y0}_{y1}", [f"{y0} \\ {y1} (ha)"] + legend.names, [[nm] + cm[i].tolist() for i, nm in enumerate(legend.names)], "Transition")
            out_sc.append(res)

        # -------------------------------------------------------- perbandingan
        note(89, tx("Membandingkan skenario", "Comparing scenarios"))
        series = [{"name": r["name"], "years": r["years"], "areas": r["areas_ha"]} for r in out_sc]
        hist = np.array(result.areas_ha)
        ch.insert(0, cs.plot_class_trajectories(result.years, hist, series, legend, cd / "10_area_development.png", tx("Perkembangan Luas per Kelas", "Area Development by Class"),
                                                tx("Luas (ha): historis dan simulasi", "Area (ha): historical and simulated")))
        ch.insert(1, cs.plot_scenario_change(series, hist[-1], legend, cd / "11_net_change.png", tx(f"Perubahan Luas {y0}-{y1}", f"Area Change {y0}-{y1}")))
        ch.insert(2, cs.plot_landscape([{"name": r["name"], "years": [y0] + r["years"], "metrics": [lm0] + r["landscape"]} for r in out_sc], cd / "12_landscape_metrics.png",
                                       tx("Metrik Lanskap", "Landscape Metrics"), tx("Patch Density, Edge Density, Shannon Diversity", "Patch Density, Edge Density, Shannon Diversity")))
        tabs += stats.write_table(td / "scenario_comparison", [tx("skenario", "scenario")] + [f"{n} (ha)" for n in legend.names] + ["PD", "ED", "SHDI"],
                                  [[f"{y0}"] + list(hist[-1]) + [lm0["pd"], lm0["ed"], lm0["shdi"]]]
                                  + [[r["name"]] + r["areas_ha"][-1] + [r["landscape"][-1][k] for k in ("pd", "ed", "shdi")] for r in out_sc], "Scenarios")
        tabs += stats.write_table(td / "conversion_matrix", [tx("dari \\ ke", "from \\ to")] + legend.names, [[nm] + [int(v) for v in ws.E[i]] for i, nm in enumerate(ws.names)], "Conversion")
        tabs += stats.write_table(td / "transition_matrix_used", [tx("dari \\ ke", "from \\ to")] + legend.names, [[nm] + [float(v) for v in P[i]] for i, nm in enumerate(ws.names)], "Transition used")
        standalone = None
        if cfg.standalone_ml:
            note(92, tx("Mode B: ML mandiri (pembanding)", "Mode B: standalone ML (comparison)"))
            standalone = _standalone(ws, a, b, y0, y1, interval, P, md, cd, td, legend, mk, ch, tabs, cancel)
        out = {"kind": "simulation", "run_dir": str(run_dir), "from_year": y0, "target_year": y1, "years": years, "history_years": result.years,
               "history_areas_ha": result.areas_ha, "class_names": ws.names, "codes": ws.codes, "built_class": ws.names[k_built] if k_built is not None else None,
               "params": ws.params.to_dict(), "potential": cfg.potential, "ml": pot.report, "drivers": pot.drivers, "constraints": ws.cons_info,
               "conversion": {"period": [ws.years[a], y0], "P": P.tolist(), "E": ws.E.astype(int).tolist()}, "scenarios": out_sc, "landscape_base": lm0, "standalone": standalone, "calibration": cfg.calibration, "warnings": ws.warnings,
               "zoning_source": zs.source, "analysis_dir": result.run_dir, "charts": [str(c) for c in ch], "tables": [str(t) for t in tabs]}
        _finish(run_dir, out, cfg, legend, log)
        note(100, tx("Simulasi selesai", "Simulation finished"))
        return out
    except SimulationCanceled:
        raise Canceled() from None


def _frames(ws: Workspace, run_dir: Path, items, tag: str, legend: Legend, lang: str, sub: str = "") -> list[str]:
    g = ws.grid
    out = []
    for y, flat in items:
        p = run_dir / "frames" / f"{tag}_{y}.png"
        charts.plot_lulc_map(ws.full(flat), legend, g.extent, p, str(y), sub or tx("Peta input", "Input map"), g.is_projected, g.linear_unit_to_m, lang, max_pixels=1000, dpi=110)
        out.append(str(p))
    return out


def _monte_carlo(ws, start, P, interval, y0, years, E, plan, pf, C, W, end, k_built, n, alpha, md, cd, sg, name, tick, cancel, ch) -> dict:
    """Ulangi simulasi dengan gangguan acak; hitung proporsi ulangan yang sepakat dengan peta utama."""
    agree = np.zeros(end.size, dtype=np.float32)
    built = np.zeros(end.size, dtype=np.float32) if k_built is not None else None
    for i in range(n):
        tick(i + 1)
        p = CAParams.from_dict({**ws.params.to_dict(), "alpha": alpha, "seed": ws.params.seed + 1000 + i})
        cur = None
        for cur, _ in simulate(start, ws.cells, ws.shape, P, interval, y0, years, p, E, plan, pf, C, W, cancel):
            pass
        agree += cur == end
        if built is not None:
            built += cur == k_built
    agree /= n
    changed = end != start
    out = {"runs": n, "alpha": alpha, "mean_agreement": float(agree.mean()), "mean_agreement_changed": float(agree[changed].mean()) if changed.any() else None,
           "agreement_map": ws.write_float(md / f"{sg}_agreement.tif", agree, "Share of runs agreeing with the main map")}
    ch.append(cs.plot_value_map(ws.full(agree, np.nan, np.float32), ws.grid.extent, cd / f"24_{sg}_agreement.png", tx(f"Kesepakatan Monte Carlo: {name}", f"Monte Carlo Agreement: {name}"),
                                tx(f"Proporsi dari {n} ulangan yang sama dengan peta utama", f"Share of {n} runs equal to the main map"), label=tx("proporsi", "share")))
    if built is not None:
        built /= n
        out["built_probability_map"] = ws.write_float(md / f"{sg}_built_probability.tif", built, "Built-up probability")
        ch.append(cs.plot_value_map(ws.full(built, np.nan, np.float32), ws.grid.extent, cd / f"25_{sg}_built_probability.png", tx(f"Peluang Terbangun {years[-1]}: {name}", f"Built-up Probability {years[-1]}: {name}"),
                                    tx(f"Proporsi dari {n} ulangan", f"Share of {n} runs"), label=tx("peluang", "probability")))
    return out


def _standalone(ws: Workspace, a, b, y0, y1, interval, P, md, cd, td, legend, mk, ch, tabs, cancel) -> dict:
    """Mode B: ML memprediksi kelas berikutnya dari kelas kini + driver, diulang per interval latih.

    Dipakai sebagai pembanding. Kuantitas tidak dikendalikan Markov, dan argmax cenderung
    mempertahankan kelas mayoritas, sehingga perubahannya sering terlalu kecil.
    """
    p = MLParams.from_dict(ws.cfg.ml)
    names = (ws.stack.names if ws.stack else []) + [f"= {n}" for n in ws.names]

    def feats(cur):
        one = np.eye(ws.n, dtype=np.float32)[cur]
        near = np.stack([_share(ws, cur, k) for k in range(ws.n)], 1)
        base = [ws.stack.matrix(ws.full(cur))] if ws.stack else []
        return np.concatenate(base + [one, near], 1)
    names += [f"~ {n}" for n in ws.names]
    X, fa, fb = feats(ws.flat(a)), ws.flat(a), ws.flat(b)
    p.target = "occurrence"
    model, rep = ml_models.train(X, fa, fb, ws.cells, ws.shape, names, p, ws.n, None, None, cancel)
    cur, y, out_y, areas, maps = ws.flat(b), y0, [], [], {}
    while y + interval <= y1:
        pr = model.predict_proba(feats(cur), cancel=cancel)
        new = pr.argmax(1).astype(np.int16)
        if ws.C is not None:
            stay = ws.C[np.arange(cur.size), new] <= 0
            new[stay] = cur[stay]
        cur, y = new, y + interval
        out_y.append(int(y))
        areas.append(ws.areas_ha(cur).tolist())
        maps[str(y)] = ws.write_lulc(md / f"standalone_ml_lulc_{y}.tif", cur, f"LULC {y} standalone ML")
    if not out_y:
        ws.warnings.append(tx("Mode B dilewati: tahun target lebih dekat daripada satu interval latih.", "Mode B was skipped: the target year is closer than one training interval."))
        return {"skipped": True}
    mk_area = markov.project_areas(ws.areas_ha(ws.flat(b)), P, y0, interval, out_y).areas
    ch.append(charts.plot_lulc_map(ws.full(cur), legend, ws.grid.extent, cd / f"30_standalone_ml_{y}.png", tx(f"Prediksi {y}: ML mandiri", f"Prediction {y}: standalone ML"),
                                   tx("Pembanding (Mode B), kuantitas tidak dikendalikan Markov", "Comparison only (Mode B), quantity not controlled by Markov"), ws.grid.is_projected, ws.grid.linear_unit_to_m, ws.cfg.lang, logo_path=mk["logo_path"]))
    tabs += stats.write_table(td / "standalone_ml_area", [tx("kelas", "class")] + [f"ML {v} (ha)" for v in out_y] + [f"Markov {v} (ha)" for v in out_y],
                              [[nm] + [r[i] for r in areas] + [float(r[i]) for r in mk_area] for i, nm in enumerate(ws.names)], "Mode B")
    acc = float(np.mean([c["accuracy"] for c in rep.cv])) if rep.cv else None
    return {"skipped": False, "years": out_y, "areas_ha": areas, "markov_areas_ha": np.asarray(mk_area).tolist(), "maps": maps, "algorithm": p.algorithm, "engine": rep.engine,
            "cv_accuracy": acc, "persistence_accuracy": float((fa == fb).mean())}


def _share(ws: Workspace, cur: np.ndarray, k: int) -> np.ndarray:
    from .spatial import neighbourhood_share
    return neighbourhood_share(ws.full(cur) == k, ws.params.window, ws.params.shape).ravel()[ws.cells]


def driver_association(cfg: ProjectConfig, result: AnalysisResult, legend: Legend, progress: Optional[ProgressFn] = None,
                       is_canceled: CancelFn = lambda: False) -> dict:
    """Cramer's V dan VIF faktor pendorong pada periode terakhir."""
    set_lang(cfg.lang)
    say = progress or (lambda p, m: None)
    ws = Workspace(cfg, result, legend, lambda f, m: say(5 + 60 * f, m), is_canceled)
    if ws.stack is None:
        raise ValueError(tx("Tambahkan faktor pendorong lebih dahulu.", "Add driving factors first."))
    a, b = result.roles[-2], result.roles[-1]
    say(70, tx("Menghitung Cramér's V dan VIF", "Computing Cramér's V and VIF"))
    d = association.driver_diagnostics(ws.stack.matrix(ws.maps[a]), ws.flat(a), ws.flat(b), ws.stack.names, ws.n)
    d["warnings"] = ws.warnings
    return d
