"""Penyusun laporan empat bagian (A data, B metode, C hasil, D kesimpulan) ke DOCX dan Markdown.

Isi dibangun dari ringkasan JSON hasil analisis, kalibrasi, dan simulasi. Angka selalu berasal dari
plugin. Narasi AI bersifat opsional dan disisipkan dengan label serta hasil pemeriksaan angkanya.
"""
from __future__ import annotations

import datetime as _dt
import re
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from . import charts_sim as cs
from .conversion import bans_from_config
from .drivers import kind_label
from .fuzzy import function_label
from .ml_models import algorithm_label
from .project import ProjectConfig
from .references import Citer, data_refs
from .text import fmt_int, fmt_num, set_lang, tx
from .validation import THRESHOLDS

CREDIT = "Design by Irland Fardani @2026"
APP = "GDRC Landuse/Landcover Prediction"


def docx_error() -> str:
    try:
        import docx  # noqa: F401
        return ""
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _pct(v: Optional[float], d: int = 1) -> str:
    return "-" if v is None or not np.isfinite(v) else fmt_num(100 * v, d) + "%"


def _n(v: Optional[float], d: int = 3) -> str:
    return "-" if v is None or not np.isfinite(v) else fmt_num(v, d)


def _ha(v: float) -> str:
    return fmt_num(v, 1) if abs(v) < 1000 else fmt_int(v)


def _signed(v: float) -> str:
    return ("+" if v > 0 else "") + _ha(v)


class Doc:
    """Model dokumen netral: daftar blok yang dirender ke DOCX atau Markdown."""

    def __init__(self) -> None:
        self.blocks: list[dict] = []
        self.nt = self.nf = 0

    def h(self, level: int, text: str) -> None:
        self.blocks.append({"t": "h", "level": level, "text": text})

    def p(self, text: str, style: str = "") -> None:
        if text.strip():
            self.blocks.append({"t": "p", "text": text.strip(), "style": style})

    def ul(self, items) -> None:
        items = [i for i in items if i]
        if items:
            self.blocks.append({"t": "ul", "items": items})

    def table(self, caption: str, header: list, rows: list, note: str = "") -> None:
        if rows:
            self.nt += 1
            self.blocks.append({"t": "table", "caption": f"{tx('Tabel', 'Table')} {self.nt}. {caption}", "header": [str(h) for h in header],
                                "rows": [[str(c) for c in r] for r in rows], "note": note})

    def img(self, path: Optional[str], caption: str, width: float = 15.0) -> None:
        if path and Path(path).exists():
            self.nf += 1
            self.blocks.append({"t": "img", "path": str(path), "caption": f"{tx('Gambar', 'Figure')} {self.nf}. {caption}", "width": width})

    def refs(self, items) -> None:
        self.blocks.append({"t": "refs", "items": list(items)})


def _chart(summary: Optional[dict], pattern: str) -> Optional[str]:
    for c in (summary or {}).get("charts", []):
        if re.search(pattern, Path(c).name):
            return c
    return None


# ------------------------------------------------------------------ payload untuk AI
def ai_payload(cfg: ProjectConfig, ana: dict, cal: Optional[dict], sim: Optional[dict]) -> dict:
    """Agregat yang dikirim ke AI: tanpa raster, tanpa path, tanpa koordinat."""
    def r(v, d=2):
        return None if v is None else round(float(v), d)
    names = ana["names"]
    out: dict = {"study_area": cfg.report.get("region") or cfg.name or "study area", "classes": names,
                 "observed_area_ha": {str(y): {n: r(a, 1) for n, a in zip(names, row)} for y, row in zip(ana["years"], ana["areas_ha"])}}
    s = ana["periods"][-1]
    out["observed_change_ha"] = {"period": f"{s['from_year']}-{s['to_year']}", **{n: r(v, 1) for n, v in zip(names, s["summary"]["net"])}}
    if cal:
        m = cal["metrics"]
        out["validation"] = {
            "design": cal["design_note"], "years": f"{cal['from_year']}-{cal['to_year']}",
            "figure_of_merit": r(m["fom"], 3), "overall_accuracy": r(m["oa"], 3), "kappa": r(m["kappa"], 3), "auc": r(m["auc"], 3),
            "quantity_disagreement": r(m["qd"], 3), "allocation_disagreement": r(m["ad"], 3), "overall_accuracy_no_change_model": r(m["null_oa"], 3),
            "area_r2": r(m["area"]["r2"], 3), "fuzzy_similarity_5x5": r(next((f["similarity"] for f in m["fuzzy"] if f["window"] == 5), None), 3),
            "thresholds": {**THRESHOLDS, **cfg.thresholds}, "all_thresholds_met": cal["passed"], "notes": cal["interpretation"]}
        if cal.get("ml") and cal["ml"].get("importance"):
            out["factor_importance_log_loss"] = {i["name"]: r(i["mean"], 3) for i in sorted(cal["ml"]["importance"], key=lambda i: -i["mean"])[:6]}
    if sim:
        base = sim["history_areas_ha"][-1]
        out["simulation"] = {"from_year": sim["from_year"], "target_year": sim["target_year"], "scenarios": []}
        c = sim.get("conversion") or {}
        ban = _bans(cfg, ana, sim)
        if ban:
            out["simulation"]["forbidden_changes"] = [{"from": names[i], "to": names[j]} for i, j in ban]
        own = [e for e in c.get("edits") or [] if e["p"] > 0]            # hasil simulasi v0.8-v0.9
        if own:
            out["simulation"]["user_assumed_transition_probabilities"] = [
                {"from": _cls(sim, e["from"]), "to": _cls(sim, e["to"]), "from_data": r(e["p_hist"], 4), "used": r(e["p"], 4)} for e in own]
        for sc in sim["scenarios"]:
            d = {"name": sc["name"], "neutral_no_policy_values": sc["neutral"], "demand_mode": sc["scenario"]["demand_mode"],
                 "assumed_multipliers": [{"from": _cls(sim, m.get("from")), "to": _cls(sim, m.get("to")), "value": m["value"]} for m in sc["scenario"]["multipliers"]],
                 "area_target_year_ha": {n: r(a, 1) for n, a in zip(names, sc["areas_ha"][-1])},
                 "net_change_ha": {n: r(a - b, 1) for n, a, b in zip(names, sc["areas_ha"][-1], base)},
                 "net_change_percent": {n: r(100 * (a - b) / b, 1) for n, a, b in zip(names, sc["areas_ha"][-1], base) if b > 0},
                 "warnings": sc["warnings"]}
            pl = sc.get("planning") or {}
            if pl.get("zones"):
                d["plan_conformity"] = {"start_percent": r(100 * pl["conform_start"], 1), "end_percent": r(100 * pl["conform_end"], 1),
                                        "new_deviation_ha": r(pl["new_deviation_ha"], 1),
                                        "zones": [{"zone": z["zone"], "protected": z["protected"], "conform_end_percent": r(100 * z["conform_end"], 1), "new_deviation_ha": r(z["new_deviation_ha"], 1)} for z in pl["zones"][:12]]}
            if pl.get("hazard"):
                d["hazard_exposure"] = {"built_up_start_ha": r(pl["hazard"]["built_start_ha"], 1), "built_up_end_ha": r(pl["hazard"]["built_end_ha"], 1), "new_built_up_ha": r(pl["hazard"]["new_built_ha"], 1)}
            if sc.get("monte_carlo"):
                d["monte_carlo_agreement_percent"] = r(100 * sc["monte_carlo"]["mean_agreement"], 1)
            out["simulation"]["scenarios"].append(d)
    return out


def _cls(sim: dict, code) -> str:
    if code in (None, "", "*"):
        return tx("semua kelas", "all classes")
    try:
        return sim["class_names"][sim["codes"].index(int(code))]
    except (ValueError, IndexError):
        return str(code)


# ------------------------------------------------------------------ penyusunan
def build(cfg: ProjectConfig, ana: dict, cal: Optional[dict], sim: Optional[dict], ai: Optional[dict], work: Path) -> Doc:
    set_lang(cfg.lang)
    d, cite = Doc(), Citer()
    info = cfg.report or {}
    region = info.get("region") or tx("wilayah studi", "the study area")
    names, years = ana["names"], ana["years"]
    A = np.array(ana["areas_ha"])
    _summary(d, cfg, ana, cal, sim, region)
    # ------------------------------------------------------------ A
    d.h(1, tx("A. Data dan Kondisi Tutupan Lahan", "A. Data and Land Cover Conditions"))
    d.h(2, tx("Data yang digunakan", "Data used"))
    src = info.get("lulc_source", "")
    rows = [[tx("Tutupan lahan", "Land cover") + f" {r}", y, Path(cfg.lulc.get(r, {}).get("path", "")).name or "-", src or "-"] for r, y in zip(ana["roles"], years)]
    for dr in cfg.drivers:
        rows.append([tx("Faktor pendorong", "Driving factor"), "-", dr["name"], dr.get("source") or Path(dr.get("path", "")).name or tx("dihitung dari peta tutupan lahan", "derived from the land cover maps")])
    for c in cfg.constraints:
        rows.append([tx("Pembatas", "Constraint"), "-", c["name"], Path(c.get("path", "")).name])
    if cfg.zoning.get("path"):
        rows.append(["RTRW" if cfg.lang == "id" else "Spatial plan", "-", Path(cfg.zoning["path"]).name, cfg.zoning.get("source") or "-"])
    if cfg.hazard.get("path"):
        rows.append([tx("Kawasan rawan bencana", "Hazard zone"), "-", Path(cfg.hazard["path"]).name, "-"])
    d.table(tx("Data masukan", "Input data"), [tx("Jenis", "Type"), tx("Tahun", "Year"), tx("Berkas atau faktor", "File or factor"), tx("Sumber", "Source")], rows)
    dref = data_refs([src] + [str(x) for r in rows for x in r])
    g = ana["grid"]
    res = abs(g.get("geotransform", [0, 0])[1]) if g.get("geotransform") else None
    d.p(tx(f"Analisis mencakup {_ha(A[-1].sum())} ha di {region}", f"The analysis covers {_ha(A[-1].sum())} ha in {region}")
        + (tx(f" dengan ukuran sel {fmt_num(res, 0) if res >= 1 else res} satuan peta", f" with a cell size of {fmt_num(res, 0) if res >= 1 else res} map units") if res else "") + ". "
        + (tx("Sumber data disitir pada ", "Data sources are cited in ") + cite(*dref) + "." if dref else ""))
    if ana.get("excluded_classes"):
        d.p(tx("Kelas berikut dikeluarkan dari perhitungan: ", "These classes were excluded from the calculation: ") + "; ".join(f"{e['name']} ({_ha(e['ha'])} ha)" for e in ana["excluded_classes"]) + ".")
    d.h(2, tx("Luas tutupan lahan per kelas", "Land cover area by class"))
    tot = A.sum(1)
    d.table(tx("Luas tutupan lahan per kelas dan tahun", "Land cover area by class and year"), [tx("Kelas", "Class")] + [f"{y} (ha)" for y in years] + [f"{y} (%)" for y in years],
            [[n] + [_ha(A[j, i]) for j in range(len(years))] + [fmt_num(100 * A[j, i] / tot[j], 1) for j in range(len(years))] for i, n in enumerate(names)]
            + [["Total"] + [_ha(t) for t in tot] + ["100"] * len(years)])
    d.img(_chart(ana, r"01_area"), tx("Luas tutupan lahan per kelas", "Land cover area by class"))
    _change_text(d, ana)
    d.img(_chart(ana, r"04_gain_loss.*" + str(years[-1])), tx(f"Pertambahan dan pengurangan luas {years[-2]}-{years[-1]}", f"Area gained and lost {years[-2]}-{years[-1]}"))
    d.img(_chart(ana, r"05_map_" + str(years[-1])), tx(f"Peta tutupan lahan {years[-1]}", f"Land cover map {years[-1]}"))
    drv = (sim or cal or {}).get("drivers") or []
    if drv:
        d.h(2, tx("Faktor pendorong", "Driving factors"))
        mce = cfg.potential == "mce"
        d.table(tx("Faktor pendorong dan rentang nilainya", "Driving factors and their value ranges"),
                [tx("Faktor", "Factor"), tx("Jenis", "Type"), "Min", tx("Rerata", "Mean"), tx("Maks", "Max")] + ([tx("Fungsi fuzzy", "Fuzzy function"), "a", "b"] if mce else []),
                [[x["name"], kind_label(x["kind"]), _n(x["min"], 2), _n(x["mean"], 2), _n(x["max"], 2)] + ([function_label(x["func"]), _n(x["a"], 2), _n(x["b"], 2)] if mce else []) for x in drv])
        diag = (cal or {}).get("diagnostics")
        if diag:
            weak = [r["name"] for r in diag["rows"] if max(r["v_landcover"], r["v_change"]) < 0.05]
            col = [r["name"] for r in diag["rows"] if r["vif"] is None or r["vif"] > 10]
            d.p(tx(f"Kekuatan hubungan faktor dengan tutupan lahan diukur dengan Cramér's V terkoreksi bias {cite('bergsma2013')}, dan kolinearitas antarfaktor dengan Variance Inflation Factor (VIF). ",
                   f"The association of each factor with land cover was measured with the bias-corrected Cramér's V {cite('bergsma2013')}, and collinearity between factors with the Variance Inflation Factor (VIF). ")
                + (tx("Faktor yang hubungannya lemah (V di bawah 0,05): ", "Weakly associated factors (V below 0.05): ") + ", ".join(weak) + ". " if weak else "")
                + (tx("Faktor yang kolinear (VIF di atas 10): ", "Collinear factors (VIF above 10): ") + ", ".join(col) + "." if col else tx("Tidak ada faktor dengan VIF di atas 10.", "No factor has a VIF above 10.")))
            d.img(_chart(cal, r"09_driver"), tx("Hubungan faktor pendorong dengan tutupan lahan", "Association between driving factors and land cover"))
    _methods(d, cfg, ana, cal, sim, cite, work)
    _results(d, cfg, ana, cal, sim, ai, cite)
    _conclusions(d, cfg, ana, cal, sim, ai, region)
    d.h(1, tx("Daftar Pustaka", "References"))
    d.refs(cite.bibliography())
    if ai and ai.get("issues"):
        d.h(1, tx("Lampiran: Pemeriksaan Angka Narasi AI", "Appendix: Number Check of the AI Narrative"))
        d.p(tx("Angka berikut muncul pada narasi AI tetapi tidak ditemukan pada data plugin. Periksa atau hapus sebelum laporan dipakai.",
               "These numbers appear in the AI narrative but were not found in the plugin's data. Check or remove them before using the report."))
        d.table(tx("Angka yang perlu diperiksa", "Numbers to check"), [tx("Angka", "Number"), tx("Bagian", "Section"), tx("Konteks", "Context")],
                [[i["number"], i["section"], i["context"]] for i in ai["issues"]])
    return d


def _built_index(sim: Optional[dict], names) -> Optional[int]:
    b = (sim or {}).get("built_class")
    return names.index(b) if b in names else None


def _summary(d: Doc, cfg, ana, cal, sim, region) -> None:
    names = ana["names"]
    d.h(1, tx("Ringkasan", "Summary"))
    s = ana["periods"][-1]
    net = np.array(s["summary"]["net"])
    up, dn = int(net.argmax()), int(net.argmin())
    items = [tx(f"Pada {s['from_year']}-{s['to_year']}, {names[up]} bertambah {_ha(net[up])} ha dan {names[dn]} berkurang {_ha(-net[dn])} ha di {region}.",
                f"Between {s['from_year']} and {s['to_year']}, {names[up]} gained {_ha(net[up])} ha and {names[dn]} lost {_ha(-net[dn])} ha in {region}.")]
    if cal:
        m = cal["metrics"]
        items.append(tx(f"Validasi {cal['from_year']}-{cal['to_year']}: Figure of Merit {_pct(m['fom'])}, akurasi keseluruhan {_pct(m['oa'])}, Kappa {_n(m['kappa'])}, AUC {_n(m['auc'])}. ",
                        f"Validation {cal['from_year']}-{cal['to_year']}: Figure of Merit {_pct(m['fom'])}, overall accuracy {_pct(m['oa'])}, Kappa {_n(m['kappa'])}, AUC {_n(m['auc'])}. ")
                     + (tx("Semua ambang terpenuhi.", "All thresholds were met.") if cal["passed"] else tx("Tidak semua ambang terpenuhi.", "Not all thresholds were met.")))
    else:
        items.append(tx("Model belum divalidasi. Hasil prediksi belum dapat dinilai ketepatannya.", "The model has not been validated, so the accuracy of the prediction is unknown."))
    k = _built_index(sim, names)
    if sim and k is not None:
        b0 = sim["history_areas_ha"][-1][k]
        items.append(tx(f"Luas {names[k]} pada {sim['target_year']} menurut skenario: ", f"{names[k]} area in {sim['target_year']} by scenario: ")
                     + "; ".join(f"{sc['name']} {_ha(sc['areas_ha'][-1][k])} ha ({_signed(sc['areas_ha'][-1][k] - b0)} ha)" for sc in sim["scenarios"]) + ".")
    d.ul(items)


def _change_text(d: Doc, ana: dict) -> None:
    names = ana["names"]
    for p in ana["periods"]:
        s = p["summary"]
        net, gain = np.array(s["net"]), np.array(s["gains"])
        order = np.argsort(-np.abs(net))[:3]
        A = np.array(p["area_matrix_ha"])
        off = A - np.diag(np.diag(A))
        i, j = np.unravel_index(off.argmax(), off.shape)
        yrs = p["to_year"] - p["from_year"]
        d.p(tx(f"Pada {p['from_year']}-{p['to_year']}, {_pct(gain.sum() / A.sum())} wilayah berubah kelas. Perubahan bersih terbesar: ",
               f"Between {p['from_year']} and {p['to_year']}, {_pct(gain.sum() / A.sum())} of the area changed class. The largest net changes were ")
            + "; ".join(f"{names[k]} {_signed(net[k])} ha ({_signed(net[k] / yrs)} " + tx("ha per tahun)", "ha per year)") for k in order) + ". "
            + (tx(f"Konversi terluas adalah {names[i]} menjadi {names[j]}, {_ha(off[i, j])} ha.", f"The largest conversion was {names[i]} to {names[j]}, {_ha(off[i, j])} ha.") if off.max() > 0 else ""))


def _bans(cfg: ProjectConfig, ana: dict, sim: Optional[dict]) -> list[tuple[int, int]]:
    """Indeks (asal, tujuan) yang dilarang. Hasil simulasi didahulukan daripada pengaturan saat ini."""
    codes, c = [int(x) for x in ana["codes"]], (sim or {}).get("conversion") or {}
    if "E" in c:
        return [(i, j) for i, row in enumerate(c["E"]) for j, v in enumerate(row) if i != j and v <= 0]
    ban = bans_from_config(c if "edits" in c else cfg.elasticity)
    return sorted((codes.index(a), codes.index(b)) for a, b in ban if a in codes and b in codes)


def _conversion(d: Doc, cfg, ana, sim) -> None:
    """Matriks konversi, hanya bila ada perubahan yang dilarang (atau nilai manual pada hasil v0.8-v0.9)."""
    names, ban = ana["names"], set(_bans(cfg, ana, sim))
    if ban:
        d.p(tx(f"Matriks konversi menentukan perubahan yang boleh terjadi: 1 berarti boleh, 0 berarti dilarang. Sebanyak {len(ban)} perubahan dilarang oleh pengguna. Peluangnya menjadi 0 dan ditambahkan ke peluang tetap kelas asalnya, baik pada kalibrasi maupun simulasi.",
               f"The conversion matrix sets which changes may happen: 1 means allowed, 0 means forbidden. The user forbade {len(ban)} change(s). Their probability becomes 0 and is added to the no-change probability of the original class, in both calibration and simulation."))
        d.table(tx("Matriks konversi (0 = dilarang, 1 = boleh)", "Conversion matrix (0 = forbidden, 1 = allowed)"), [tx("Dari \\ Ke", "From \\ To")] + names,
                [[n] + ["0" if (i, j) in ban else "1" for j in range(len(names))] for i, n in enumerate(names)])
    c = (sim or {}).get("conversion") or {}
    codes = [int(x) for x in ana["codes"]]
    own = {(codes.index(e["from"]), codes.index(e["to"])) for e in c.get("edits") or [] if e["p"] > 0}
    if own:
        d.p(tx(f"Simulasi ini dibuat dengan versi plugin yang memakai peluang isian pengguna. Sebanyak {len(own)} nilai diganti (bertanda *). Nilai itu adalah asumsi dan tidak diturunkan dari data.",
               f"This simulation was made with a plugin version that used probabilities entered by the user. {len(own)} value(s) were replaced (marked *). They are assumptions and are not derived from the data."))
        d.table(tx("Peluang transisi yang dipakai simulasi", "Transition probabilities used by the simulation"), [tx("Dari \\ Ke", "From \\ To")] + names,
                [[n] + [_n(float(c["P"][i][j]), 4) + ("*" if (i, j) in own else "") for j in range(len(names))] for i, n in enumerate(names)])


def _methods(d: Doc, cfg, ana, cal, sim, cite, work: Path) -> None:
    from .ca_engine import CAParams
    from .ml_models import MLParams
    d.h(1, tx("B. Metode", "B. Methods"))
    ca = CAParams.from_dict((sim or cal or {}).get("params") or cfg.ca)
    ml = (sim or cal or {}).get("ml")
    steps = [(tx("Harmonisasi", "Harmonization"), tx("Penyamaan CRS, grid, dan resolusi. Kelas yang dikecualikan dan NoData dikeluarkan.", "Common CRS, grid and resolution. Excluded classes and NoData removed.")),
             (tx("Rantai Markov", "Markov chain"), tx("Matriks peluang transisi antarkelas menentukan kuantitas perubahan.", "The class transition probability matrix sets the quantity of change."))]
    if cfg.potential == "mce":
        steps.append((tx("Peta potensi (MCE)", "Potential maps (MCE)"), tx("Standardisasi fuzzy faktor pendorong dan kombinasi linear berbobot.", "Fuzzy standardization of factors and weighted linear combination.")))
    elif cfg.potential == "ml":
        steps.append((tx("Peta potensi (ML)", "Potential maps (ML)"), (algorithm_label(ml["algorithm"]) if ml else "ML") + tx(", validasi silang blok spasial.", ", spatial block cross-validation.")))
    steps.append((tx("Pembatas", "Constraints"), tx("Kawasan hard/soft dan matriks konversi antarkelas.", "Hard/soft areas and the class conversion matrix.")))
    steps.append(("Cellular Automata", tx(f"Alokasi spasial, filter {ca.window}x{ca.window}, {'stepwise' if ca.method == 'stepwise' else 'roulette'}.", f"Spatial allocation, {ca.window}x{ca.window} filter, {'stepwise' if ca.method == 'stepwise' else 'roulette'}.")))
    if cal:
        steps.append((tx("Kalibrasi dan validasi", "Calibration and validation"), "Figure of Merit, QD/AD, Kappa, fuzzy similarity, AUC."))
    if sim:
        steps.append((tx("Simulasi skenario", "Scenario simulation"), tx(f"{len(sim['scenarios'])} skenario hingga {sim['target_year']}.", f"{len(sim['scenarios'])} scenario(s) to {sim['target_year']}.")))
        steps.append((tx("Evaluasi", "Evaluation"), tx("Luas, metrik lanskap, RTRW, dan kawasan rawan.", "Area, landscape metrics, spatial plan and hazard zones.")))
    d.p(tx("Alur kerja model ditunjukkan pada gambar berikut. Kuantitas perubahan dan lokasinya ditentukan secara terpisah.",
           "The workflow is shown in the figure below. The quantity of change and its location are determined separately."))
    fc = cs.plot_flowchart(steps, work / "flowchart.png", tx("Alur Metode", "Method Workflow"))
    d.img(str(fc), tx("Diagram alir metode", "Method flowchart"))
    d.h(2, tx("Kuantitas perubahan: rantai Markov", "Quantity of change: Markov chain"))
    p = ana["periods"][-1]
    d.p(tx(f"Peluang transisi P dihitung dari tabulasi silang peta {p['from_year']} dan {p['to_year']} {cite('muller1994')}. Untuk langkah waktu yang berbeda dari interval kalibrasi, matriks dipangkatkan pecahan, S(t+n) = S(t) . P^(n/dt) {cite('takada2010')}. Metode ini mengasumsikan peluang transisi tetap selama periode proyeksi.",
           f"Transition probabilities P were computed by cross-tabulating the {p['from_year']} and {p['to_year']} maps {cite('muller1994')}. For steps that differ from the calibration interval, the matrix is raised to a fractional power, S(t+n) = S(t) . P^(n/dt) {cite('takada2010')}. The method assumes that transition probabilities stay constant over the projection."))
    d.img(_chart(ana, rf"03_transition_{p['from_year']}_{p['to_year']}"), tx("Matriks peluang transisi", "Transition probability matrix"), 13.5)
    _conversion(d, cfg, ana, sim)
    if cfg.potential != "none":
        d.h(2, tx("Peta potensi", "Potential maps"))
    if cfg.potential == "mce":
        d.p(tx(f"Setiap faktor distandarkan ke rentang 0-1 dengan fungsi keanggotaan fuzzy lalu digabungkan dengan Weighted Linear Combination {cite('eastman2009')}. Bobot negatif berarti faktor berpengaruh terbalik bagi kelas itu. Bila AHP dipakai, konsistensi pembobotan diperiksa dengan Consistency Ratio {cite('saaty1980')}.",
               f"Each factor was standardized to 0-1 with a fuzzy membership function and combined with a Weighted Linear Combination {cite('eastman2009')}. A negative weight means the factor acts in the opposite direction for that class. Where AHP was used, consistency was checked with the Consistency Ratio {cite('saaty1980')}."))
        d.table(tx("Bobot faktor per kelas", "Factor weights by class"), [tx("Faktor", "Factor")] + ana["names"],
                [[k] + [_n(float(v.get(str(c), 0) or 0), 2) for c in ana["codes"]] for k, v in cfg.weights.items() if k in {x["name"] for x in cfg.drivers}])
    elif cfg.potential == "ml":
        mp = MLParams.from_dict(cfg.ml)
        r = {"rf": "breiman2001", "mlp": "rumelhart1986", "xgb": "chen2016", "histgb": "friedman2001"}.get(mp.algorithm)
        d.p(tx(f"Peluang setiap kelas dipelajari dengan {algorithm_label(mp.algorithm)}", f"The probability of each class was learned with {algorithm_label(mp.algorithm)}") + (" " + cite(r) if r else "")
            + tx(f" dari {fmt_int(ml['n_samples']) if ml else '-'} sampel berstrata. ", f" from {fmt_int(ml['n_samples']) if ml else '-'} stratified samples. ")
            + (tx(f"Target pelatihan adalah sel yang mengalami perubahan {cite('liang2021')}. ", f"The training target is cells that changed {cite('liang2021')}. ") if mp.target == "expansion"
               else tx(f"Target pelatihan adalah keberadaan kelas pada tahun akhir {cite('liu2017')}. ", f"The training target is class occurrence in the final year {cite('liu2017')}. "))
            + tx(f"Kinerja dinilai dengan validasi silang blok spasial agar data latih dan uji terpisah ruang {cite('roberts2017')}.", f"Performance was assessed with spatial block cross-validation so that training and test data are separated in space {cite('roberts2017')}."))
    elif cfg.potential == "none":
        d.p(tx("Tidak ada peta potensi yang dipakai. Lokasi perubahan hanya ditentukan ketetanggaan dan pembatas.", "No potential map was used. The location of change depends only on neighbourhood and constraints."))
    d.h(2, tx("Alokasi spasial: Cellular Automata", "Spatial allocation: Cellular Automata"))
    d.p(tx("Potensi total sel x untuk kelas k adalah TP = P . (w . N + 1 - w) . E . C . W . R. P adalah potensi, N proporsi tetangga berkelas k, E izin konversi (0 dilarang, 1 diizinkan), C pembatas kawasan, W bobot skenario, dan R gangguan acak ",
           "The total potential of cell x for class k is TP = P . (w . N + 1 - w) . E . C . W . R, where P is the potential, N the share of neighbours of class k, E the conversion permission (0 forbidden, 1 allowed), C the area constraint, W the scenario weight and R a random perturbation ") + cite("white1993") + ". "
        + (tx(f"Alokasi dilakukan bertahap: kuantitas tiap pasangan kelas dibagi ke {ca.iterations} iterasi, sel diurutkan menurut TP, dan konflik antarkelas diselesaikan menurut peringkat, mengikuti gagasan Multi-Objective Land Allocation {cite('eastman1995')}.",
              f"Allocation is stepwise: the quantity of each class pair is divided over {ca.iterations} iterations, cells are ranked by TP, and conflicts between classes are settled by rank, following the idea of Multi-Objective Land Allocation {cite('eastman1995')}.") if ca.method == "stepwise"
           else tx(f"Alokasi memakai pemilihan roulette dengan inersia adaptif {cite('liu2017')}.", f"Allocation uses roulette selection with adaptive inertia {cite('liu2017')}.")))
    d.table(tx("Parameter Cellular Automata", "Cellular Automata parameters"), ["Parameter", tx("Nilai", "Value")],
            [[tx("Metode alokasi", "Allocation method"), ca.method], [tx("Filter ketetanggaan", "Neighbourhood filter"), f"{ca.window} x {ca.window} ({ca.shape})"],
             [tx("Bobot ketetanggaan w", "Neighbourhood weight w"), _n(ca.neighbourhood_weight, 2)], [tx("Iterasi per langkah", "Iterations per step"), ca.iterations],
             [tx("Gangguan acak alpha", "Random perturbation alpha"), _n(ca.alpha, 2)], ["Seed", ca.seed], [tx("Langkah waktu (tahun)", "Time step (years)"), cfg.step_years]])
    cons = (sim or cal or {}).get("constraints") or []
    if cons:
        d.table(tx("Pembatas kawasan", "Area constraints"), [tx("Pembatas", "Constraint"), "C", tx("Jenis", "Type"), tx("Luas (ha)", "Area (ha)")],
                [[c["name"], _n(c["value"], 2), "Hard" if c["value"] <= 0 else "Soft", _ha(c["cells"] * ana["pixel_area_m2"] / 1e4)] for c in cons])
    if sim:
        d.h(2, tx("Skenario", "Scenarios"))
        d.p(tx("Nilai skenario berikut adalah asumsi yang dimasukkan pengguna untuk studi kasus ini. Nilai tersebut tidak diturunkan dari data.",
               "The scenario values below are assumptions entered by the user for this case study. They are not derived from the data."))
        rows = []
        for sc in sim["scenarios"]:
            s = sc["scenario"]
            mult = "; ".join(f"{_cls(sim, m.get('from'))} > {_cls(sim, m.get('to'))} x{_n(float(m['value']), 2)}" for m in s["multipliers"]) or "-"
            tg = "; ".join(f"{_cls(sim, c)} {_ha(float(v))} ha" for c, v in s["targets_ha"].items()) or "-"
            other = []
            if s["rtrw_bonus"]:
                other.append(tx("bobot RTRW +", "plan weight +") + _n(s["rtrw_bonus"], 2))
            if s["rtrw_strict"]:
                other.append(tx("konversi di luar peruntukan dilarang", "conversion outside the plan not allowed"))
            if not s["protect_constraints"]:
                other.append(tx("pembatas kawasan dilepas", "area constraints released"))
            if s["elasticity_scale"] != 1:
                other.append(tx("semua peluang pindah x", "all change probabilities x") + _n(s["elasticity_scale"], 2))
            other += [f"{a['name']} ({a['start_year']})" for a in s["attractors"]]
            rows.append([sc["name"], s["demand_mode"], mult, tg, "; ".join(other) or "-"])
        d.table(tx("Asumsi skenario", "Scenario assumptions"), [tx("Skenario", "Scenario"), tx("Kuantitas", "Quantity"), tx("Pengganda Markov", "Markov multipliers"), tx("Target luas", "Area targets"), tx("Lainnya", "Other")], rows)
        if any(sc["scenario"]["demand_mode"] != "trend" for sc in sim["scenarios"]):
            d.p(tx(f"Target luas dicapai dengan menyesuaikan matriks transisi memakai Iterative Proportional Fitting {cite('deming1940')}, sehingga pola transisi historis dipertahankan sedekat mungkin.",
                   f"Area targets are met by adjusting the transition matrix with Iterative Proportional Fitting {cite('deming1940')}, which keeps the historical transition pattern as close as possible."))
    if cal:
        d.h(2, tx("Validasi", "Validation"))
        d.p(cal["design_note"])
        d.p(tx(f"Ukuran utama adalah Figure of Merit {cite('pontius2008')} serta Quantity dan Allocation Disagreement {cite('pontius2011')}, karena keduanya menilai perubahan, sedangkan akurasi keseluruhan dan Kappa didominasi sel yang tidak berubah. Kappa lokasi dan kuantitas mengikuti {cite('pontius2000')[1:-1]}, kesamaan fuzzy multi-jendela mengikuti {cite('hagen2003')[1:-1]}, dan AUC-ROC mengikuti {cite('fawcett2006')[1:-1]}.",
               f"The main measures are the Figure of Merit {cite('pontius2008')} and Quantity and Allocation Disagreement {cite('pontius2011')}, because they assess change, while overall accuracy and Kappa are dominated by cells that did not change. Kappa for location and quantity follow {cite('pontius2000')[1:-1]}, multi-window fuzzy similarity follows {cite('hagen2003')[1:-1]}, and AUC-ROC follows {cite('fawcett2006')[1:-1]}."))


def _results(d: Doc, cfg, ana, cal, sim, ai, cite) -> None:
    names = ana["names"]
    d.h(1, tx("C. Hasil dan Analisis", "C. Results and Analysis"))
    if cal:
        m = cal["metrics"]
        d.h(2, tx("Ketepatan model", "Model accuracy"))
        rows = [[r["label"], _n(r["value"]), _n(r["threshold"], 2), "-" if r["ok"] is None else tx("ya", "yes") if r["ok"] else tx("tidak", "no")] for r in cal["judged"]]
        rows += [["Quantity Disagreement", _n(m["qd"]), "-", "-"], ["Allocation Disagreement", _n(m["ad"]), "-", "-"], ["Kno", _n(m["kno"]), "-", "-"], ["Klocation", _n(m["klocation"]), "-", "-"],
                 ["Khistogram", _n(m["khisto"]), "-", "-"], [tx("R² luas per kelas", "R² of class area"), _n(m["area"]["r2"]), "-", "-"], ["RMSE (ha)", _n(m["area"]["rmse_ha"], 1), "-", "-"],
                 [tx("Akurasi model tanpa perubahan", "Accuracy of the no-change model"), _n(m["null_oa"]), "-", "-"]]
        rows += [[tx("Kesamaan fuzzy ", "Fuzzy similarity ") + f"{f['window']}x{f['window']}", _n(f["similarity"]), "-", "-"] for f in m["fuzzy"] if f["window"] in (1, 5, 11)]
        if m.get("mcfadden") is not None:
            rows += [[tx("AUC validasi silang", "Cross-validated AUC"), _n(m.get("cv_auc")), "-", "-"], ["McFadden pseudo-R²", _n(m["mcfadden"]), "-", "-"]]
            cite("mcfadden1974")
        d.table(tx(f"Statistik validasi {cal['from_year']}-{cal['to_year']}", f"Validation statistics {cal['from_year']}-{cal['to_year']}"), [tx("Ukuran", "Measure"), tx("Nilai", "Value"), tx("Ambang", "Threshold"), tx("Memenuhi", "Met")], rows)
        d.p(tx(f"Dari {_pct(m['observed_change'])} wilayah yang benar-benar berubah, model menempatkan {_pct(m['pa_change'])} di lokasi dan kelas yang tepat (producer's accuracy perubahan). Dari perubahan yang disimulasikan, {_pct(m['ua_change'])} terbukti tepat.",
               f"Of the {_pct(m['observed_change'])} of the area that actually changed, the model placed {_pct(m['pa_change'])} in the right location and class (producer's accuracy of change). Of the simulated change, {_pct(m['ua_change'])} was correct."))
        for t in cal["interpretation"]:
            d.p(t)
        if not cal["passed"]:
            st = cfg.calibration.get("decision")
            d.p(tx("Tidak semua ambang terpenuhi", "Not all thresholds were met") + (tx(", dan pengguna memilih tetap melanjutkan simulasi. Hasil prediksi perlu dibaca dengan kehati-hatian tambahan.", ", and the user chose to continue to the simulation. Read the predictions with extra caution.") if st == "accepted" else "."))
        d.img(_chart(cal, r"02_hits"), tx("Peta hits, misses, dan false alarms", "Map of hits, misses and false alarms"))
        d.img(_chart(cal, r"05_confusion"), tx("Matriks konfusi", "Confusion matrix"), 13)
        d.img(_chart(cal, r"08_roc"), tx("Kurva ROC pertambahan kelas", "ROC curves of class gain"), 10.5)
        d.img(_chart(cal, r"10_factor"), tx("Kepentingan faktor pendorong", "Driving factor importance"))
    else:
        d.p(tx("Kalibrasi belum dijalankan, sehingga laporan ini tidak memuat ukuran ketepatan model.", "Calibration was not run, so this report has no accuracy measures."))
    if sim:
        base = np.array(sim["history_areas_ha"][-1])
        y0, y1 = sim["from_year"], sim["target_year"]
        d.h(2, tx(f"Prediksi {y0}-{y1}", f"Prediction {y0}-{y1}"))
        head = [tx("Kelas", "Class"), f"{y0} (ha)"] + [f"{s['name']} (ha)" for s in sim["scenarios"]] + ([tx("Selisih (ha)", "Change (ha)")] if len(sim["scenarios"]) == 1 else [])
        rows = [[n, _ha(base[i])] + [_ha(s["areas_ha"][-1][i]) for s in sim["scenarios"]] + ([_signed(sim["scenarios"][0]["areas_ha"][-1][i] - base[i])] if len(sim["scenarios"]) == 1 else []) for i, n in enumerate(names)]
        d.table(tx(f"Luas per kelas pada {y1} menurut skenario", f"Area by class in {y1} by scenario"), head, rows)
        for s in sim["scenarios"]:
            e = np.array(s["areas_ha"][-1]) - base
            up, dn = int(e.argmax()), int(e.argmin())
            d.p(tx(f"{s['name']}: {names[up]} bertambah {_ha(e[up])} ha", f"{s['name']}: {names[up]} gains {_ha(e[up])} ha") + (f" ({_signed(100 * e[up] / base[up])}%)" if base[up] > 0 else "")
                + tx(f" dan {names[dn]} berkurang {_ha(-e[dn])} ha", f" and {names[dn]} loses {_ha(-e[dn])} ha") + (f" ({_signed(100 * e[dn] / base[dn])}%)" if base[dn] > 0 else "") + "."
                + (" " + " ".join(s["warnings"]) if s["warnings"] else ""))
        d.img(_chart(sim, r"^10_area"), tx("Perkembangan luas per kelas", "Area development by class"))
        d.img(_chart(sim, r"^11_net"), tx("Perubahan luas menurut skenario", "Area change by scenario"))
        for s in sim["scenarios"]:
            d.img(_chart(sim, rf"^20_{re.escape(s['slug'])}_map_{y1}"), tx(f"Prediksi tutupan lahan {y1}, skenario {s['name']}", f"Predicted land cover {y1}, scenario {s['name']}"))
        d.h(2, tx("Pola lanskap", "Landscape pattern"))
        lb = sim["landscape_base"]
        d.p(tx(f"Fragmentasi dan keragaman lanskap diukur dengan Patch Density (PD), Edge Density (ED), dan Shannon Diversity Index (SHDI) {cite('mcgarigal1995')}.", f"Landscape fragmentation and diversity were measured with Patch Density (PD), Edge Density (ED) and the Shannon Diversity Index (SHDI) {cite('mcgarigal1995')}."))
        d.table(tx("Metrik lanskap", "Landscape metrics"), [tx("Skenario", "Scenario"), "PD (n/100 ha)", "ED (m/ha)", "SHDI"],
                [[str(y0), _n(lb["pd"], 2), _n(lb["ed"], 2), _n(lb["shdi"])]] + [[f"{s['name']} {y1}", _n(s["landscape"][-1]["pd"], 2), _n(s["landscape"][-1]["ed"], 2), _n(s["landscape"][-1]["shdi"])] for s in sim["scenarios"]],
                tx("Peta simulasi cenderung lebih kompak daripada peta hasil klasifikasi citra, sehingga penurunan PD dan ED dari tahun dasar sebagian berasal dari cara kerja model.", "Simulated maps tend to be more compact than image classifications, so part of the drop in PD and ED from the base year comes from the model itself."))
        d.img(_chart(sim, r"^12_land"), tx("Metrik lanskap menurut skenario", "Landscape metrics by scenario"))
        mc = [(s["name"], s["monte_carlo"]) for s in sim["scenarios"] if s.get("monte_carlo")]
        if mc:
            d.h(2, tx("Ketidakpastian alokasi", "Allocation uncertainty"))
            d.table(tx("Kesepakatan ulangan Monte Carlo dengan peta utama", "Agreement of Monte Carlo runs with the main map"), [tx("Skenario", "Scenario"), tx("Ulangan", "Runs"), "alpha", tx("Semua sel", "All cells"), tx("Sel yang berubah", "Changed cells")],
                    [[n, x["runs"], _n(x["alpha"], 2), _pct(x["mean_agreement"]), _pct(x.get("mean_agreement_changed"))] for n, x in mc])
            d.img(_chart(sim, r"^25_"), tx("Peluang sel menjadi terbangun dari ulangan Monte Carlo", "Probability of a cell becoming built-up from the Monte Carlo runs"))
        sa = sim.get("standalone")
        if sa and not sa.get("skipped"):
            d.h(2, tx("Pembanding: ML mandiri (Mode B)", "Comparison: standalone ML (Mode B)"))
            d.table(tx(f"Luas {sa['years'][-1]}: ML mandiri dan rantai Markov", f"Area in {sa['years'][-1]}: standalone ML and Markov chain"), [tx("Kelas", "Class"), "ML (ha)", "Markov (ha)"],
                    [[n, _ha(sa["areas_ha"][-1][i]), _ha(sa["markov_areas_ha"][-1][i])] for i, n in enumerate(names)],
                    tx("Kuantitas pada ML mandiri tidak dikendalikan. Pendekatan ini cenderung mempertahankan kelas mayoritas dan dipakai hanya sebagai pembanding.", "Quantity is not controlled in standalone ML. The approach tends to keep the majority class and serves only as a comparison."))
    if ai and ai["sections"].get("results"):
        _ai_block(d, ai, "results")


def _ai_block(d: Doc, ai: dict, sec: str) -> None:
    d.h(2, tx("Narasi analisis (ditulis dengan bantuan AI)", "Analytical narrative (written with AI assistance)"))
    n = sum(i["section"] == sec for i in ai["issues"])
    k = sum(i["section"] == sec for i in ai.get("author_numbers") or [])
    d.p(tx(f"Model: {ai['model']}. Pemeriksa angka menandai {n} angka yang tidak ditemukan pada data.", f"Model: {ai['model']}. The number checker flagged {n} number(s) not found in the data.")
        + (tx(f" Sebanyak {k} angka berasal dari perintah penyusun, bukan dari data plugin.", f" {k} number(s) come from the author's instructions, not from the plugin's data.") if k else ""), "note")
    _ai_text(d, ai["sections"][sec])


def _ai_text(d: Doc, text: str) -> None:
    """Paragraf narasi AI. Baris '### ' menjadi subjudul dan '- ' menjadi butir, bila diminta pengguna."""
    para: list[str] = []
    items: list[str] = []

    def flush():
        d.p(" ".join(para))
        d.ul(items)
        para.clear()
        items.clear()
    for ln in text.replace("**", "").splitlines():
        ln = ln.strip()
        head, bullet = re.match(r"#{1,6}\s+(.*)", ln), re.match(r"(?:[-*\u2022]|\d{1,2}[.)])\s+(.*)", ln)
        if head or not ln:
            flush()
            if head:
                d.h(3, head.group(1))
        elif bullet:
            if para:
                flush()
            items.append(bullet.group(1))
        else:
            if items:
                flush()
            para.append(ln)
    flush()


def _conclusions(d: Doc, cfg, ana, cal, sim, ai, region) -> None:
    names = ana["names"]
    d.h(1, tx("D. Kesimpulan dan Implikasi", "D. Conclusions and Implications"))
    if not sim:
        d.p(tx("Simulasi belum dijalankan. Bagian ini terisi setelah prediksi tersedia.", "The simulation has not been run. This part fills in once predictions exist."))
        return
    y0, y1 = sim["from_year"], sim["target_year"]
    k = _built_index(sim, names)
    base = np.array(sim["history_areas_ha"][-1])
    scs = sim["scenarios"]
    if k is not None:
        v = [(s["name"], s["areas_ha"][-1][k] - base[k]) for s in scs]
        lo, hi = min(v, key=lambda x: x[1]), max(v, key=lambda x: x[1])
        if len(v) > 1:
            d.p(tx(f"Pertambahan {names[k]} di {region} selama {y0}-{y1} berkisar dari {_signed(lo[1])} ha ({lo[0]}) hingga {_signed(hi[1])} ha ({hi[0]}). Selisih {_ha(hi[1] - lo[1])} ha itu menunjukkan besarnya pengaruh asumsi kebijakan yang dimasukkan pada skenario.",
                   f"Growth of {names[k]} in {region} over {y0}-{y1} ranges from {_signed(lo[1])} ha ({lo[0]}) to {_signed(hi[1])} ha ({hi[0]}). The {_ha(hi[1] - lo[1])} ha difference shows how much the policy assumptions entered in the scenarios matter."))
        else:
            d.p(tx(f"Pada skenario {v[0][0]}, {names[k]} di {region} berubah {_signed(v[0][1])} ha selama {y0}-{y1}.", f"Under {v[0][0]}, {names[k]} in {region} changes by {_signed(v[0][1])} ha over {y0}-{y1}."))
        for s in scs:
            T = np.array(s["transition_ha"])
            src = T[:, k].copy()
            src[k] = 0
            o = [i for i in np.argsort(-src)[:3] if src[i] > 0]
            if o:
                d.p(tx(f"Pada {s['name']}, lahan yang menjadi {names[k]} berasal dari ", f"Under {s['name']}, land converted to {names[k]} comes from ") + ", ".join(f"{names[i]} ({_ha(src[i])} ha)" for i in o) + ".")
    plan = [s for s in scs if (s.get("planning") or {}).get("zones")]
    if plan:
        d.h(2, tx("Kesesuaian dengan RTRW", "Conformity with the spatial plan"))
        d.table(tx("Kesesuaian tutupan lahan dengan peruntukan", "Conformity of land cover with the plan"), [tx("Skenario", "Scenario"), f"{y0} (%)", f"{y1} (%)", tx("Penyimpangan baru (ha)", "New deviation (ha)")],
                [[s["name"], _n(100 * s["planning"]["conform_start"], 1), _n(100 * s["planning"]["conform_end"], 1), _ha(s["planning"]["new_deviation_ha"])] for s in plan],
                tx("Kesesuaian dinilai dari tabel padanan zona dan kelas yang disusun pengguna.", "Conformity is judged with the zone-to-class table prepared by the user."))
        for s in plan:
            z = max(s["planning"]["zones"], key=lambda q: q["new_deviation_ha"])
            pr = [q for q in s["planning"]["zones"] if q["protected"] and q["new_deviation_ha"] > 0]
            if z["new_deviation_ha"] > 0:
                d.p(tx(f"Pada {s['name']}, penyimpangan baru terbesar ada di zona {z['zone']} ({_ha(z['new_deviation_ha'])} ha).", f"Under {s['name']}, the largest new deviation is in zone {z['zone']} ({_ha(z['new_deviation_ha'])} ha).")
                    + (" " + tx("Penyimpangan juga terjadi di zona lindung: ", "Deviation also occurs in protected zones: ") + ", ".join(f"{q['zone']} ({_ha(q['new_deviation_ha'])} ha)" for q in pr) + "." if pr else ""))
        d.img(_chart(sim, rf"^22_{re.escape(plan[0]['slug'])}"), tx(f"Kesesuaian ruang {y1}, skenario {plan[0]['name']}", f"Plan conformity {y1}, scenario {plan[0]['name']}"))
    hz = [s for s in scs if (s.get("planning") or {}).get("hazard")]
    if hz:
        d.h(2, tx("Paparan kawasan rawan bencana", "Hazard exposure"))
        d.table(tx(f"Luas {hz[0]['planning']['hazard']['class']} di kawasan rawan bencana", f"{hz[0]['planning']['hazard']['class']} area in hazard zones"), [tx("Skenario", "Scenario"), f"{y0} (ha)", f"{y1} (ha)", tx("Bertambah (ha)", "Added (ha)")],
                [[s["name"], _ha(s["planning"]["hazard"]["built_start_ha"]), _ha(s["planning"]["hazard"]["built_end_ha"]), _ha(s["planning"]["hazard"]["new_built_ha"])] for s in hz])
    if ai and ai["sections"].get("implications"):
        _ai_block(d, ai, "implications")
    d.h(2, tx("Keterbatasan", "Limitations"))
    lim = [tx("Rantai Markov mengasumsikan peluang transisi tetap. Perubahan kebijakan, krisis ekonomi, atau proyek besar yang tidak dimasukkan sebagai skenario tidak tercermin.", "The Markov chain assumes constant transition probabilities. Policy shifts, economic shocks or large projects not entered as scenarios are not reflected."),
           tx("Skenario adalah pernyataan bersyarat atas asumsi yang dimasukkan. Skenario tidak menyatakan peluang kejadian.", "Scenarios are conditional on the assumptions entered. They do not state how likely an outcome is."),
           tx("Kesalahan klasifikasi pada peta masukan ikut terbawa ke matriks transisi dan hasil prediksi.", "Classification errors in the input maps carry over into the transition matrix and the predictions.")]
    if cal and cal["design"] == "holdout":
        lim.append(cal["design_note"])
    if not cal:
        lim.append(tx("Model belum divalidasi.", "The model has not been validated."))
    dyn = [x["name"] for x in cfg.drivers if x.get("kind") == "raster"]
    if dyn:
        lim.append(tx("Faktor berikut dianggap tetap selama simulasi: ", "These factors are held constant during the simulation: ") + ", ".join(dyn) + ".")
    d.ul(lim + sim.get("warnings", []))


# ------------------------------------------------------------------ keluaran
def to_markdown(d: Doc, title: str, meta: list[str], out: Path) -> Path:
    img = out.parent / "images"
    L = [f"# {title}", ""] + [f"{m}  " for m in meta] + [""]
    for b in d.blocks:
        if b["t"] == "h":
            L += ["#" * (b["level"] + 1) + " " + b["text"], ""]
        elif b["t"] == "p":
            L += [f"> {b['text']}" if b["style"] == "note" else b["text"], ""]
        elif b["t"] == "ul":
            L += [f"- {i}" for i in b["items"]] + [""]
        elif b["t"] == "refs":
            for r in b["items"]:
                L += [r, ""]
        elif b["t"] == "img":
            img.mkdir(exist_ok=True)
            dst = img / Path(b["path"]).name
            if Path(b["path"]).resolve() != dst.resolve():
                shutil.copyfile(b["path"], dst)
            L += [f"![{b['caption']}](images/{dst.name})", "", f"*{b['caption']}*", ""]
        elif b["t"] == "table":
            def esc(c):
                return c.replace("|", "\\|")
            L += [f"**{b['caption']}**", "", "| " + " | ".join(map(esc, b["header"])) + " |", "|" + "---|" * len(b["header"])]
            L += ["| " + " | ".join(map(esc, r)) + " |" for r in b["rows"]] + [""] + ([b["note"], ""] if b["note"] else [])
    L += ["---", f"{APP}. {CREDIT}"]
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def to_docx(d: Doc, title: str, meta: list[str], out: Path, logo: Optional[str] = None) -> Path:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    navy, muted = RGBColor(0x0F, 0x29, 0x4A), RGBColor(0x5B, 0x6B, 0x7C)
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.3)
    st = doc.styles
    st["Normal"].font.name, st["Normal"].font.size = "Calibri", Pt(11)
    st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st["Normal"].paragraph_format.space_after = Pt(7)
    st["Normal"].paragraph_format.line_spacing = 1.12
    for lv, size, before in ((1, 16, 18), (2, 12.5, 12), (3, 11, 8)):
        s = st[f"Heading {lv}"]
        s.font.name, s.font.size, s.font.bold, s.font.color.rgb = "Calibri", Pt(size), True, navy
        s.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        s.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        s.paragraph_format.space_before, s.paragraph_format.space_after, s.paragraph_format.keep_with_next = Pt(before), Pt(5), True

    def shade(cell, color):
        pr = cell._tc.get_or_add_tcPr()
        e = OxmlElement("w:shd")
        for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", color)):
            e.set(qn(k), v)
        pr.append(e)

    def rich(par, text, size=None, color=None):
        """*miring* sederhana untuk daftar pustaka."""
        for i, seg in enumerate(text.split("*")):
            if seg:
                r = par.add_run(seg)
                r.italic = bool(i % 2)
                if size:
                    r.font.size = Pt(size)
                if color is not None:
                    r.font.color.rgb = color

    def field(par, code):
        for kind, txt in (("begin", None), (None, code), ("end", None)):
            r = par.add_run()
            r.font.size, r.font.color.rgb = Pt(8.5), muted
            if kind:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), kind)
            else:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = txt
            r._r.append(e)

    f = sec.footer.paragraphs[0]
    r = f.add_run(f"{APP}  |  {CREDIT}  |  ")
    r.font.size, r.font.color.rgb = Pt(8.5), muted
    field(f, "PAGE")
    if logo and Path(logo).exists():
        doc.add_picture(logo, height=Cm(1.4))
    tp = doc.add_paragraph()
    tp.paragraph_format.space_before, tp.paragraph_format.space_after = Pt(6), Pt(4)
    r = tp.add_run(title)
    r.bold, r.font.size, r.font.color.rgb = True, Pt(22), navy
    for m in meta:
        q = doc.add_paragraph()
        q.paragraph_format.space_after = Pt(1)
        r = q.add_run(m)
        r.font.size, r.font.color.rgb = Pt(10), muted

    def caption(text, above):
        q = doc.add_paragraph()
        q.paragraph_format.keep_with_next = above
        q.paragraph_format.space_before, q.paragraph_format.space_after = Pt(8 if above else 2), Pt(3 if above else 10)
        r = q.add_run(text)
        r.bold, r.font.size, r.font.color.rgb = above, Pt(9.5), navy if above else muted
        return q

    for b in d.blocks:
        if b["t"] == "h":
            doc.add_heading(b["text"], b["level"])
        elif b["t"] == "p":
            q = doc.add_paragraph()
            rich(q, b["text"].replace("*", "\u2217"), 9.5 if b["style"] == "note" else None, muted if b["style"] == "note" else None)
        elif b["t"] == "ul":
            for i in b["items"]:
                q = doc.add_paragraph(i, style="List Bullet")
                q.paragraph_format.space_after = Pt(3)
        elif b["t"] == "refs":
            for x in b["items"]:
                q = doc.add_paragraph()
                q.paragraph_format.left_indent, q.paragraph_format.first_line_indent = Cm(1), Cm(-1)
                rich(q, x, 10)
        elif b["t"] == "img":
            q = doc.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.paragraph_format.keep_with_next, q.paragraph_format.space_after = True, Pt(2)
            pic = q.add_run().add_picture(b["path"], width=Cm(b["width"]))
            if pic.height > Cm(18):
                pic.width, pic.height = int(pic.width * Cm(18) / pic.height), Cm(18)
            caption(b["caption"], False).alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif b["t"] == "table":
            caption(b["caption"], True)
            nc = len(b["header"])
            size = 9 if nc <= 6 else 8 if nc <= 9 else 7
            t = doc.add_table(rows=1, cols=nc)
            t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
            pr = t._tbl.tblPr
            bd = OxmlElement("w:tblBorders")
            for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
                e = OxmlElement(f"w:{side}")
                for a, v in (("w:val", "single" if side in ("top", "bottom", "insideH") else "nil"), ("w:sz", "4"), ("w:color", "D0D7DE")):
                    e.set(qn(a), v)
                bd.append(e)
            pr.append(bd)
            numeric = [all(re.fullmatch(r"[-+]?[\d.,]+%?|-|", r[c]) for r in b["rows"]) for c in range(nc)]
            for c, h in enumerate(b["header"]):
                cell = t.rows[0].cells[c]
                shade(cell, "0F294A")
                q = cell.paragraphs[0]
                q.alignment = WD_ALIGN_PARAGRAPH.RIGHT if numeric[c] and c else WD_ALIGN_PARAGRAPH.LEFT
                r = q.add_run(h)
                r.bold, r.font.size, r.font.color.rgb = True, Pt(size), RGBColor(255, 255, 255)
            trp = t.rows[0]._tr.get_or_add_trPr()
            e = OxmlElement("w:tblHeader")
            e.set(qn("w:val"), "true")
            trp.append(e)
            for i, row in enumerate(b["rows"]):
                cells = t.add_row().cells
                nosplit = OxmlElement("w:cantSplit")
                t.rows[-1]._tr.get_or_add_trPr().append(nosplit)
                for c, v in enumerate(row):
                    q = cells[c].paragraphs[0]
                    q.alignment = WD_ALIGN_PARAGRAPH.RIGHT if numeric[c] and c else WD_ALIGN_PARAGRAPH.LEFT
                    r = q.add_run(v)
                    r.font.size = Pt(size)
                    if row[0] == "Total":
                        r.bold = True
                    if i % 2:
                        shade(cells[c], "F4F7FB")
            for row in t.rows:
                for cell in row.cells:
                    cell.paragraphs[0].paragraph_format.space_after = Pt(1)
                    cell.paragraphs[0].paragraph_format.space_before = Pt(1)
                    cell.paragraphs[0].paragraph_format.line_spacing = 1.0
            q = doc.add_paragraph()
            q.paragraph_format.space_after = Pt(6)
            if b["note"]:
                r = q.add_run(b["note"])
                r.font.size, r.font.color.rgb = Pt(9), muted
    doc.core_properties.title, doc.core_properties.author = title, meta[0] if meta else APP
    doc.save(str(out))
    return out


def write_report(cfg: ProjectConfig, ana: dict, cal: Optional[dict], sim: Optional[dict], ai: Optional[dict] = None,
                 logo: Optional[str] = None, version: str = "") -> dict:
    """Susun laporan dan tulis ke folder reports/<waktu>. Mengembalikan path berkas."""
    set_lang(cfg.lang)
    out = Path(cfg.output_dir) / "reports" / f"{_dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    info = cfg.report or {}
    title = info.get("title") or tx("Laporan Prediksi Tutupan Lahan", "Land Cover Prediction Report") + (f": {info['region']}" if info.get("region") else "")
    meta = [m for m in (info.get("author"), info.get("institution"), f"{_dt.date.today():%d/%m/%Y}" if cfg.lang == "id" else f"{_dt.date.today():%d %B %Y}",
                        f"{APP} v{version}" if version else APP) if m]
    img = out / "images"
    img.mkdir(exist_ok=True)
    d = build(cfg, ana, cal, sim, ai, img)
    files = {"dir": str(out), "md": str(to_markdown(d, title, meta, out / "report.md")), "docx": "", "docx_error": ""}
    err = docx_error()
    if err:
        files["docx_error"] = err
    else:
        files["docx"] = str(to_docx(d, title, meta, out / "report.docx", logo))
    return files
