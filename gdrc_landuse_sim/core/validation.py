"""Statistik validasi peta simulasi (spesifikasi 5).

Rujukan: FoM Pontius et al. (2008); Quantity/Allocation Disagreement Pontius & Millones (2011);
Kno dan Klocation Pontius (2000); Khisto Hagen (2002); kesamaan fuzzy Hagen (2003);
pseudo-R2 McFadden (1974).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .spatial import neighbourhood_share
from .text import tx

THRESHOLDS = {"fom": 0.15, "oa": 0.85, "kappa": 0.60, "auc": 0.80}
WINDOWS = (1, 3, 5, 7, 9, 11)


def confusion(actual: np.ndarray, sim: np.ndarray, n: int) -> np.ndarray:
    """Matriks konfusi: baris = simulasi, kolom = aktual."""
    return np.bincount(sim.astype(np.int64) * n + actual.astype(np.int64), minlength=n * n).reshape(n, n)


def _div(a, b):
    return float(a / b) if b else float("nan")


def agreement(cm: np.ndarray) -> dict:
    """OA, Kappa, Kno, Klocation, Khisto, QD, AD serta PA/UA per kelas."""
    cm = np.asarray(cm, dtype=float)
    N, n = cm.sum(), cm.shape[0]
    p = cm / N
    po = float(np.trace(p))
    row, col = p.sum(1), p.sum(0)
    pe = float((row * col).sum())
    pmax = float(np.minimum(row, col).sum())
    qd = float(np.abs(row - col).sum() / 2)
    ad = float(2 * np.minimum(row - np.diag(p), col - np.diag(p)).sum() / 2)
    return {
        "oa": po, "kappa": _div(po - pe, 1 - pe), "kno": _div(po - 1 / n, 1 - 1 / n),
        "klocation": _div(po - pe, pmax - pe), "khisto": _div(pmax - pe, 1 - pe), "qd": qd, "ad": ad,
        "pa": [_div(cm[k, k], cm[:, k].sum()) for k in range(n)],
        "ua": [_div(cm[k, k], cm[k].sum()) for k in range(n)],
    }


def figure_of_merit(ref: np.ndarray, actual: np.ndarray, sim: np.ndarray) -> dict:
    """Komponen Figure of Merit dari tiga peta (Pontius et al., 2008).

    A misses (berubah, disimulasikan tetap), B hits, C wrong hits (berubah ke kelas lain),
    D false alarms (tetap, disimulasikan berubah). FoM = B / (A + B + C + D).
    """
    obs, prd = actual != ref, sim != ref
    A = int((obs & ~prd).sum())
    B = int((obs & prd & (actual == sim)).sum())
    Cw = int((obs & prd & (actual != sim)).sum())
    Df = int((~obs & prd).sum())
    CR = int((~obs & ~prd).sum())
    N = max(ref.size, 1)
    return {"misses": A, "hits": B, "wrong_hits": Cw, "false_alarms": Df, "correct_rejections": CR,
            "fom": _div(B, A + B + Cw + Df), "pa_change": _div(B, A + B + Cw), "ua_change": _div(B, B + Cw + Df),
            "observed_change": (A + B + Cw) / N, "simulated_change": (B + Cw + Df) / N}


def hit_map(ref: np.ndarray, actual: np.ndarray, sim: np.ndarray) -> np.ndarray:
    """0 persistensi benar, 1 hits, 2 misses, 3 false alarms, 4 wrong hits."""
    obs, prd = actual != ref, sim != ref
    out = np.zeros(ref.shape, dtype=np.uint8)
    out[obs & prd & (actual == sim)] = 1
    out[obs & ~prd] = 2
    out[~obs & prd] = 3
    out[obs & prd & (actual != sim)] = 4
    return out


def fuzzy_similarity(ref2d: np.ndarray, actual2d: np.ndarray, sim2d: np.ndarray, n: int,
                     windows: Sequence[int] = WINDOWS, mask: Optional[np.ndarray] = None) -> list[dict]:
    """Kesamaan fuzzy dua arah atas sel yang berubah, dengan jendela berkembang (Hagen, 2003).

    Peluruhan konstan di dalam jendela. Nilai yang dilaporkan adalah minimum dua arah.
    """
    valid = (ref2d >= 0) & (actual2d >= 0) & (sim2d >= 0)
    if mask is not None:
        valid &= mask
    obs, prd = valid & (actual2d != ref2d), valid & (sim2d != ref2d)
    out = []
    for w in windows:
        f1 = f2 = 0
        for k in range(n):
            a, b = obs & (actual2d == k), prd & (sim2d == k)
            if a.any() and b.any():
                near_b = b if w == 1 else (b | (neighbourhood_share(b, w) > 0))
                near_a = a if w == 1 else (a | (neighbourhood_share(a, w) > 0))
                f1 += int((a & near_b).sum())
                f2 += int((b & near_a).sum())
        s1, s2 = _div(f1, obs.sum()), _div(f2, prd.sum())
        out.append({"window": int(w), "obs_to_sim": s1, "sim_to_obs": s2, "similarity": float(np.nanmin([s1, s2])) if not (np.isnan(s1) and np.isnan(s2)) else float("nan")})
    return out


def roc_curve(y: np.ndarray, score: np.ndarray, max_points: int = 400) -> tuple[np.ndarray, np.ndarray, float]:
    """FPR, TPR, AUC (nilai seri ditangani sebagai satu ambang)."""
    y = np.asarray(y, dtype=bool)
    P, N = int(y.sum()), int((~y).sum())
    if P == 0 or N == 0:
        return np.array([0, 1.0]), np.array([0, 1.0]), float("nan")
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]
    tps = np.cumsum(yy)[last]
    fps = last + 1 - tps
    tpr, fpr = np.r_[0, tps / P], np.r_[0, fps / N]
    auc = float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())
    if fpr.size > max_points:
        i = np.unique(np.linspace(0, fpr.size - 1, max_points).astype(int))
        fpr, tpr = fpr[i], tpr[i]
    return fpr, tpr, auc


def gain_auc(ref: np.ndarray, actual: np.ndarray, score: np.ndarray, names: Sequence[str], sample: int = 400_000,
             seed: int = 0, min_events: int = 30) -> list[dict]:
    """ROC/AUC lokasi pertambahan tiap kelas di antara sel yang pada awal bukan kelas itu."""
    rng = np.random.default_rng(seed)
    out = []
    for k, name in enumerate(names):
        cand = np.flatnonzero(ref != k)
        y = actual[cand] == k
        if y.sum() < min_events or y.sum() == y.size:
            continue
        if cand.size > sample:
            pick = rng.choice(cand.size, sample, replace=False)
            if y[pick].sum() < min_events:
                pos = np.flatnonzero(y)
                pick = np.union1d(pick, pos)
            cand, y = cand[pick], y[pick]
        fpr, tpr, auc = roc_curve(y, score[cand, k])
        out.append({"class": name, "index": k, "auc": auc, "events": int(y.sum()), "fpr": fpr.tolist(), "tpr": tpr.tolist()})
    return out


def area_fit(actual_ha: Sequence[float], sim_ha: Sequence[float]) -> dict:
    """Kecocokan luas per kelas: R2 terhadap garis 1:1, RMSE, dan MAPE."""
    a, s = np.asarray(actual_ha, float), np.asarray(sim_ha, float)
    ss_res, ss_tot = float(((a - s) ** 2).sum()), float(((a - a.mean()) ** 2).sum())
    nz = a > 0
    return {"r2": 1 - ss_res / ss_tot if ss_tot else float("nan"), "rmse_ha": float(np.sqrt(((a - s) ** 2).mean())),
            "mape": float((np.abs(a - s)[nz] / a[nz]).mean() * 100) if nz.any() else float("nan")}


def mcfadden(y: np.ndarray, proba: np.ndarray) -> float:
    """Pseudo-R2 McFadden untuk peluang multikelas."""
    n = proba.shape[1]
    p = np.clip(proba[np.arange(y.size), y], 1e-9, 1)
    ll = float(np.log(p).sum())
    base = np.bincount(y, minlength=n) / y.size
    ll0 = float(np.log(np.clip(base[y], 1e-9, 1)).sum())
    return 1 - ll / ll0 if ll0 else float("nan")


def evaluate(ref: np.ndarray, actual: np.ndarray, sim: np.ndarray, names: Sequence[str], pixel_area_m2: float) -> dict:
    """Seluruh metrik peta untuk larik 1D (indeks kelas)."""
    n = len(names)
    cm = confusion(actual, sim, n)
    out = agreement(cm)
    out.update(figure_of_merit(ref, actual, sim))
    ha = pixel_area_m2 / 10000.0
    a_ha, s_ha = cm.sum(0) * ha, cm.sum(1) * ha
    out["area"] = area_fit(a_ha, s_ha)
    out["area_actual_ha"], out["area_sim_ha"] = a_ha.tolist(), s_ha.tolist()
    out["confusion"] = cm.tolist()
    # model nol: tidak ada perubahan (Pontius et al., 2008)
    nul = agreement(confusion(actual, ref, n))
    out["null_oa"], out["null_kappa"] = nul["oa"], nul["kappa"]
    return out


def judge(metrics: dict, thresholds: Optional[dict] = None) -> tuple[bool, list[dict]]:
    """Bandingkan dengan ambang. Mengembalikan (lolos semua, rincian per metrik)."""
    th = {**THRESHOLDS, **(thresholds or {})}
    labels = {"fom": "Figure of Merit", "oa": tx("Akurasi keseluruhan", "Overall accuracy"), "kappa": "Kappa",
              "auc": tx("AUC-ROC (rata-rata)", "AUC-ROC (mean)")}
    rows, ok = [], True
    for key, lab in labels.items():
        v = metrics.get(key)
        if v is None or not np.isfinite(v):
            rows.append({"key": key, "label": lab, "value": None, "threshold": th[key], "ok": None})
            ok &= key != "fom"          # tanpa perubahan teramati, ketepatan perubahan tidak dapat dinilai
            continue
        good = v >= th[key]
        ok &= good
        rows.append({"key": key, "label": lab, "value": float(v), "threshold": th[key], "ok": bool(good)})
    return ok, rows


def interpretation(metrics: dict) -> list[str]:
    """Catatan pembacaan hasil yang jujur, terutama untuk lanskap yang jarang berubah."""
    out = []
    if metrics["oa"] <= metrics["null_oa"]:
        out.append(tx(
            f"Akurasi keseluruhan ({metrics['oa']:.1%}) tidak lebih tinggi daripada model tanpa perubahan ({metrics['null_oa']:.1%}). Ini lazim bila perubahan aktual kecil; nilai lokasi perubahan dari FoM, QD, dan AD.",
            f"Overall accuracy ({metrics['oa']:.1%}) is not higher than the no-change model ({metrics['null_oa']:.1%}). This is common when observed change is small; judge change location with FoM, QD and AD."))
    if metrics["observed_change"] < 0.05:
        out.append(tx(
            f"Hanya {metrics['observed_change']:.1%} wilayah yang berubah, sehingga OA dan Kappa cenderung tinggi dengan sendirinya. FoM sebaiknya dibaca terhadap proporsi perubahan itu.",
            f"Only {metrics['observed_change']:.1%} of the area changed, so OA and Kappa are high by default. Read FoM against that share of change."))
    if metrics["qd"] > metrics["ad"]:
        out.append(tx("Kesalahan kuantitas lebih besar daripada kesalahan lokasi; periksa matriks transisi atau target luas.",
                      "Quantity error exceeds allocation error; check the transition matrix or area targets."))
    elif metrics["ad"] > 0:
        out.append(tx("Kesalahan lokasi lebih besar daripada kesalahan kuantitas; perbaiki faktor pendorong, bobot, atau filter ketetanggaan.",
                      "Allocation error exceeds quantity error; improve driving factors, weights or the neighbourhood filter."))
    return out
