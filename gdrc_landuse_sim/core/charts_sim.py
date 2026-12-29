"""Grafik kalibrasi, simulasi, skenario, dan evaluasi (melengkapi charts.py)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from .charts import CREDIT, THEME, VIVID, _edge, _figure, _fmt_ha, _heat_cmap, _save, _style, _title, _wrap, plot_lulc_map
from .legend import LandClass, Legend
from .text import fmt_int, tx

SCENARIO_COLORS = ["#1E56A0", "#F28E2B", "#2E9F5B", "#D64550", "#8E5BB5", "#17A2B8", "#B07C2A", "#5B6B7C"]

HIT_COLORS = ["#E6EBF0", "#2E9F5B", "#D64550", "#F2A900", "#8E5BB5"]


def hit_labels() -> list[str]:
    return [tx("Tetap, benar", "Persistence, correct"), tx("Hits: berubah, tepat", "Hits: change, correct"),
            tx("Misses: berubah, tidak tersimulasi", "Misses: change not simulated"),
            tx("False alarms: tetap, tersimulasi berubah", "False alarms: simulated change only"),
            tx("Wrong hits: berubah ke kelas lain", "Wrong hits: change to another class")]


def plot_code_map(code: np.ndarray, labels: Sequence[str], colors: Sequence[str], extent, out_path, title: str,
                  subtitle: str = "", projected: bool = True, unit_to_m: float = 1.0, lang: str = "en",
                  logo_path: Optional[str] = None) -> Path:
    """Peta kategori umum (indeks 0..n-1, -1 kosong) dengan tata letak yang sama dengan peta LULC."""
    leg = Legend([LandClass(i, lab, c) for i, (lab, c) in enumerate(zip(labels, colors))])
    return plot_lulc_map(code, leg, extent, out_path, title, subtitle, projected, unit_to_m, lang, logo_path=logo_path)


def plot_confusion(cm: np.ndarray, legend: Legend, out_path, title: str, subtitle: str = "") -> Path:
    """Matriks konfusi, warna menurut persentase kolom aktual."""
    cm = np.asarray(cm, float)
    n = len(legend)
    share = cm / np.maximum(cm.sum(0, keepdims=True), 1)
    size = max(5.0, 0.75 * n + 2.5)
    fig = _figure(size + 1.2, size)
    ax = fig.add_subplot(111)
    im = ax.imshow(share, cmap=_heat_cmap(), vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{share[i, j]:.0%}\n{fmt_int(cm[i, j])}", ha="center", va="center",
                        fontsize=6.5 if n <= 8 else 5.5, color="white" if share[i, j] > 0.55 else THEME["text"])
    names = [_wrap(x, 12) for x in legend.names]
    ax.set_xticks(range(n), names, fontsize=7, rotation=45, ha="right")
    ax.set_yticks(range(n), names, fontsize=7)
    ax.set_xlabel(tx("Peta aktual", "Actual map"), fontsize=9)
    ax.set_ylabel(tx("Peta simulasi", "Simulated map"), fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_gate(rows: Sequence[dict], extra: dict, out_path, title: str, subtitle: str = "") -> Path:
    """Metrik utama terhadap ambang."""
    rows = [r for r in rows if r["value"] is not None]
    fig = _figure(7.2, 0.62 * (len(rows) + 3) + 1.4)
    ax = fig.add_subplot(111)
    labels = [r["label"] for r in rows] + ["Quantity Disagreement", "Allocation Disagreement", tx("OA tanpa perubahan", "OA, no-change model")]
    vals = [r["value"] for r in rows] + [extra["qd"], extra["ad"], extra["null_oa"]]
    cols = [THEME["good"] if r["ok"] else THEME["bad"] for r in rows] + ["#F28E2B", "#F2A900", "#8FA3B8"]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, height=0.58)
    for yi, v in zip(y, vals):
        ax.text(max(v, 0) + 0.012, yi, f"{v:.3f}", va="center", fontsize=8, color=THEME["text"])
    for yi, r in zip(y, rows):
        ax.plot([r["threshold"]] * 2, [yi - 0.38, yi + 0.38], color=THEME["navy"], linewidth=2)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(min(0, min(vals) * 1.1), 1.08)
    _style(ax, "x")
    ax.legend(handles=[Patch(color=THEME["good"], label=tx("Memenuhi ambang", "Meets threshold")),
                       Patch(color=THEME["bad"], label=tx("Di bawah ambang", "Below threshold")),
                       Line2D([], [], color=THEME["navy"], linewidth=2, label=tx("Ambang", "Threshold"))],
              fontsize=7, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_fuzzy(rows: Sequence[dict], out_path, title: str, subtitle: str = "") -> Path:
    fig = _figure(6.6, 3.8)
    ax = fig.add_subplot(111)
    w = [r["window"] for r in rows]
    ax.plot(w, [r["obs_to_sim"] for r in rows], color="#2E9F5B", marker="o", linewidth=1.6, label=tx("Aktual ke simulasi", "Actual to simulated"))
    ax.plot(w, [r["sim_to_obs"] for r in rows], color="#F28E2B", marker="o", linewidth=1.6, label=tx("Simulasi ke aktual", "Simulated to actual"))
    ax.plot(w, [r["similarity"] for r in rows], color=THEME["royal"], marker="D", linewidth=2.2, label=tx("Minimum (dilaporkan)", "Minimum (reported)"))
    ax.axhline(0.5, color=THEME["muted"], linestyle=":", linewidth=1)
    for x, r in zip(w, rows):
        if np.isfinite(r["similarity"]):
            ax.text(x, r["similarity"] - 0.03, f"{r['similarity']:.2f}", ha="center", va="top", fontsize=7, color=THEME["navy"])
    ax.set_ylim(0, 1.02)
    ax.set_xticks(w)
    ax.set_xlabel(tx("Ukuran jendela (sel)", "Window size (cells)"), fontsize=9)
    ax.set_ylabel(tx("Kesamaan fuzzy", "Fuzzy similarity"), fontsize=9)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.17))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_roc(curves: Sequence[dict], legend: Legend, out_path, title: str, subtitle: str = "") -> Path:
    fig = _figure(5.6, 5.0)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], color=THEME["muted"], linestyle=":", linewidth=1)
    for c in curves:
        col = legend.colors[c["index"]]
        edge = _edge(col)
        if edge != "white":
            ax.plot(c["fpr"], c["tpr"], color=edge, linewidth=3.2)
        ax.plot(c["fpr"], c["tpr"], color=col, linewidth=2, label=f"{c['class']} (AUC {c['auc']:.3f})")
    ax.set_xlabel("False positive rate", fontsize=9)
    ax.set_ylabel("True positive rate", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_importance(rows: Sequence[dict], out_path, title: str, subtitle: str = "") -> Path:
    rows = sorted(rows, key=lambda r: r["mean"])
    fig = _figure(7.0, 0.36 * len(rows) + 1.6)
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))
    ax.barh(y, [r["mean"] for r in rows], xerr=[r["std"] for r in rows], color=[VIVID[i % len(VIVID)] for i in y][::-1],
            height=0.6, error_kw=dict(ecolor=THEME["muted"], lw=1, capsize=2))
    ax.set_yticks(y, [_wrap(r["name"], 34) for r in rows], fontsize=8)
    ax.axvline(0, color=THEME["muted"], linewidth=0.8)
    ax.set_xlabel(tx("Kenaikan log-loss saat faktor diacak", "Increase in log-loss when the factor is shuffled"), fontsize=8.5)
    _style(ax, "x")
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_association(rows: Sequence[dict], out_path, title: str, subtitle: str = "") -> Path:
    fig = _figure(7.2, 0.46 * len(rows) + 1.8)
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.19, [r["v_landcover"] for r in rows], height=0.36, color="#1E88C8", label=tx("dengan tutupan lahan akhir", "with final land cover"))
    ax.barh(y - 0.19, [r["v_change"] for r in rows], height=0.36, color="#F28E2B", label=tx("dengan perubahan", "with change"))
    for v, c in ((0.05, THEME["bad"]), (0.10, THEME["good"])):
        ax.axvline(v, color=c, linestyle="--", linewidth=1)
        ax.text(v, 1.0, f"{v:.2f}", transform=ax.get_xaxis_transform(), fontsize=6.5, color=c, ha="center", va="bottom")
    ax.set_yticks(y, [f"{_wrap(r['name'], 30)}\nVIF {r['vif']:.1f}" if np.isfinite(r["vif"]) else r["name"] for r in rows], fontsize=7.5)
    ax.set_xlabel("Cramér's V", fontsize=9)
    _style(ax, "x")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.13 if len(rows) > 5 else -0.24))
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=THEME["navy"], pad=22)
    if subtitle:
        ax.text(0, 1.045, subtitle, transform=ax.transAxes, fontsize=8, color=THEME["muted"], va="bottom")
    return _save(fig, out_path)


def plot_actual_vs_sim(actual, sim, legend: Legend, out_path, title: str, subtitle: str = "") -> Path:
    n = len(legend)
    fig = _figure(max(6.5, 1.0 * n + 2), 4.0)
    ax = fig.add_subplot(111)
    x = np.arange(n)
    ax.bar(x - 0.2, actual, 0.38, color="#2E9F5B", label=tx("Aktual", "Actual"))
    ax.bar(x + 0.2, sim, 0.38, color="#F28E2B", label=tx("Simulasi", "Simulated"))
    for xi, v in list(zip(x - 0.2, actual)) + list(zip(x + 0.2, sim)):
        ax.text(xi, v, _fmt_ha(v), ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, [_wrap(c) for c in legend.names], fontsize=8)
    ax.set_ylabel(tx("Luas (ha)", "Area (ha)"), fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: _fmt_ha(v))
    _style(ax)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.14))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_class_trajectories(hist_years, hist, series: Sequence[dict], legend: Legend, out_path, title: str, subtitle: str = "") -> Path:
    """Panel kecil per kelas: historis (hitam) dan satu garis per skenario. series: [{name, years, areas}]."""
    n = len(legend)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig = _figure(3.1 * cols + 0.6, 2.25 * rows + 1.3)
    hist = np.asarray(hist, float)
    for k, c in enumerate(legend.classes):
        ax = fig.add_subplot(rows, cols, k + 1)
        ax.plot(hist_years, hist[:, k], color=THEME["navy"], marker="o", markersize=3.5, linewidth=2)
        for j, s in enumerate(series):
            a = np.asarray(s["areas"], float)
            ax.plot([hist_years[-1]] + list(s["years"]), np.r_[hist[-1, k], a[:, k]], color=SCENARIO_COLORS[j % 8],
                    marker="o", markersize=2.6, linewidth=1.6, linestyle="-" if j < 4 else "--")
        ax.set_title(c.name, fontsize=8.5, loc="left", color=THEME["navy"], fontweight="bold", pad=9)
        ax.plot([0, 1], [1.04, 1.04], transform=ax.transAxes, color=c.color, linewidth=4, clip_on=False, solid_capstyle="butt")
        _style(ax)
        ax.tick_params(labelsize=6.5)
        ax.yaxis.set_major_formatter(lambda v, _: _fmt_ha(v))
        ax.xaxis.get_major_locator().set_params(integer=True, nbins=5)
        ax.margins(y=0.15)
    h = [Line2D([], [], color=THEME["navy"], marker="o", markersize=4, linewidth=2, label=tx("Historis", "Historical"))]
    h += [Line2D([], [], color=SCENARIO_COLORS[j % 8], linewidth=2, label=s["name"]) for j, s in enumerate(series)]
    fig.subplots_adjust(hspace=0.62, wspace=0.35, top=1 - 0.95 / fig.get_figheight(), bottom=0.75 / fig.get_figheight(), left=0.09, right=0.98)
    fig.legend(handles=h, fontsize=7.5, frameon=False, ncol=min(len(h), 5), loc="lower left", bbox_to_anchor=(0.05, 0.0))
    fig.text(0.05, 1 - 0.12 / fig.get_figheight(), title, fontsize=11.5, fontweight="bold", color=THEME["navy"], va="top")
    fig.text(0.05, 1 - 0.38 / fig.get_figheight(), subtitle or tx("Luas (ha) per kelas", "Area (ha) by class"), fontsize=8, color=THEME["muted"], va="top")
    return _save(fig, out_path)


def plot_scenario_change(series: Sequence[dict], base, legend: Legend, out_path, title: str, subtitle: str = "") -> Path:
    """Perubahan luas bersih dari tahun dasar ke tahun target per kelas dan skenario."""
    n, m = len(legend), len(series)
    fig = _figure(max(6.8, 1.15 * n + 1.5), 4.2)
    ax = fig.add_subplot(111)
    w = 0.82 / m
    x = np.arange(n)
    for j, s in enumerate(series):
        d = np.asarray(s["areas"][-1], float) - np.asarray(base, float)
        b = ax.bar(x - 0.41 + w * (j + 0.5), d, w, color=SCENARIO_COLORS[j % 8], label=s["name"])
        if n * m <= 28:
            for r, v in zip(b, d):
                ax.text(r.get_x() + r.get_width() / 2, v, f"{'+' if v > 0 else ''}{_fmt_ha(v)}", fontsize=5.8, ha="center",
                        va="bottom" if v >= 0 else "top", rotation=0 if m <= 2 else 90)
    ax.axhline(0, color=THEME["muted"], linewidth=0.8)
    ax.set_xticks(x, [_wrap(c) for c in legend.names], fontsize=8)
    ax.set_ylabel(tx("Perubahan luas (ha)", "Area change (ha)"), fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: _fmt_ha(v))
    ax.margins(y=0.2)
    _style(ax)
    ax.legend(fontsize=7.5, frameon=False, ncol=min(m, 4), loc="upper left", bbox_to_anchor=(0, -0.13))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_landscape(series: Sequence[dict], out_path, title: str, subtitle: str = "") -> Path:
    """PD, ED, SHDI terhadap tahun. series: [{name, years, metrics:[dict]}]."""
    fig = _figure(8.4, 3.4)
    for i, (key, lab) in enumerate((("pd", "Patch Density (n/100 ha)"), ("ed", "Edge Density (m/ha)"), ("shdi", "Shannon Diversity"))):
        ax = fig.add_subplot(1, 3, i + 1)
        for j, s in enumerate(series):
            ax.plot(s["years"], [m[key] for m in s["metrics"]], color=SCENARIO_COLORS[j % 8], marker="o", markersize=3, linewidth=1.7)
        ax.set_title(lab, fontsize=8.5, loc="left", color=THEME["navy"], fontweight="bold")
        _style(ax)
        ax.tick_params(labelsize=7)
        ax.xaxis.get_major_locator().set_params(integer=True, nbins=5)
        ax.margins(y=0.15)
    fig.subplots_adjust(wspace=0.32, top=0.74, bottom=0.2, left=0.07, right=0.98)
    fig.legend(handles=[Line2D([], [], color=SCENARIO_COLORS[j % 8], linewidth=2, label=s["name"]) for j, s in enumerate(series)],
               fontsize=7.5, frameon=False, ncol=min(len(series), 5), loc="lower left", bbox_to_anchor=(0.05, 0.0))
    fig.text(0.05, 0.98, title, fontsize=11.5, fontweight="bold", color=THEME["navy"], va="top")
    fig.text(0.05, 0.90, subtitle, fontsize=8, color=THEME["muted"], va="top")
    return _save(fig, out_path)


def plot_conformity(zones: Sequence[dict], out_path, title: str, subtitle: str = "") -> Path:
    zones = list(zones)[:20]
    fig = _figure(7.4, 0.5 * len(zones) + 1.7)
    ax = fig.add_subplot(111)
    y = np.arange(len(zones))[::-1]
    ax.barh(y + 0.19, [100 * z["conform_start"] for z in zones], height=0.36, color="#8FA3B8", label=tx("Tahun dasar", "Base year"))
    ax.barh(y - 0.19, [100 * z["conform_end"] for z in zones], height=0.36,
            color=[THEME["bad"] if z["protected"] else THEME["royal"] for z in zones])
    for yi, z in zip(y, zones):
        ax.text(101, yi, f"-{_fmt_ha(z['new_deviation_ha'])} ha" if z["new_deviation_ha"] else "0 ha", va="center", fontsize=7, color=THEME["bad"])
    ax.set_yticks(y, [_wrap(str(z["zone"]), 30) for z in zones], fontsize=8)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(tx("Luas yang sesuai peruntukan (%); angka kanan = penyimpangan baru", "Area conforming to the plan (%); right = new deviation"), fontsize=8)
    _style(ax, "x")
    ax.legend(handles=[Patch(color="#8FA3B8", label=tx("Tahun dasar", "Base year")), Patch(color=THEME["royal"], label=tx("Tahun target", "Target year")),
                       Patch(color=THEME["bad"], label=tx("Tahun target, zona lindung", "Target year, protected zone"))],
              fontsize=7, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.14 if len(zones) > 4 else -0.26))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_value_map(value: np.ndarray, extent, out_path, title: str, subtitle: str = "", vmin: float = 0, vmax: float = 1,
                   label: str = "", max_pixels: int = 1600) -> Path:
    """Peta nilai kontinu (NaN kosong), mis. keyakinan Monte Carlo."""
    st = max(1, int(math.ceil(max(value.shape) / max_pixels)))
    v = np.ma.masked_invalid(value[::st, ::st])
    xmin, ymin, xmax, ymax = extent
    h = max(3.5, min(9.0, 7.0 * 0.8 * (ymax - ymin) / max(xmax - xmin, 1e-12) + 1.0))
    fig = _figure(7.0, h)
    ax = fig.add_axes([0.02, 0.04, 0.82, 1 - 0.85 / h - 0.02])
    im = ax.imshow(v, cmap="Spectral_r" if vmin == 0 else "viridis", vmin=vmin, vmax=vmax, extent=(xmin, xmax, ymin, ymax), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(THEME["border"])
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(label, fontsize=8)
    cb.outline.set_visible(False)
    fig.text(0.02, 1 - 0.18 / h, title, fontsize=12, fontweight="bold", color=THEME["navy"], va="top")
    fig.text(0.02, 1 - 0.48 / h, subtitle, fontsize=8, color=THEME["muted"], va="top")
    return _save(fig, out_path)


def plot_flowchart(steps: Sequence[tuple[str, str]], out_path, title: str) -> Path:
    """Diagram alir metode untuk laporan: kotak berurutan, dua kolom berkelok."""
    n = len(steps)
    cols = 2
    rows = math.ceil(n / cols)
    H = 1.28 * rows + 0.9
    fig = _figure(8.0, H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(0.3, H - 0.25, title, fontsize=12, fontweight="bold", color=THEME["navy"], va="top")
    bw, bh = 3.45, 0.95
    pos = []
    for i, (head, body) in enumerate(steps):
        r = i // cols
        c = i % cols if r % 2 == 0 else cols - 1 - i % cols
        x, y = 0.3 + c * 3.95, H - 0.75 - (r + 1) * 1.28 + (1.28 - bh)
        pos.append((x, y))
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.09", facecolor=THEME["ice"], edgecolor=SCENARIO_COLORS[i % 8], linewidth=1.6))
        ax.text(x + 0.14, y + bh - 0.12, f"{i + 1}. {head}", fontsize=8.6, fontweight="bold", color=THEME["navy"], va="top")
        ax.text(x + 0.14, y + bh - 0.36, _wrap(body, 56), fontsize=7, color=THEME["text"], va="top", linespacing=1.25)
    for (x0, y0), (x1, y1) in zip(pos, pos[1:]):
        if abs(y0 - y1) < 1e-6:
            a, b = ((x0 + bw, y0 + bh / 2), (x1, y1 + bh / 2)) if x1 > x0 else ((x0, y0 + bh / 2), (x1 + bw, y1 + bh / 2))
        else:
            a, b = (x0 + bw / 2, y0), (x1 + bw / 2, y1 + bh)
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=THEME["royal"], linewidth=1.4, shrinkA=1, shrinkB=1))
    fig.text(0.995, 0.005, CREDIT, ha="right", va="bottom", fontsize=6, color=THEME["muted"])
    return _save(fig, out_path, credit=False)
