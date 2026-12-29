"""Grafik matplotlib (PNG 300 dpi, tema biru GDRC) — spesifikasi 7.2.

Memakai API berorientasi objek (Figure + FigureCanvasAgg), tanpa pyplot, sehingga
aman dijalankan di thread latar QgsTask dan tidak bergantung pada backend QGIS.
"""
from __future__ import annotations

import logging
import math
import textwrap
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .legend import Legend
from .text import fmt_int

LOG = logging.getLogger(__name__)

THEME = {
    "navy": "#0F294A",
    "royal": "#1E56A0",
    "hover": "#2B6CB0",
    "ice": "#F4F7FB",
    "border": "#D0D7DE",
    "text": "#1F2933",
    "muted": "#5B6B7C",
    "good": "#2E7D32",
    "bad": "#C62828",
}
CREDIT = "GDRC Landuse/Landcover Prediction"
DPI = 300
MAP_WIDTH_IN = 7.5          # lebar gambar peta (inci)

LABELS = {
    "id": {
        "area_ha": "Luas (ha)",
        "share": "Persentase (%)",
        "year": "Tahun",
        "class": "Kelas",
        "from": "Kelas asal",
        "to": "Kelas tujuan",
        "gain": "Bertambah",
        "loss": "Berkurang",
        "net": "Perubahan bersih",
        "historical": "Historis",
        "projected": "Proyeksi Markov",
        "base": "Tahun dasar",
        "north": "U",
    },
    "en": {
        "area_ha": "Area (ha)",
        "share": "Share (%)",
        "year": "Year",
        "class": "Class",
        "from": "From class",
        "to": "To class",
        "gain": "Gain",
        "loss": "Loss",
        "net": "Net change",
        "historical": "Historical",
        "projected": "Markov projection",
        "base": "Base year",
        "north": "N",
    },
}


def _L(lang: str) -> dict:
    return LABELS.get(lang, LABELS["en"])


def _figure(w: float, h: float) -> Figure:
    fig = Figure(figsize=(w, h), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(THEME["border"])
    ax.tick_params(colors=THEME["text"], labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=THEME["border"], linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)


def _title(ax, title: str, subtitle: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=THEME["navy"], pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8, color=THEME["muted"], va="bottom")


def _save(fig: Figure, path: str | Path, credit: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if credit:
        fig.text(0.995, 0.005, CREDIT, ha="right", va="bottom", fontsize=6, color=THEME["muted"])
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    return path


def _wrap(name: str, width: int = 16) -> str:
    return "\n".join(textwrap.wrap(name, width)) or name


def _fmt_ha(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return fmt_int(v)
    if abs(v) >= 10:
        return f"{v:.0f}"
    return f"{v:.1f}"


# Palet kualitatif cerah (mudah dibedakan, ramah buta warna sejauh mungkin)
VIVID = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf", "#e377c2", "#bcbd22",
         "#8c564b", "#7f7f7f", "#393b79", "#e7ba52"]


def _year_colors(n: int) -> list[str]:
    """Warna berbeda dan cerah untuk setiap tahun."""
    return [VIVID[i % len(VIVID)] for i in range(n)]


# ------------------------------------------------------------------ luas per kelas
def plot_area_by_year(years: Sequence[int], areas_ha: np.ndarray, legend: Legend, out_path: str | Path,
                      title: str, subtitle: str = "", lang: str = "en") -> Path:
    """Batang berkelompok: setiap kelas, satu batang per tahun."""
    L = _L(lang)
    areas = np.asarray(areas_ha, dtype=float)
    n_years, n_cls = areas.shape
    fig = _figure(max(6.5, 1.1 * n_cls + 2), 4.2)
    ax = fig.add_subplot(111)
    width = 0.8 / n_years
    x = np.arange(n_cls)
    for j, (yr, col) in enumerate(zip(years, _year_colors(n_years))):
        bars = ax.bar(x - 0.4 + width * (j + 0.5), areas[j], width, color=col, label=str(yr), edgecolor="white", linewidth=0.5)
        if n_cls * n_years <= 30:
            for b, v in zip(bars, areas[j]):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), _fmt_ha(v), ha="center", va="bottom",
                        fontsize=6, color=THEME["text"], rotation=90 if n_years > 2 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels([_wrap(n) for n in legend.names], fontsize=8)
    ax.set_ylabel(L["area_ha"], fontsize=9, color=THEME["text"])
    ax.yaxis.set_major_formatter(lambda v, _: _fmt_ha(v))
    _style(ax)
    ax.legend(title=L["year"], fontsize=8, title_fontsize=8, frameon=False, ncol=min(n_years, 6),
              loc="upper left", bbox_to_anchor=(0, -0.18 if n_cls > 6 else -0.12))
    # penanda warna kelas tepat di sumbu x
    for i, color in enumerate(legend.colors):
        if _edge(color) != "white":
            ax.plot([i - 0.42, i + 0.42], [0, 0], color=_edge(color), linewidth=5.5, solid_capstyle="butt",
                    transform=ax.get_xaxis_transform(), clip_on=False)
        ax.plot([i - 0.4, i + 0.4], [0, 0], color=color, linewidth=4, solid_capstyle="butt",
                transform=ax.get_xaxis_transform(), clip_on=False)
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def plot_composition(years: Sequence[int], areas_ha: np.ndarray, legend: Legend, out_path: str | Path,
                     title: str, subtitle: str = "", lang: str = "en") -> Path:
    """Batang horizontal 100% bertumpuk: komposisi kelas tiap tahun."""
    L = _L(lang)
    areas = np.asarray(areas_ha, dtype=float)
    share = areas / np.maximum(areas.sum(axis=1, keepdims=True), 1e-12) * 100
    fig = _figure(7.5, 0.55 * len(years) + 1.8)
    ax = fig.add_subplot(111)
    y = np.arange(len(years))[::-1]
    left = np.zeros(len(years))
    for k, cls in enumerate(legend.classes):
        ax.barh(y, share[:, k], left=left, color=cls.color, edgecolor=_edge(cls.color), linewidth=0.6, label=cls.name,
                height=0.6)
        for yi, lft, s in zip(y, left, share[:, k]):
            if s >= 6:
                ax.text(lft + s / 2, yi, f"{s:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if _is_dark(cls.color) else THEME["text"])
        left += share[:, k]
    ax.set_yticks(y)
    ax.set_yticklabels([str(v) for v in years], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel(L["share"], fontsize=9)
    _style(ax, grid_axis="")
    ax.legend(fontsize=7, frameon=False, ncol=min(len(legend), 4), loc="upper left", bbox_to_anchor=(0, -0.22))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def _edge(color: str) -> str:
    """Garis tepi abu-abu untuk warna sangat terang agar tetap terlihat di latar putih."""
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return "#8c99a6" if (0.299 * r + 0.587 * g + 0.114 * b) > 215 else "white"


def _is_dark(color: str) -> bool:
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 140


# ------------------------------------------------------------------ transisi
def plot_transition_heatmap(P: np.ndarray, legend: Legend, out_path: str | Path, title: str,
                            subtitle: str = "", area_ha: Optional[np.ndarray] = None, lang: str = "en") -> Path:
    """Heatmap matriks probabilitas transisi (baris = asal, kolom = tujuan)."""
    L = _L(lang)
    n = len(legend)
    size = max(5.0, 0.75 * n + 2.5)
    fig = _figure(size + 1.2, size)
    ax = fig.add_subplot(111)
    cmap = _heat_cmap()
    im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            v = P[i, j]
            if v == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=6.5 if n <= 8 else 5.5, color=THEME["border"])
                continue
            txt = f"{v:.2f}" if v >= 0.005 else "<0.01"
            if area_ha is not None and n <= 10:
                txt += f"\n{_fmt_ha(area_ha[i, j])} ha"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5 if n <= 8 else 5.5,
                    color="white" if v > 0.55 else THEME["text"], fontweight="bold" if i == j else "normal")
    labels = [_wrap(nm, 12) for nm in legend.names]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel(L["to"], fontsize=9)
    ax.set_ylabel(L["from"], fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    _title(ax, title, subtitle)
    return _save(fig, out_path)


def _heat_cmap():
    """Gradasi kuning -> oranye -> merah tua untuk probabilitas transisi."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "gdrc_heat", ["#fffbe6", "#fee08b", "#fdae61", "#f46d43", "#d73027", "#7f0000"])


def _blues(n: int) -> list:
    a = np.array([0xF4, 0xF7, 0xFB]) / 255.0
    b = np.array([0x0F, 0x29, 0x4A]) / 255.0
    t = np.linspace(0, 1, n) ** 0.8
    return [tuple(a + (b - a) * ti) for ti in t]


def plot_gain_loss(gains: np.ndarray, losses: np.ndarray, legend: Legend, out_path: str | Path,
                   title: str, subtitle: str = "", lang: str = "en") -> Path:
    """Batang horizontal: bertambah (+) dan berkurang (−) per kelas, dengan perubahan bersih."""
    L = _L(lang)
    n = len(legend)
    fig = _figure(7.0, 0.45 * n + 1.8)
    ax = fig.add_subplot(111)
    y = np.arange(n)[::-1]
    ax.barh(y, gains, color=THEME["good"], alpha=0.85, label=L["gain"], height=0.6)
    ax.barh(y, -np.asarray(losses), color=THEME["bad"], alpha=0.85, label=L["loss"], height=0.6)
    net = np.asarray(gains) - np.asarray(losses)
    ax.scatter(net, y, marker="D", color=THEME["navy"], s=18, zorder=3, label=L["net"])
    ax.axvline(0, color=THEME["muted"], linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(legend.names, fontsize=8)
    for tick, color in zip(ax.get_yticklabels(), legend.colors):
        tick.set_bbox(dict(facecolor=color, edgecolor="none", alpha=0.25, pad=1.5))
    ax.set_xlabel(L["area_ha"], fontsize=9)
    ax.xaxis.set_major_formatter(lambda v, _: _fmt_ha(v))
    _style(ax, grid_axis="x")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.15))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


# ------------------------------------------------------------------ proyeksi
def plot_projection(hist_years: Sequence[int], hist_areas: np.ndarray, proj_years: Sequence[int],
                    proj_areas: np.ndarray, legend: Legend, out_path: str | Path, title: str,
                    subtitle: str = "", lang: str = "en") -> Path:
    """Garis luas per kelas: historis (garis tegas) dan proyeksi (putus-putus)."""
    L = _L(lang)
    fig = _figure(7.5, 4.4)
    ax = fig.add_subplot(111)
    hist_years = list(hist_years)
    base = hist_years[-1]
    for k, cls in enumerate(legend.classes):
        ax.plot(hist_years, hist_areas[:, k], color=cls.color, linewidth=2, marker="o", markersize=4)
        ax.plot([base] + list(proj_years), np.concatenate([[hist_areas[-1, k]], proj_areas[:, k]]),
                color=cls.color, linewidth=1.6, linestyle="--", marker="o", markersize=3, markerfacecolor="white")
    ax.axvline(base, color=THEME["muted"], linewidth=0.8, linestyle=":")
    ax.text(base, 1.0, f" {L['base']} {base}", transform=ax.get_xaxis_transform(), fontsize=7,
            color=THEME["muted"], va="top")
    ax.set_xlabel(L["year"], fontsize=9)
    ax.set_ylabel(L["area_ha"], fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: _fmt_ha(v))
    all_years = hist_years + list(proj_years)
    if len(all_years) <= 14:
        ax.set_xticks(all_years)
        ax.set_xticklabels([str(y) for y in all_years], fontsize=7, rotation=45 if len(all_years) > 8 else 0)
    _style(ax)
    handles = [Patch(facecolor=c.color, label=c.name) for c in legend.classes]
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color=THEME["muted"], linewidth=2, label=L["historical"]),
                Line2D([], [], color=THEME["muted"], linewidth=1.6, linestyle="--", label=L["projected"])]
    ax.legend(handles=handles, fontsize=7, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.14))
    _title(ax, title, subtitle)
    return _save(fig, out_path)


# ------------------------------------------------------------------ peta
def _nice_length(max_len: float) -> float:
    if max_len <= 0:
        return 0
    exp = math.floor(math.log10(max_len))
    for m in (5, 2, 1):
        v = m * 10 ** exp
        if v <= max_len:
            return v
    return 10 ** exp


def thin(index_array: np.ndarray, max_pixels: int) -> np.ndarray:
    """Ambil setiap sel ke-n agar sisi terpanjang tidak melebihi ``max_pixels``."""
    arr = np.asarray(index_array)
    stride = max(1, int(math.ceil(max(arr.shape) / max_pixels)))
    return arr[::stride, ::stride] if stride > 1 else arr


def _north_and_scale(ax, north: str, width_m: float, size: float = 1.0) -> None:
    """Panah utara dan skala grafis di dalam bingkai peta; ``width_m`` 0 = tanpa skala."""
    ax.annotate(north, xy=(0.94, 0.95), xytext=(0.94, 0.83), xycoords="axes fraction",
                ha="center", va="center", fontsize=9 * size, fontweight="bold", color=THEME["navy"],
                arrowprops=dict(arrowstyle="-|>", color=THEME["navy"], lw=1.5 * size))
    length_m = _nice_length(width_m / 4) if width_m > 0 else 0
    if length_m > 0:
        frac = length_m / width_m
        x0, y0 = 0.04, 0.04
        ax.plot([x0, x0 + frac], [y0, y0], transform=ax.transAxes, color=THEME["navy"], linewidth=3 * size, solid_capstyle="butt")
        ax.plot([x0, x0 + frac / 2], [y0, y0], transform=ax.transAxes, color="white", linewidth=1.2 * size, solid_capstyle="butt")
        label = f"{length_m / 1000:g} km" if length_m >= 1000 else f"{length_m:g} m"
        ax.text(x0 + frac / 2, y0 + 0.02, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=7 * size, color=THEME["navy"])


def plot_map_sheet(items: Sequence[tuple], legend: Legend, extent: tuple[float, float, float, float], out_path: str | Path, title: str,
                   projected: bool = True, unit_to_m: float = 1.0, lang: str = "en", width_px: int = 1920, logo_path: Optional[str] = None) -> Path:
    """Semua peta pada satu lembar dengan satu legenda. ``items``: [(indeks kelas, tahun, keterangan, prediksi?)]."""
    L = _L(lang)
    n = len(items)
    cols = n if n <= 3 else min(4, math.ceil(math.sqrt(n)))
    rows = math.ceil(n / cols)
    xmin, ymin, xmax, ymax = extent
    aspect = min(1.8, max(0.4, (ymax - ymin) / max(xmax - xmin, 1e-12)))
    w = 10.0
    cw = (w - 0.3) / cols
    ch = (cw - 0.12) * aspect + 0.42
    head, foot = 0.6, 0.35 + 0.24 * math.ceil(len(legend) / 5)
    h = head + rows * ch + foot
    fig = _figure(w, h)
    fig.text(0.02, 1 - 0.16 / h, title, fontsize=14, fontweight="bold", color=THEME["navy"], va="top")
    cmap = ListedColormap(legend.colors)
    cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm(np.arange(-0.5, len(legend) + 0.5, 1), len(legend))
    size = max(0.7, min(1.0, cw / 3.2))
    for i, (arr, year, note, predicted) in enumerate(items):
        x, top = 0.15 + (i % cols) * cw, h - head - (i // cols) * ch
        ax = fig.add_axes([(x + 0.06) / w, (top - ch + 0.06) / h, (cw - 0.12) / w, (ch - 0.42) / h])
        ax.imshow(np.ma.masked_less(np.asarray(arr), 0), cmap=cmap, norm=norm, extent=(xmin, xmax, ymin, ymax), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(THEME["border"])
        fig.text((x + 0.06) / w, (top - 0.30) / h, year, fontsize=13 * size, fontweight="bold", color=THEME["royal" if predicted else "navy"], va="bottom")
        fig.text((x + cw - 0.06) / w, (top - 0.29) / h, note, fontsize=7.5 * size, color=THEME["muted"], va="bottom", ha="right")
        if i == 0:
            _north_and_scale(ax, L["north"], (xmax - xmin) * unit_to_m if projected else 0, size)
    fig.legend(handles=[Patch(facecolor=c.color, edgecolor="#8c99a6", label=c.name) for c in legend.classes], loc="lower left",
               bbox_to_anchor=(0.012, 0.12 / h), ncol=min(5, len(legend)), fontsize=8.5, frameon=False, handlelength=1.4, columnspacing=1.6)
    if logo_path and Path(logo_path).exists():
        try:
            import matplotlib.image as mpimg
            img = mpimg.imread(logo_path)
            lh = 0.42
            iax = fig.add_axes([1 - (lh * img.shape[1] / img.shape[0] + 0.2) / w, 1 - (lh + 0.1) / h, lh * img.shape[1] / img.shape[0] / w, lh / h])
            iax.imshow(img)
            iax.axis("off")
        except Exception:  # the map is still useful without its logo
            LOG.warning("Logo not drawn: %s", logo_path, exc_info=True)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.985, 0.06 / h, CREDIT, ha="right", va="bottom", fontsize=6, color=THEME["muted"])
    fig.savefig(path, dpi=width_px / w, facecolor="white")
    return path


def plot_lulc_map(index_array: np.ndarray, legend: Legend, extent: tuple[float, float, float, float],
                  out_path: str | Path, title: str, subtitle: str = "", projected: bool = True,
                  unit_to_m: float = 1.0, lang: str = "en", max_pixels: int = 1800, dpi: Optional[int] = None,
                  logo_path: Optional[str] = None, stamp: str = "", stamp_color: str = THEME["navy"]) -> Path:
    """Peta tutupan lahan (indeks kelas, -1 = NoData) dengan legenda, skala, dan arah utara.

    ``stamp``: teks besar di kolom legenda, dipakai untuk tahun pada bingkai animasi.
    """
    L = _L(lang)
    arr = thin(index_array, max_pixels)
    n = len(legend)
    data = np.ma.masked_less(arr, 0)
    cmap = ListedColormap(legend.colors)
    cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm(np.arange(-0.5, n + 0.5, 1), n)
    xmin, ymin, xmax, ymax = extent
    aspect = (ymax - ymin) / max(xmax - xmin, 1e-12)
    w = MAP_WIDTH_IN
    h = max(3.5, min(9.0, w * 0.72 * aspect + 1.0))
    fig = _figure(w, h)
    top = 1.0 - 0.75 / h          # ruang judul ~0,75 inci
    ax = fig.add_axes([0.02, 0.06, 0.70, top - 0.07])
    ax.imshow(data, cmap=cmap, norm=norm, extent=(xmin, xmax, ymin, ymax), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(THEME["border"])
    fig.text(0.02, 1.0 - 0.18 / h, title, fontsize=12, fontweight="bold", color=THEME["navy"], va="top")
    if subtitle:
        fig.text(0.02, 1.0 - 0.48 / h, subtitle, fontsize=8, color=THEME["muted"], va="top")
    _north_and_scale(ax, L["north"], (xmax - xmin) * unit_to_m if projected else 0)
    if stamp:
        fig.text(0.75, 0.30, stamp, fontsize=30, fontweight="bold", color=stamp_color, va="center")
    # legenda
    lax = fig.add_axes([0.74, 0.06, 0.25, top - 0.07])
    lax.axis("off")
    handles = [Patch(facecolor=c.color, edgecolor="#8c99a6", label=_wrap(c.name, 22)) for c in legend.classes]
    leg = lax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False, title=L["class"],
                     title_fontsize=8)
    leg._legend_box.align = "left"
    if logo_path and Path(logo_path).exists():
        try:
            import matplotlib.image as mpimg
            img = mpimg.imread(logo_path)
            lw = min(0.235, 0.052 * img.shape[1] / img.shape[0])          # tinggi logo tetap, lebar mengikuti
            iax = fig.add_axes([0.875 - lw / 2, 0.07, lw, lw * img.shape[0] / img.shape[1] * w / h])
            iax.imshow(img)
            iax.axis("off")
        except Exception:  # the map is still useful without its logo
            LOG.warning("Logo not drawn: %s", logo_path, exc_info=True)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.995, 0.005, CREDIT, ha="right", va="bottom", fontsize=6, color=THEME["muted"])
    fig.savefig(path, dpi=dpi or 200, facecolor="white")
    return path
