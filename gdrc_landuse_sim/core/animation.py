"""Animasi peta tutupan lahan per tahun: GIF, APNG, WebP, PNG per tahun, dan PNG satu lembar.

Pengaturannya mengikuti pembuat GIF pada umumnya (acuan: ezgif.com/maker): jeda per bingkai dalam
1/100 detik, jumlah putar, pilihan bingkai, dan transisi memudar. Hanya memakai Pillow dan matplotlib.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import charts, markov
from .legend import Legend, hex_to_rgb
from .raster_io import read_grid, read_raster
from .runner import Canceled
from .spatial import warp_array
from .text import set_lang, tx

MIN_DELAY = 2                    # 1/100 detik; di bawah ini banyak penampil GIF justru melambat
FADE_DELAY = 5                   # jeda tiap bingkai transisi, 1/100 detik
MAX_PIXELS = 250_000_000         # batas bingkai x lebar x tinggi agar memori tetap wajar
EXTENSIONS = {"gif": ".gif", "apng": ".png", "webp": ".webp", "png": ".png", "sheet": ".png"}


@dataclass
class Frame:
    year: int
    path: str
    kind: str = "data"           # data | added | prediction
    delay: int = 100             # 1/100 detik


@dataclass
class FrameSet:
    """Bingkai satu skenario (atau hanya peta data), urut tahun."""

    name: str
    slug: str
    frames: list


@dataclass
class Source:
    run_dir: str
    legend: Legend               # kelas yang dimodelkan
    full: Legend                 # legenda lengkap dengan kode asli raster, untuk peta tambahan
    sets: list


def format_label(fmt: str) -> str:
    return {"gif": tx("GIF animasi (.gif)", "Animated GIF (.gif)"), "apng": tx("PNG animasi / APNG (.png)", "Animated PNG / APNG (.png)"),
            "webp": tx("WebP animasi (.webp)", "Animated WebP (.webp)"), "png": tx("PNG per tahun (beberapa berkas)", "PNG per year (several files)"),
            "sheet": tx("PNG satu lembar, semua tahun (.png)", "PNG sheet with all years (.png)")}[fmt]


def available_formats() -> list[str]:
    try:
        from PIL import features
        webp = bool(features.check("webp"))
    except (ImportError, ValueError):
        webp = False
    return [f for f in EXTENSIONS if f != "webp" or webp]


def guess_year(name: str) -> Optional[int]:
    """Tahun terakhir (1900-2099) yang tertulis di nama berkas."""
    y = re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", Path(name).stem)
    return int(y[-1]) if y else None


def _local(folder: Path, stored: str) -> str:
    """Path berkas hasil di ``folder``, walau folder hasil sudah dipindahkan sejak dijalankan."""
    p = folder / Path(str(stored).replace("\\", "/")).name
    return str(p if p.exists() else stored)


def load_source(run_dir: str) -> Source:
    """Susun daftar peta dari folder hasil analisis atau simulasi."""
    d = Path(run_dir)
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    legend = Legend.load_json(d / "legend.json")
    if s.get("kind") == "calibration":
        raise ValueError(tx("Pilih hasil simulasi atau analisis perubahan untuk membuat animasi.", "Choose simulation or change-analysis results to make an animation."))
    ana_dir, ana = d, s
    if s.get("kind") == "simulation":
        stored = Path(str(s.get("analysis_dir") or "").replace("\\", "/"))
        ana_dir = next((p for p in (Path(s.get("analysis_dir") or "."), d.parent / stored.name) if stored.name and (p / "summary.json").exists()), None)
        ana = json.loads((ana_dir / "summary.json").read_text(encoding="utf-8")) if ana_dir else None
    hist = [] if ana is None else [(int(y), _local(ana_dir / "harmonized", ana["harmonized"][r])) for r, y in zip(ana["roles"], ana["years"])]
    hist = [(y, p) for y, p in hist if Path(p).exists()]
    full = legend
    if ana_dir is not None and (ana_dir / "legend_full.json").exists():
        full = Legend.load_json(ana_dir / "legend_full.json")

    def frames(maps=()):
        return [Frame(y, p) for y, p in hist] + [Frame(int(y), p, "prediction") for y, p in maps]
    if s.get("kind") == "simulation":
        sets = [FrameSet(sc["name"], sc["slug"], frames(sorted((int(y), _local(d / "maps", p)) for y, p in sc["maps"].items()))) for sc in s["scenarios"]]
    else:
        sets = [FrameSet(tx("Peta data", "Observed maps"), "data", frames())]
    return Source(str(d), legend, full, sets)


# --------------------------------------------------------------------- bingkai
class _Reader:
    """Membaca peta menjadi indeks kelas pada grid yang sama."""

    def __init__(self, src: Source) -> None:
        base = next((f for fs in src.sets for f in fs.frames if f.kind != "added" and Path(f.path).exists()), None)
        if base is None:
            raise FileNotFoundError(tx("Peta hasil tidak ditemukan. Jalankan ulang analisis atau simulasinya.", "The result maps were not found. Run the analysis or simulation again."))
        self.src = src
        self.grid = read_grid(base.path)
        self.valid = self._own(base.path) >= 0

    def _own(self, path: str) -> np.ndarray:
        if not Path(path).exists():
            raise FileNotFoundError(tx(f"Peta tidak ditemukan: {path}", f"Map not found: {path}"))
        return markov.to_index(read_raster(path).array, self.src.legend.codes)

    def read(self, f: Frame) -> np.ndarray:
        if f.kind != "added":
            return self._own(f.path)
        raw = warp_array(f.path, self.grid, categorical=True)
        ok = np.isfinite(raw)
        idx = markov.to_index(self.src.full.remap(np.where(ok, raw, 0).astype(np.int64)), self.src.legend.codes)
        idx[~(ok & self.valid)] = -1
        if not (idx >= 0).any():
            raise ValueError(tx(f"Peta tambahan {Path(f.path).name} tidak bertampalan dengan wilayah studi atau kode kelasnya tidak ada di legenda.",
                                f"The added map {Path(f.path).name} does not overlap the study area, or its class codes are not in the legend."))
        return idx


def _caption(f: Frame, set_name: str) -> str:
    return tx(f"Prediksi: {set_name}", f"Prediction: {set_name}") if f.kind == "prediction" else tx("Peta data", "Observed map")


def render_frames(src: Source, set_name: str, frames: Sequence[Frame], out_dir: str | Path, width: int = 1200, title: str = "", lang: str = "en",
                  logo_path: Optional[str] = None, progress: Optional[Callable[[float, str], None]] = None,
                  cancel: Callable[[], bool] = lambda: False) -> list[str]:
    """Gambar satu PNG per bingkai (judul, legenda, skala, tahun)."""
    set_lang(lang)
    rd, out = _Reader(src), []
    g = rd.grid
    for i, f in enumerate(frames):
        if cancel():
            raise Canceled()
        if progress:
            progress(i / len(frames), tx(f"Menggambar peta {f.year}", f"Drawing map {f.year}"))
        out.append(str(charts.plot_lulc_map(
            rd.read(f), src.legend, g.extent, Path(out_dir) / f"{i:03d}_{f.year}.png", title or tx("Tutupan Lahan", "Land Cover"), _caption(f, set_name),
            g.is_projected, g.linear_unit_to_m, lang, max_pixels=max(width, 600), dpi=width / charts.MAP_WIDTH_IN, logo_path=logo_path,
            stamp=str(f.year), stamp_color=charts.THEME["royal"] if f.kind == "prediction" else charts.THEME["navy"])))
    return out


def _sequence(n: int, delays: Sequence[int], fade: int) -> list[tuple[int, int, float, int]]:
    """[(bingkai a, bingkai b, porsi b, jeda)]. Transisi tidak dibuat dari bingkai terakhir ke pertama."""
    out = []
    for i in range(n):
        out.append((i, i, 0.0, max(MIN_DELAY, int(delays[i]))))
        if fade and i < n - 1:
            out += [(i, i + 1, k / (fade + 1), FADE_DELAY) for k in range(1, fade + 1)]
    return out


def _palette(ims: list, colors: Sequence[str], fade: int):
    """Satu palet untuk semua bingkai. Warna kelas dimasukkan apa adanya agar sama dengan legenda."""
    from PIL import Image
    fixed = list(dict.fromkeys([(255, 255, 255)] + [hex_to_rgb(c) for c in colors]))
    small = [im.resize((max(1, im.width // 3), max(1, im.height // 3)), Image.Resampling.NEAREST) for im in ims]
    if fade:
        small += [Image.blend(a, b, 0.5) for a, b in zip(small, small[1:])]
    sheet = Image.new("RGB", (small[0].width, small[0].height * len(small)))
    for i, im in enumerate(small):
        sheet.paste(im, (0, i * small[0].height))
    rest = sheet.quantize(colors=max(2, 256 - len(fixed)), method=Image.Quantize.MEDIANCUT).getpalette()
    # warna yang hampir sama dengan warna tetap dibuang; pencarian palet Pillow kasar dan bisa memilih yang meleset
    rest = [c for c in zip(rest[::3], rest[1::3], rest[2::3]) if all(max(abs(a - b) for a, b in zip(c, f)) > 8 for f in fixed)]
    flat = [v for c in fixed + rest[:256 - len(fixed)] for v in c]
    pal = Image.new("P", (1, 1))
    pal.putpalette((flat + [255] * 768)[:768])
    return pal


def write_animation(pngs: Sequence[str], delays: Sequence[int], out_path: str | Path, fmt: str = "gif", loops: int = 0, fade: int = 0,
                    colors: Sequence[str] = ()) -> str:
    """Gabungkan gambar menjadi animasi. ``delays`` dalam 1/100 detik; ``loops`` = jumlah putar, 0 = terus-menerus."""
    from PIL import Image
    if not pngs:
        raise ValueError(tx("Tidak ada gambar untuk animasi.", "No frames for the animation."))
    ims = [Image.open(p).convert("RGB") for p in pngs]
    size = ims[0].size
    ims = [im if im.size == size else im.resize(size, Image.Resampling.LANCZOS) for im in ims]
    seq = _sequence(len(ims), delays, fade)
    if len(seq) * size[0] * size[1] > MAX_PIXELS:
        raise ValueError(tx("Animasi terlalu besar untuk memori. Kecilkan lebar gambar, kurangi tahun, atau kurangi transisi.",
                            "The animation is too large for memory. Use a smaller width, fewer years or a shorter transition."))
    pal = _palette(ims, colors, fade) if fmt == "gif" else None

    class Rest:
        """Bingkai kedua dan seterusnya, dibuat saat diminta. Harus dapat diulang: penulis PNG membacanya dua kali."""

        def __iter__(self) -> Iterator:
            return (image(q) for q in seq[1:])

    def image(q):
        im = ims[q[0]] if q[0] == q[1] else Image.blend(ims[q[0]], ims[q[1]], q[2])
        return im if pal is None else im.quantize(palette=pal, dither=Image.Dither.NONE)
    opt: dict = {"save_all": True, "duration": [10 * s[3] for s in seq]}
    if fmt == "gif":
        opt.update(format="GIF", optimize=False, disposal=1)
        # blok NETSCAPE2.0 berisi jumlah pengulangan setelah putaran pertama; tanpa blok = diputar sekali
        if loops != 1:
            opt["loop"] = max(0, loops - 1)
    elif fmt == "apng":
        opt.update(format="PNG", loop=loops)
    else:
        opt.update(format="WEBP", loop=loops, lossless=True, quality=60, method=4)
    _replace(out_path, lambda tmp: image(seq[0]).save(tmp, append_images=Rest(), **opt))
    return str(out_path)


def _replace(out_path: str | Path, write: Callable[[str], object]) -> None:
    """Tulis ke berkas sementara lalu ganti, supaya berkas lama tidak rusak bila gagal di tengah jalan."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.part{out.suffix}")
    try:
        write(str(tmp))
        tmp.replace(out)
    except PermissionError as exc:
        raise RuntimeError(tx(f"Berkas {out.name} sedang dibuka program lain. Tutup dulu atau pakai nama lain.", f"{out.name} is open in another program. Close it or use another name.")) from exc
    finally:
        if tmp.exists():
            tmp.unlink()


def create(src: Source, set_name: str, frames: Sequence[Frame], out_path: str | Path, fmt: str = "gif", loops: int = 0, fade: int = 0, width: int = 1200,
           title: str = "", lang: str = "en", logo_path: Optional[str] = None, progress: Optional[Callable[[float, str], None]] = None,
           cancel: Callable[[], bool] = lambda: False) -> list[str]:
    """Buat keluaran dari bingkai terpilih. Mengembalikan daftar berkas yang ditulis."""
    set_lang(lang)
    say = progress or (lambda f, m: None)
    frames = sorted(frames, key=lambda f: f.year)
    if fmt not in EXTENSIONS:
        raise ValueError(tx(f"Format tidak dikenal: {fmt}", f"Unknown format: {fmt}"))
    if len(frames) < (1 if fmt in ("png", "sheet") else 2):
        raise ValueError(tx("Pilih minimal dua tahun untuk animasi.", "Choose at least two years for an animation."))
    out = Path(out_path).with_suffix(EXTENSIONS[fmt])
    if fmt == "sheet":
        rd = _Reader(src)
        items = []
        for i, f in enumerate(frames):
            if cancel():
                raise Canceled()
            say(0.8 * i / len(frames), tx(f"Membaca peta {f.year}", f"Reading map {f.year}"))
            items.append((charts.thin(rd.read(f), width), str(f.year), _caption(f, set_name), f.kind == "prediction"))
        g = rd.grid
        say(0.85, tx("Menyusun lembar peta", "Building the map sheet"))
        _replace(out, lambda tmp: charts.plot_map_sheet(items, src.legend, g.extent, tmp, title or tx("Tutupan Lahan", "Land Cover"), g.is_projected, g.linear_unit_to_m, lang, width, logo_path))
        return [str(out)]
    tmp = tempfile.mkdtemp(prefix="gdrc_anim_")
    try:
        pngs = render_frames(src, set_name, frames, tmp, width, title, lang, logo_path, lambda f, m: say(0.75 * f, m), cancel)
        if fmt == "png":
            folder = out.with_suffix("")
            files = []
            for f, p in zip(frames, pngs):
                dst = folder / f"{out.stem}_{f.year}.png"
                _replace(dst, lambda t, p=p: shutil.copyfile(p, t))
                files.append(str(dst))
            return files
        say(0.8, tx("Menyusun animasi", "Building the animation"))
        return [write_animation(pngs, [f.delay for f in frames], out, fmt, loops, fade, src.legend.colors)]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_gif(frames: Sequence[str], out_path: str, seconds: float = 1.2, last_seconds: float = 2.5, colors: Sequence[str] = ()) -> str:
    """GIF otomatis simulasi: berulang terus, bingkai terakhir ditahan lebih lama."""
    return write_animation(frames, [round(100 * seconds)] * (len(frames) - 1) + [round(100 * last_seconds)], out_path, colors=colors)
