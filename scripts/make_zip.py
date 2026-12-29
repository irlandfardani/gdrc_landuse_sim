"""Buat ZIP plugin siap instal (Plugins > Manage and Install Plugins > Install from ZIP).

Pemakaian (dari folder repositori):
    python scripts/make_zip.py
Hasil: dist/gdrc_landuse_sim-<versi>.zip
"""
from __future__ import annotations

import configparser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "gdrc_landuse_sim"
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", "test", "tests"}
EXCLUDE_SUFFIX = {".pyc", ".pyo"}


def main() -> Path:
    meta = configparser.ConfigParser()
    meta.read(PLUGIN / "metadata.txt", encoding="utf-8")
    version = meta["general"]["version"]
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / f"gdrc_landuse_sim-{version}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(PLUGIN.rglob("*")):
            rel = p.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts) or p.suffix in EXCLUDE_SUFFIX or p.is_dir():
                continue
            zf.write(p, rel.as_posix())
    print(f"ZIP dibuat: {out}")
    return out


if __name__ == "__main__":
    main()
