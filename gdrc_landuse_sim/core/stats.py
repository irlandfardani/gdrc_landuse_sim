"""Statistik luas per kelas dan penulisan tabel (CSV, XLSX bila openpyxl tersedia)."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger(__name__)

M2_PER_HA = 10_000.0


def counts_to_ha(counts: np.ndarray, pixel_area_m2: float) -> np.ndarray:
    return np.asarray(counts, dtype=float) * pixel_area_m2 / M2_PER_HA


def percent(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    total = v.sum(axis=-1, keepdims=True)
    return np.divide(v * 100.0, total, out=np.zeros_like(v), where=total > 0)


def write_table(path: str | Path, header: Sequence[str], rows: Sequence[Sequence], title: str = "") -> list[Path]:
    """Tulis tabel ke CSV (UTF-8 BOM agar terbaca Excel) dan XLSX bila openpyxl tersedia."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    csv_path = path.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(x) for x in r])
    written.append(csv_path)
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill

        wb = Workbook()
        ws = wb.active
        ws.title = (title or path.stem)[:31]
        ws.append(list(header))
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="0F294A")
        for r in rows:
            ws.append([_xl(x) for x in r])
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
        xlsx = path.with_suffix(".xlsx")
        wb.save(xlsx)
        written.append(xlsx)
    except Exception:  # the CSV file is always written; Excel is optional
        LOG.info("Excel table not written: %s", path, exc_info=True)
    return written


def _fmt(x):
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.4f}"
    if isinstance(x, np.integer):
        return int(x)
    return x


def _xl(x):
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x
