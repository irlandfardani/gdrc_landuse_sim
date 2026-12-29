"""Bahasa pesan modul inti (default: Inggris). Diset oleh UI atau runner dari ProjectConfig.lang."""
from __future__ import annotations

_LANG = "en"


def set_lang(lang: str) -> None:
    global _LANG
    _LANG = "id" if lang == "id" else "en"


def get_lang() -> str:
    return _LANG


def tx(id_text: str, en_text: str) -> str:
    """Pilih teks sesuai bahasa aktif (bawaan Inggris)."""
    return id_text if _LANG == "id" else en_text


def fmt_int(v) -> str:
    """Bilangan bulat dengan pemisah ribuan menurut bahasa (id: titik, en: koma)."""
    t = f"{v:,.0f}"
    return t.replace(",", ".") if get_lang() == "id" else t


def fmt_num(v, digits: int = 2) -> str:
    """Bilangan desimal menurut bahasa (id: 1.234,56; en: 1,234.56)."""
    t = f"{v:,.{digits}f}"
    return t.translate(str.maketrans(",.", ".,")) if get_lang() == "id" else t
