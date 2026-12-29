"""Dwibahasa sederhana (Inggris = bawaan, Indonesia = pilihan).

Teks ditulis berpasangan di tempat pemakaian: ``t("Teks Indonesia", "English text")``.
Bahasa aktif disimpan di QgsSettings dan dipilih dari header plugin.
"""
from __future__ import annotations

SETTINGS_KEY = "gdrc_lulc_prediction/lang"
DEFAULT_LANG = "en"
_LANG = DEFAULT_LANG


def current_lang() -> str:
    return _LANG


def set_lang(lang: str) -> None:
    global _LANG
    _LANG = "id" if lang == "id" else "en"
    from .core.text import set_lang as _core_set_lang

    _core_set_lang(_LANG)


def load_lang_from_settings() -> str:
    try:
        from qgis.core import QgsSettings

        set_lang(str(QgsSettings().value(SETTINGS_KEY, DEFAULT_LANG)))
    except Exception:
        set_lang(DEFAULT_LANG)
    return _LANG


def save_lang_to_settings(lang: str) -> None:
    set_lang(lang)
    try:
        from qgis.core import QgsSettings

        QgsSettings().setValue(SETTINGS_KEY, _LANG)
    except ImportError:  # core used without QGIS (Jupyter, tests)
        return


def t(id_text: str, en_text: str) -> str:
    """Pilih teks sesuai bahasa aktif."""
    return id_text if _LANG == "id" else en_text
