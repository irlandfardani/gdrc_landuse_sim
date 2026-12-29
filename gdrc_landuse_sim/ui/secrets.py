"""Penyimpanan kunci API terenkripsi di pengelola autentikasi QGIS."""
from __future__ import annotations

from qgis.core import QgsApplication

PREFIX = "gdrc_lulc_ai_key_"


def save_key(provider: str, key: str) -> bool:
    """Simpan terenkripsi. QGIS dapat meminta kata sandi utama. False bila ditolak."""
    am = QgsApplication.authManager()
    if am.isDisabled() or not am.setMasterPassword(True):
        return False
    return bool(am.storeAuthSetting(PREFIX + provider, key, True))


def load_key(provider: str) -> str:
    am = QgsApplication.authManager()
    if am.isDisabled() or not am.existsAuthSetting(PREFIX + provider):
        return ""
    if not am.masterPasswordIsSet() and not am.setMasterPassword(True):
        return ""
    return str(am.authSetting(PREFIX + provider, "", True) or "")


def has_key(provider: str) -> bool:
    am = QgsApplication.authManager()
    return not am.isDisabled() and bool(am.existsAuthSetting(PREFIX + provider))


def forget_key(provider: str) -> None:
    QgsApplication.authManager().removeAuthSetting(PREFIX + provider)
