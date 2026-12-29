"""QgsTask umum: menjalankan fungsi inti di thread latar dengan progres dan pembatalan."""
from __future__ import annotations

import traceback
from typing import Any, Callable, Optional

from qgis.core import QgsTask
from qgis.PyQt.QtCore import pyqtSignal

from ..core.runner import Canceled


class WorkerTask(QgsTask):
    """``fn(progress, is_canceled)`` dipanggil di thread latar. Jangan menyentuh widget di dalamnya."""

    message = pyqtSignal(str)

    def __init__(self, title: str, fn: Callable[[Callable[[float, str], None], Callable[[], bool]], Any],
                 on_done: Callable[["WorkerTask"], None]) -> None:
        super().__init__(title, QgsTask.Flag.CanCancel)
        self.title = title
        self.fn = fn
        self.on_done = on_done
        self.result: Optional[Any] = None
        self.ok = False
        self.error = ""
        self.canceled_by_user = False

    def _progress(self, pct: float, msg: str) -> None:
        self.setProgress(max(0.0, min(100.0, float(pct))))
        self.message.emit(msg)

    def run(self) -> bool:
        try:
            self.result = self.fn(self._progress, self.isCanceled)
            self.ok = True
            return True
        except Canceled:
            self.canceled_by_user = True
            return False
        except MemoryError:
            self.error = "Memori tidak cukup / Not enough memory. Perbesar ukuran sel atau perkecil wilayah / Use a larger cell size or a smaller area."
            return False
        except Exception as exc:  # noqa: BLE001
            self.error = f"{exc}\n\n{traceback.format_exc()}"
            return False

    def finished(self, result: bool) -> None:  # thread utama
        if self.isCanceled():
            self.canceled_by_user = True
            self.ok = False
        self.on_done(self)
