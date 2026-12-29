"""HTTPS requests for the Overpass API and the AI providers."""
from __future__ import annotations

import json
import urllib.error
import urllib.request as rq
from typing import Optional

USER_AGENT = "GDRC-LandUse-LandCover-Prediction/{v} (QGIS plugin; Irland Fardani)"


def _opener() -> rq.OpenerDirector:
    """Opener for https only: file:, ftp:, data: and plain http addresses cannot be opened, not even after a redirect."""
    op = rq.OpenerDirector()
    for handler in (rq.ProxyHandler, rq.HTTPSHandler, rq.HTTPDefaultErrorHandler, rq.HTTPRedirectHandler, rq.HTTPErrorProcessor, rq.UnknownHandler):
        op.add_handler(handler())
    return op


class HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def user_agent() -> str:
    from .. import __version__
    return USER_AGENT.format(v=__version__)


def request(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None, timeout: int = 180) -> bytes:
    if not url.lower().startswith("https://"):
        raise HttpError(0, f"Only https addresses are allowed: {url.split(':', 1)[0]}")
    req = rq.Request(url, data=data, headers={"User-Agent": user_agent(), **(headers or {})})
    try:
        with _opener().open(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise HttpError(exc.code, _message(body) or str(exc)) from exc
    except urllib.error.URLError as exc:
        raise HttpError(0, str(exc.reason)) from exc
    except TimeoutError as exc:
        raise HttpError(0, "timeout") from exc


def _message(body: str) -> str:
    try:
        e = json.loads(body).get("error")
        return e.get("message", "") if isinstance(e, dict) else str(e or "")
    except (ValueError, AttributeError):
        return " ".join(body.split())[:300]
