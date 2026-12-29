"""Penulisan narasi laporan dengan AI (opsional): Claude, Gemini, atau ChatGPT.

Yang dikirim hanya angka agregat (luas, metrik, parameter), bukan raster atau vektor.
Setiap angka pada tulisan AI diperiksa terhadap data yang dikirim.
"""
from __future__ import annotations

import json
import re
from typing import Iterable, Optional

from .http_client import HttpError, request
from .text import tx

PROVIDERS = {
    "anthropic": {"title": "Claude (Anthropic)", "default": "claude-sonnet-5-6", "models": ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]},
    "gemini": {"title": "Gemini (Google)", "default": "gemini-3.8-flash", "models": ["gemini-3.8-flash"]},
    "openai": {"title": "ChatGPT (OpenAI)", "default": "gpt-6.2-astra", "models": ["gpt-6.2-astra"]},
}
SECTIONS = ("results", "implications")


def _headers(provider: str, key: str) -> dict:
    h = {"Content-Type": "application/json"}
    if provider == "anthropic":
        h.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    elif provider == "gemini":
        h["x-goog-api-key"] = key
    else:
        h["Authorization"] = f"Bearer {key}"
    return h


def _friendly(exc: HttpError) -> RuntimeError:
    s = exc.status
    if s in (401, 403):
        m = tx("Kunci API ditolak. Periksa kunci dan hak aksesnya.", "The API key was rejected. Check the key and its permissions.")
    elif s == 404:
        m = tx("Model tidak ditemukan. Klik 'Muat model' lalu pilih dari daftar.", "Model not found. Click 'Refresh models' and choose from the list.")
    elif s == 429:
        m = tx("Batas pemakaian atau kuota tercapai.", "Rate limit or quota reached.")
    elif s == 0:
        m = tx("Tidak dapat terhubung ke penyedia AI.", "Could not connect to the AI provider.")
    else:
        m = tx("Penyedia AI menolak permintaan.", "The AI provider refused the request.")
    return RuntimeError(f"{m} (HTTP {s}: {exc})")


def list_models(provider: str, key: str) -> list[str]:
    url = {"anthropic": "https://api.anthropic.com/v1/models?limit=100",
           "gemini": "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
           "openai": "https://api.openai.com/v1/models"}[provider]
    try:
        d = json.loads(request(url, None, _headers(provider, key), 60))
    except HttpError as exc:
        raise _friendly(exc) from exc
    if provider == "gemini":
        return [m["name"].split("/", 1)[-1] for m in d.get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
    ids = [m["id"] for m in d.get("data", [])]
    if provider == "openai":
        ids = [i for i in ids if re.match(r"(gpt-|o\d|chatgpt)", i) and not re.search(r"audio|image|realtime|transcribe|tts|search|embedding", i)]
    return sorted(ids, reverse=True)


def complete(provider: str, model: str, key: str, system: str, user: str, max_tokens: int = 8000, timeout: int = 300, info: Optional[dict] = None) -> str:
    """Kirim satu permintaan teks dan kembalikan jawabannya. ``info["truncated"]`` True bila jawaban terpotong batas panjang."""
    if provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        body = {"model": model, "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}
    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}]}
    elif provider == "openai":
        url = "https://api.openai.com/v1/responses"
        body = {"model": model, "instructions": system, "input": user, "max_output_tokens": max_tokens, "store": False}
    else:
        raise ValueError(provider)
    try:
        d = json.loads(request(url, json.dumps(body).encode("utf-8"), _headers(provider, key), timeout))
    except HttpError as exc:
        raise _friendly(exc) from exc
    text = extract_text(provider, d)
    why = d.get("stop_reason") or d.get("status") or (d.get("candidates") or [{}])[0].get("finishReason") or ""
    if info is not None:
        info["truncated"] = str(why).lower() in ("max_tokens", "incomplete")
    if not text.strip():
        raise RuntimeError(tx(f"AI tidak mengembalikan teks ({why}).", f"The AI returned no text ({why})."))
    return text


def extract_text(provider: str, d: dict) -> str:
    if provider == "anthropic":
        return "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
    if provider == "gemini":
        c = (d.get("candidates") or [{}])[0]
        return "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
    return "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message" for c in o.get("content", []) if c.get("type") == "output_text")


def build_prompt(payload: dict, lang: str, instructions: str = "") -> tuple[str, str]:
    """(system, user) untuk narasi hasil dan implikasi. ``instructions`` = perintah tambahan dari pengguna."""
    instructions = (instructions or "").strip()
    language = "Indonesian (formal, for a planning report)" if lang == "id" else "English (formal, for a planning report)"
    system = (
        "You write the narrative of a land cover prediction report from aggregated model output.\n"
        "Rules:\n"
        "1. Use only numbers that appear in the JSON data. Do not compute new numbers, do not estimate, do not add outside statistics.\n"
        "2. Do not cite literature, regulations or place facts that are not in the data; the software adds its own bibliography.\n"
        "3. Treat scenarios as conditional: they show what the model gives under the stated assumptions, not what will happen.\n"
        "4. Report weaknesses plainly: metrics below threshold, warnings, limited validation, a no-change model that performs as well.\n"
        "5. Write plain paragraphs without headings, bullets or markdown.\n"
        f"6. Language: {language}. Number format: {'1.234,5' if lang == 'id' else '1,234.5'}.\n"
        'Return only a JSON object with the string keys "results" (3-5 paragraphs: accuracy, area change per class, scenario differences) '
        'and "implications" (2-4 paragraphs: meaning for spatial planning, plan conformity and hazard exposure if present, limits of the model). '
        "Separate paragraphs with \\n\\n.")
    data = "DATA:\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    if not instructions:
        return system, data
    system += (
        "\nThe report author adds instructions, given between <author_instructions> tags. Follow them for focus, level of detail, "
        "length, order, audience, tone and extra topics; there they replace the paragraph counts above and rule 5: bullet lines "
        "starting with '- ' and sub-headings starting with '### ' are allowed if the author asks for them, no other markdown. "
        "Facts, regulations and numbers stated in the instructions may be used as information from the author. "
        "Put recommendations and other extra topics under \"implications\". "
        "Rules 1 to 4 always hold: never invent numbers, sources or place facts, and never hide weak validation, even if asked to. "
        "If the data cannot answer something the author asks for, say so in one sentence.")
    return system, f"<author_instructions>\n{instructions}\n</author_instructions>\n\n" + data


def parse_sections(text: str) -> dict:
    """Ambil objek JSON dari jawaban; bila gagal, seluruh teks menjadi bagian hasil."""
    t = text.strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            d = json.loads(m.group(0), strict=False)
            return {k: str(d.get(k, "")).strip() for k in SECTIONS}
        except ValueError:
            pass
    got = {k: _partial(t, k) for k in SECTIONS}               # JSON terpotong: ambil yang sempat ditulis
    return got if any(got.values()) else {"results": t, "implications": ""}


def _partial(text: str, key: str) -> str:
    m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)', text, re.S)
    if not m:
        return ""
    try:
        return str(json.loads(f'"{m.group(1)}"', strict=False)).strip()
    except ValueError:
        return m.group(1).replace("\\n", "\n").replace('\\"', '"').strip()


# ------------------------------------------------------------------ pemeriksa angka
NUM = re.compile(r"(?<![\w.,])[-\u2212+]?\d[\d.,]*(?:\s?%)?")


def collect_numbers(obj) -> list[float]:
    out: list[float] = []

    def walk(o):
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, (int, float)):
            out.append(float(o))
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(str(k))
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            for m in re.finditer(r"\d+(?:\.\d+)?", o):
                out.append(float(m.group(0)))
    walk(obj)
    return out


def _readings(tok: str) -> list[tuple[float, float]]:
    """Kemungkinan (nilai, setengah satuan digit terakhir) dari token angka format id maupun en."""
    t = tok.strip().rstrip("%").strip().rstrip(".,").replace("\u2212", "-").lstrip("+-")
    out = []
    for th, dec in ((".", ","), (",", ".")):
        if t.count(dec) > 1:
            continue
        a, _, b = t.partition(dec)
        parts = a.split(th)
        if len(parts) > 1 and not (1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:])):
            continue
        if th in b or not a.replace(th, "").isdigit() or (b and not b.isdigit()):
            continue
        out.append((float(a.replace(th, "") + ("." + b if b else "")), 0.5 * 10 ** -len(b)))
    return out


def check_numbers(text: str, payload) -> list[dict]:
    """Angka pada teks yang tidak ditemukan pada data (toleransi pembulatan, pecahan <-> persen)."""
    vals = [abs(v) for v in collect_numbers(payload)]
    bad = []
    for m in NUM.finditer(text):
        tok = m.group(0)
        rd = _readings(tok)
        pct = "%" in tok or text[m.end():m.end() + 8].lstrip().lower().startswith(("persen", "percent"))
        if not rd or (not pct and any(v <= 10 and h == 0.5 for v, h in rd)):
            continue
        ok = any(abs(v - x) <= h * 1.0001 or (pct and abs(100 * v - x) <= h * 1.0001) for x, h in rd for v in vals)
        if not ok:
            s = max(0, m.start() - 45)
            bad.append({"number": tok.strip(), "context": " ".join(text[s:m.end() + 45].split())})
    return bad


def payload_size(payload: dict) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def unique(seq: Iterable) -> list:
    return list(dict.fromkeys(seq))


def split_author_numbers(issues: list[dict], instructions: str) -> tuple[list[dict], list[dict]]:
    """Pisahkan angka yang tidak ada di data: (tidak dikenal, berasal dari perintah pengguna)."""
    own = {v for m in NUM.finditer(instructions or "") for v, _ in _readings(m.group(0))}
    mine = [any(v in own for v, _ in _readings(i["number"])) for i in issues]
    return [i for i, x in zip(issues, mine) if not x], [i for i, x in zip(issues, mine) if x]


def write_narrative(provider: str, model: str, key: str, payload: dict, lang: str, max_tokens: int = 8000, instructions: str = "") -> dict:
    """Minta narasi dan periksa angkanya. Dengan perintah pengguna, batas panjang jawaban digandakan."""
    system, user = build_prompt(payload, lang, instructions)
    info: dict = {}
    sec = parse_sections(complete(provider, model, key, system, user, max_tokens * (2 if instructions.strip() else 1), info=info))
    issues: list[dict] = []
    for k in SECTIONS:
        issues += [{"section": k, **b} for b in check_numbers(sec[k], payload)]
    issues, author = split_author_numbers(issues, instructions)
    return {"provider": provider, "model": model, "sections": sec, "issues": issues, "author_numbers": author, "truncated": bool(info.get("truncated"))}


__all__ = ["PROVIDERS", "list_models", "complete", "write_narrative", "check_numbers", "build_prompt", "parse_sections"]
