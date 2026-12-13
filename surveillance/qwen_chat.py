"""A small client for Qwen on Alibaba Model Studio (OpenAI-compatible chat), for the Ask page.

The site already holds the key for the citation check (surveillance/vlm_review.py): DASHSCOPE_API_KEY and
QWEN_BASE_URL (".../compatible-mode/v1") in /etc/dhaka-traffic.env, never in the repository or the database.
The model is QWEN_QUERY_MODEL, else QWEN_REVIEW_MODEL, else qwen3-vl-plus.

`chat()` never raises: whatever the network or the service does comes back as an error string, so a caller has one
path. Tests replace `_post`.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "qwen3-vl-plus"


def configured() -> bool:
    return bool((os.environ.get("DASHSCOPE_API_KEY") or "").strip() and (os.environ.get("QWEN_BASE_URL") or "").strip())


def missing() -> list:
    return [n for n in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL") if not (os.environ.get(n) or "").strip()]


def model_name() -> str:
    return ((os.environ.get("QWEN_QUERY_MODEL") or "").strip() or (os.environ.get("QWEN_REVIEW_MODEL") or "").strip()
            or DEFAULT_MODEL)


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def _post(url, headers, body, timeout):
    """(status, text); status 0 = no answer (DNS, refused, timeout, TLS)."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode("utf-8", "replace")
        except Exception:
            return e.code, ""
    except Exception as e:                       # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


def chat(messages, max_tokens=500, temperature=0.0, timeout=60, model=None) -> dict:
    """-> {"text", "tokens_in", "tokens_out", "seconds", "model", "error"}; one retry after a network error."""
    model = model or model_name()
    out = {"text": "", "tokens_in": 0, "tokens_out": 0, "seconds": 0.0, "model": model, "error": ""}
    if not configured():
        out["error"] = "Qwen is not set up on this server (" + ", ".join(missing()) + " not set)"
        return out
    url = os.environ["QWEN_BASE_URL"].strip().rstrip("/") + "/chat/completions"
    headers = {"Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"].strip(), "Content-Type": "application/json"}
    body = json.dumps({"model": model, "messages": messages, "max_tokens": int(max_tokens),
                       "temperature": float(temperature)}).encode()
    t0 = time.time()
    status, text = _post(url, headers, body, timeout)
    if status == 0:
        time.sleep(1.0)
        status, text = _post(url, headers, body, timeout)
    out["seconds"] = round(time.time() - t0, 2)
    if status != 200:
        out["error"] = (f"no answer from Qwen ({text[:120]})" if status == 0
                        else f"Qwen answered HTTP {status} ({_short_error(text)})")
        return out
    try:
        data = json.loads(text)
        reply = data["choices"][0]["message"]["content"]
        if isinstance(reply, list):
            reply = " ".join(p.get("text", "") for p in reply if isinstance(p, dict))
        use = data.get("usage") or {}
        out.update(text=str(reply or ""), tokens_in=int(use.get("prompt_tokens") or 0),
                   tokens_out=int(use.get("completion_tokens") or 0))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        out["error"] = "Qwen's answer was not a chat completion"
    return out


def _short_error(text: str) -> str:
    try:
        j = json.loads(text)
        e = j.get("error") or {}
        return str(e.get("message") or e.get("code") or j.get("message") or text)[:160]
    except ValueError:
        return text[:160].strip()


def json_object(text):
    """The first JSON object in a reply, or None. Tolerates code fences, <think> blocks and prose around it."""
    t = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S).strip()
    t = re.sub(r"^```[A-Za-z0-9_-]*\s*|\s*```$", "", t).strip()
    dec, pos = json.JSONDecoder(), t.find("{")
    while pos != -1:
        try:
            obj, _ = dec.raw_decode(t[pos:])
        except ValueError:
            pos = t.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            return obj
        pos = t.find("{", pos + 1)
    return None
