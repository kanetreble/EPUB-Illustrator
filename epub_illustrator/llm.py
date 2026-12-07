"""Minimal OpenAI-compatible chat client (stdlib urllib) for llama.cpp.

Works against any /v1/chat/completions endpoint, e.g. llama-server at
http://127.0.0.1:9931. Supports image inputs (data URLs) for vision models.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


def _data_url(image_path: str) -> str:
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def resolve_model(base_url: str) -> str:
    """Return the model id the server reports as loaded (or first)."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read())
    models = data.get("data", [])
    for m in models:
        if m.get("status", {}).get("value") == "loaded":
            return m["id"]
    if models:
        return models[0]["id"]
    raise LLMError(f"no models reported by {base_url}")


def chat(base_url: str, messages: list[dict], *, model: str | None = None,
         timeout: int = 600, temperature: float = 0.4,
         max_tokens: int = 1024) -> str:
    """messages: [{'role': ..., 'content': str | [{'type':...}, ...]}]"""
    if model is None:
        model = resolve_model(base_url)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"cannot reach {base_url}: {e.reason}") from e
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as e:
        raise LLMError(f"unexpected response: {json.dumps(data)[:300]}") from e


def image_message(image_path: str, prompt: str) -> list[dict]:
    return [
        {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
        {"type": "text", "text": prompt},
    ]