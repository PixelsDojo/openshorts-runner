"""Text-only LLM backend for the moment picker: any OpenAI-compatible server.

Ollama, LM Studio, vLLM, llama.cpp's server, LocalAI and OpenRouter all speak
``POST {base}/chat/completions``. When ``LLM_BASE_URL`` is set (or
``LLM_PROVIDER=openai``), the transcript scoring and detail passes in
``main.get_viral_clips`` go here instead of Gemini, so a self-hosted install
can run the whole pipeline without a Google key.

What stays on Gemini, because it needs a model that can look at frames or a
video file: the layout picker (``layout_picker.py``), the on-screen content
detector (``screencast_layout.py``) and the silent-video path
(``main.get_visual_clips``). Without a Gemini key those degrade the way they
already did: the first two return "none", the third fails the job with a clear
message. Nothing in this module is imported by them.

Structured output: the prompts already spell out the exact JSON shape, so a
plain ``json_object`` mode is enough for most models. The request first asks
for ``json_schema`` (Ollama, vLLM, llama.cpp and LM Studio enforce it); a
server that rejects that field gets the same request again with
``json_object``, then with no ``response_format`` at all. Whatever comes back
is validated with the same pydantic model Gemini's ``response_schema`` uses,
so ``main.py`` sees one shape regardless of provider.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional, Tuple, Type

import httpx
from pydantic import BaseModel

DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_TIMEOUT = 600.0  # local models on CPU are slow; a scoring batch can take minutes


def provider() -> str:
    """``"openai"`` when a compatible endpoint is configured, else ``"gemini"``."""
    explicit = (os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if explicit in ("nvidia", "groq", "nvidia-groq"):
        return "openai" if chain() else "gemini"
    if explicit in ("openai", "ollama", "local", "openai-compatible"):
        return "openai"
    if explicit == "gemini":
        return "gemini"
    if chain() and not base_url_env():
        return "openai"
    return "openai" if base_url_env() else "gemini"


# --- NVIDIA NIM (main) with Groq fallback, 15-dec-2026 -------------------------
# Both speak the OpenAI chat/completions API. Used when NVIDIA_API_KEY and/or
# GROQ_API_KEY is set and LLM_PROVIDER is not pinned to gemini/openai/ollama.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_NVIDIA_VISION_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
PINNED = ("nvidia", "groq", "nvidia-groq")


def base_url_env() -> str:
    return (os.environ.get("LLM_BASE_URL") or "").strip().rstrip("/")


def _explicit() -> str:
    return (os.environ.get("LLM_PROVIDER") or "").strip().lower()


def chain() -> list:
    """Ordered providers [(name, base_url, key, text_model, vision_model)].

    Empty when neither key is set or LLM_PROVIDER pins another backend. A
    legacy LLM_BASE_URL still wins unless LLM_PROVIDER asks for nvidia/groq."""
    explicit = _explicit()
    if explicit in ("gemini", "openai", "ollama", "local", "openai-compatible"):
        return []
    if base_url_env() and explicit not in PINNED:
        return []
    env = os.environ.get
    out = []
    nv = (env("NVIDIA_API_KEY") or "").strip()
    gq = (env("GROQ_API_KEY") or "").strip()
    if nv:
        out.append(("nvidia", (env("NVIDIA_BASE_URL") or NVIDIA_BASE_URL).rstrip("/"), nv,
                    (env("NVIDIA_MODEL") or "").strip() or DEFAULT_NVIDIA_MODEL,
                    (env("NVIDIA_VISION_MODEL") or "").strip() or DEFAULT_NVIDIA_VISION_MODEL))
    if gq:
        out.append(("groq", (env("GROQ_BASE_URL") or GROQ_BASE_URL).rstrip("/"), gq,
                    (env("GROQ_MODEL") or "").strip() or DEFAULT_GROQ_MODEL,
                    (env("GROQ_VISION_MODEL") or "").strip() or DEFAULT_GROQ_VISION_MODEL))
    if explicit == "groq":
        out = [p for p in out if p[0] == "groq"]
    elif explicit == "nvidia":
        out = [p for p in out if p[0] == "nvidia"]
    return out


def vision_active() -> bool:
    """True when the frame-based stages can use NVIDIA/Groq vision models."""
    return bool(chain())


def _chain_selected() -> bool:
    c = chain()
    return bool(c) and (not base_url_env() or _explicit() in PINNED)


def base_url() -> str:
    if _chain_selected():
        return chain()[0][1]
    return base_url_env()


def model_name() -> str:
    if _chain_selected():
        return chain()[0][3]
    return (os.environ.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL


def active() -> bool:
    """True when the moment picker should call the OpenAI-compatible server."""
    return provider() == "openai" and bool(base_url())


def describe() -> Optional[dict]:
    """What ``/api/config`` tells the dashboard, or ``None`` when inactive."""
    if not active():
        return None
    return {"provider": "openai", "model": model_name(), "baseUrl": base_url()}


def _timeout() -> float:
    try:
        return float(os.environ.get("LLM_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        return DEFAULT_TIMEOUT


def _headers() -> dict:
    # Ollama ignores the key but the OpenAI client convention (and vLLM with
    # --api-key) wants the header present; "ollama" is the documented placeholder.
    key = (os.environ.get("LLM_API_KEY") or "ollama").strip()
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _client(**kwargs) -> httpx.Client:
    """Factory so tests can swap in ``httpx.MockTransport``."""
    return httpx.Client(timeout=_timeout(), **kwargs)


def _response_formats(schema: Type[BaseModel]):
    name = getattr(schema, "__name__", "response").lower()
    yield {"type": "json_schema",
           "json_schema": {"name": name, "schema": schema.model_json_schema()}}
    yield {"type": "json_object"}
    yield None


def _is_format_rejection(resp: httpx.Response) -> bool:
    if resp.status_code not in (400, 422):
        return False
    body = resp.text.lower()
    return "response_format" in body or "json_schema" in body or "json_object" in body \
        or "format" in body


def generate_json(prompt: str, schema: Type[BaseModel], model: Optional[str] = None,
                  ) -> Tuple[dict, Optional[dict]]:
    """One chat completion that must come back as JSON matching ``schema``.

    Returns ``(parsed_dict, cost_analysis)`` in the exact shape
    ``main._run_gemini_stage`` returns, so the caller does not branch on the
    provider. Raises on HTTP errors, empty bodies and schema violations; the
    retry policy lives in the caller, same as for Gemini.
    """
    import gemini_worker  # local import: keeps this module free of the google SDK

    if _chain_selected():
        return _chain_json(prompt, schema, images=None)

    url = f"{base_url()}/chat/completions"
    model = model or model_name()
    messages = [
        {"role": "system", "content": "You answer with a single JSON object and nothing else."},
        {"role": "user", "content": prompt},
    ]
    last_rejection: Optional[str] = None
    with _client() as client:
        for fmt in _response_formats(schema):
            body = {"model": model, "messages": messages, "temperature": 0.2, "stream": False}
            if fmt is not None:
                body["response_format"] = fmt
            resp = client.post(url, json=body, headers=_headers())
            if fmt is not None and _is_format_rejection(resp):
                # The server does not know this response_format flavour; the
                # next loop iteration asks for a looser one.
                last_rejection = resp.text[:200]
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"LLM server {resp.status_code} from {url}: {resp.text[:300]}")
            data = resp.json()
            break
        else:
            raise RuntimeError(
                f"LLM server rejected every response_format variant: {last_rejection}")

    choices = data.get("choices") or []
    text = ""
    if choices:
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        if isinstance(text, list):  # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    parsed = gemini_worker._parse_json_response_text(text)
    # Validate against the same schema Gemini enforces server-side, so a
    # local model that drops a field fails here with a readable error
    # (retried by the caller) instead of deep inside the clip pipeline.
    validated = schema.model_validate(parsed).model_dump()

    usage = data.get("usage") or {}
    # A hosted endpoint may report what the call cost: xAI as
    # ``cost_in_usd_ticks`` (1e-10 USD), OpenRouter as ``cost`` (USD). A local
    # server reports nothing and costs nothing.
    billed = None
    if usage.get("cost_in_usd_ticks") is not None:
        billed = float(usage["cost_in_usd_ticks"]) * 1e-10
    elif isinstance(usage.get("cost"), (int, float)):
        billed = float(usage["cost"])
    cost = {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "thinking_tokens": 0,
        "input_cost": 0.0,
        "output_cost": 0.0,
        "total_cost": billed or 0.0,
        "model": model,
        "provider": "openai",
        "price_estimated": False,
        "local": billed is None,
    }
    return validated, cost


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _one_call(prov, model, messages, schema):
    """One provider, one JSON answer. Returns (validated, cost) or raises."""
    import gemini_worker
    name, base, key, _, _ = prov
    url = f"{base}/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "User-Agent": "openshorts-runner/1.0"}
    formats = list(_response_formats(schema)) if schema is not None else [{"type": "json_object"}, None]
    last = None
    with _client() as client:
        for fmt in formats:
            body = {"model": model, "messages": messages, "temperature": 0.2, "stream": False}
            if fmt is not None:
                body["response_format"] = fmt
            try:
                resp = client.post(url, json=body, headers=headers)
            except httpx.TimeoutException as e:
                raise RuntimeError(f"{name} timeout: {e}")
            if fmt is not None and _is_format_rejection(resp):
                last = resp.text[:200]
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"{name} {resp.status_code} from {model}: {resp.text[:300]}")
            data = resp.json()
            break
        else:
            raise RuntimeError(f"{name} rejected every response_format variant: {last}")
    choices = data.get("choices") or []
    text = ""
    if choices:
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    parsed = gemini_worker._parse_json_response_text(_strip_think(text))
    if schema is not None:
        parsed = schema.model_validate(parsed).model_dump()
    usage = data.get("usage") or {}
    cost = {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "thinking_tokens": 0, "input_cost": 0.0, "output_cost": 0.0, "total_cost": 0.0,
        "model": model, "provider": name, "price_estimated": False, "local": False,
    }
    return parsed, cost


def _chain_json(prompt, schema, images=None, labels=None):
    """Try NVIDIA, then Groq. Falls through on any error, timeout, rate limit
    or invalid JSON. ``images`` (JPEG bytes) switches to the vision models."""
    content = prompt
    if images:
        import base64
        content = [{"type": "text", "text": prompt}]
        for i, img in enumerate(images):
            if labels and i < len(labels) and labels[i]:
                content.append({"type": "text", "text": str(labels[i])})
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}})
    messages = [
        {"role": "system", "content": "You answer with a single JSON object and nothing else."},
        {"role": "user", "content": content},
    ]
    errors = []
    for prov in chain():
        model = prov[4] if images else prov[3]
        try:
            parsed, cost = _one_call(prov, model, messages, schema)
            print(f"   [llm] answered by {prov[0]} ({model})")
            return parsed, cost
        except Exception as e:
            errors.append(f"{prov[0]}: {type(e).__name__}: {str(e)[:200]}")
            print(f"   [llm] {prov[0]} ({model}) failed: {str(e)[:200]}")
    raise RuntimeError("all LLM providers failed: " + " | ".join(errors))


def generate_vision_json(prompt: str, images, schema: Optional[Type[BaseModel]] = None,
                         labels=None) -> dict:
    """Frame-based JSON call on NVIDIA vision, falling back to Groq vision."""
    return _chain_json(prompt, schema, images=list(images), labels=labels)[0]
