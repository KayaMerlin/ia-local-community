"""Opt-in BYOK (Bring Your Own Key) cloud API client for IA-Local-Community v1.1.

Strict privacy and security invariants:
- Offline by default: every network call requires explicit allow_cloud=True.
- Zero secrets on disk: API keys are read exclusively from shell environment variables.
- HTTPS allowlist only: only pre-registered official provider endpoints are contacted,
  with HTTP redirects disabled to prevent SSRF or credential leakage.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

USER_AGENT = "ia-local-community/1.1"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Official HTTPS endpoints, env var names, and approximate USD per 1M tokens (input, output)
CLOUD_PROVIDERS: dict[str, dict[str, Any]] = {
    "openai": {
        "id": "openai",
        "name": "OpenAI",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "default_image_model": "gpt-image-1",
        "capabilities": ["chat", "stream", "vision", "image"],
        "pricing_per_1m": (0.15, 0.60),
    },
    "openrouter": {
        "id": "openrouter",
        "name": "OpenRouter",
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "env_var": "OPENROUTER_API_KEY",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "capabilities": ["chat", "stream", "vision"],
        "pricing_per_1m": (0.0, 0.0),
    },
    "groq": {
        "id": "groq",
        "name": "Groq",
        "protocol": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "env_var": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "capabilities": ["chat", "stream", "vision"],
        "pricing_per_1m": (0.59, 0.79),
    },
    "deepseek": {
        "id": "deepseek",
        "name": "DeepSeek",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "env_var": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "capabilities": ["chat", "stream"],
        "pricing_per_1m": (0.27, 1.10),
    },
    "gemini": {
        "id": "gemini",
        "name": "Google Gemini",
        "protocol": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_var": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
        "capabilities": ["chat", "stream", "vision"],
        "pricing_per_1m": (0.15, 0.60),
    },
    "anthropic": {
        "id": "anthropic",
        "name": "Anthropic Claude",
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "env_var": "ANTHROPIC_API_KEY",
        "default_model": "claude-3-5-haiku-latest",
        "capabilities": ["chat", "stream", "vision"],
        "pricing_per_1m": (0.80, 4.00),
    },
    "huggingface": {
        "id": "huggingface",
        "name": "Hugging Face Inference",
        "protocol": "hf-image",
        "base_url": "https://router.huggingface.co/hf-inference/models",
        "env_var": "HF_TOKEN",
        "default_model": "black-forest-labs/FLUX.1-schnell",
        "default_image_model": "black-forest-labs/FLUX.1-schnell",
        "capabilities": ["image"],
        "pricing_per_1m": (0.0, 0.0),
    },
}


def list_providers() -> list[dict[str, Any]]:
    """Return registered cloud providers with env-var readiness (never exposing key values)."""
    items: list[dict[str, Any]] = []
    for pid, spec in CLOUD_PROVIDERS.items():
        items.append({
            "id": pid,
            "name": spec["name"],
            "protocol": spec["protocol"],
            "env_var": spec["env_var"],
            "configured": bool(os.environ.get(spec["env_var"], "").strip()),
            "default_model": spec["default_model"],
            "capabilities": list(spec["capabilities"]),
        })
    return items


def _require_cloud(provider: str, allow_cloud: bool) -> tuple[dict[str, Any], str]:
    if not allow_cloud:
        raise PermissionError(
            "Cloud API access is disabled by default (local-first privacy). "
            "Pass --allow-cloud (or enable Cloud BYOK in Web Studio) to explicitly send requests."
        )
    pid = str(provider or "").strip().lower()
    spec = CLOUD_PROVIDERS.get(pid)
    if spec is None:
        raise ValueError(f"Unsupported cloud provider '{provider}'. Choose: {', '.join(sorted(CLOUD_PROVIDERS))}")
    env_var = spec["env_var"]
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise ValueError(
            f"Missing environment variable {env_var} for cloud provider '{pid}'. "
            "Set it in your shell (keys are never saved in config.json)."
        )
    return spec, key


def estimate_cost_usd(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    spec = CLOUD_PROVIDERS.get(provider, {})
    in_rate, out_rate = spec.get("pricing_per_1m", (0.0, 0.0))
    cost = (max(0, int(prompt_tokens)) * in_rate + max(0, int(completion_tokens)) * out_rate) / 1_000_000.0
    return round(cost, 6)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _open_https(req: Request, timeout: int = 120):
    if not req.full_url.startswith("https://"):
        raise ValueError("Cloud requests must strictly use HTTPS.")
    return build_opener(_NoRedirect()).open(req, timeout=timeout)


def _format_openai_messages(
    messages: list[dict[str, str]],
    image_base64: str | None = None,
    image_mime: str = "image/png",
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "")
        if image_base64 and idx == last_user_idx:
            formatted.append({
                "role": role,
                "content": [
                    {"type": "text", "text": content},
                    {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_base64}"}},
                ],
            })
        else:
            formatted.append({"role": role, "content": content})
    return formatted


def _format_gemini_payload(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    image_base64: str | None = None,
    image_mime: str = "image/png",
) -> dict[str, Any]:
    system_parts: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []
    last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "user")
        text = str(msg.get("content") or "")
        if role == "system":
            if text:
                system_parts.append({"text": text})
            continue
        parts: list[dict[str, Any]] = [{"text": text}]
        if image_base64 and idx == last_user_idx:
            parts.append({"inline_data": {"mime_type": image_mime, "data": image_base64}})
        contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})
    payload: dict[str, Any] = {
        "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
        "generationConfig": {"temperature": float(temperature), "maxOutputTokens": int(max_tokens)},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    return payload


def _format_anthropic_payload(
    messages: list[dict[str, str]],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    stream: bool,
    image_base64: str | None = None,
    image_mime: str = "image/png",
) -> dict[str, Any]:
    system_chunks: list[str] = []
    out_msgs: list[dict[str, Any]] = []
    last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "user")
        text = str(msg.get("content") or "")
        if role == "system":
            if text:
                system_chunks.append(text)
            continue
        if image_base64 and idx == last_user_idx:
            out_msgs.append({
                "role": role,
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": image_mime, "data": image_base64}},
                    {"type": "text", "text": text},
                ],
            })
        else:
            out_msgs.append({"role": role, "content": text})
    payload: dict[str, Any] = {
        "model": model,
        "messages": out_msgs,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": bool(stream),
    }
    if system_chunks:
        payload["system"] = "\n\n".join(system_chunks)
    return payload


def chat_cloud(
    messages: list[dict[str, str]],
    *,
    provider: str,
    model: str | None = None,
    allow_cloud: bool = False,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    image_base64: str | None = None,
    image_mime: str = "image/png",
    timeout: int = 120,
) -> dict[str, Any]:
    """Run one non-streaming chat/vision turn against an explicitly selected cloud provider."""
    spec, api_key = _require_cloud(provider, allow_cloud)
    if "chat" not in spec["capabilities"]:
        raise ValueError(f"Cloud provider '{spec['id']}' does not support chat.")
    if image_base64 and "vision" not in spec["capabilities"]:
        raise ValueError(f"Cloud provider '{spec['id']}' does not support vision inputs.")
    selected_model = (model or "").strip() or spec["default_model"]
    started = time.monotonic()

    prompt_tokens = 0
    completion_tokens = 0
    content = ""

    try:
        if spec["protocol"] == "openai":
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            }
            if spec["id"] == "openrouter":
                headers["X-Title"] = "IA-Local-Community"
            body = {
                "model": selected_model,
                "messages": _format_openai_messages(messages, image_base64=image_base64, image_mime=image_mime),
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "stream": False,
            }
            req = Request(spec["base_url"] + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                data = json.loads(resp.read(4_000_000).decode("utf-8"))
            choices = data.get("choices") or []
            content = str(((choices[0].get("message") or {}).get("content") or "") if choices else "").strip()
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
        elif spec["protocol"] == "gemini":
            url = f"{spec['base_url']}/models/{quote(selected_model, safe='')}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
                "User-Agent": USER_AGENT,
            }
            body = _format_gemini_payload(
                messages, temperature=temperature, max_tokens=max_tokens, image_base64=image_base64, image_mime=image_mime,
            )
            req = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                data = json.loads(resp.read(4_000_000).decode("utf-8"))
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            content = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
            meta = data.get("usageMetadata") or {}
            prompt_tokens = int(meta.get("promptTokenCount") or 0)
            completion_tokens = int(meta.get("candidatesTokenCount") or 0)
        elif spec["protocol"] == "anthropic":
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "User-Agent": USER_AGENT,
            }
            body = _format_anthropic_payload(
                messages, model=selected_model, temperature=temperature, max_tokens=max_tokens,
                stream=False, image_base64=image_base64, image_mime=image_mime,
            )
            req = Request(spec["base_url"] + "/messages", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                data = json.loads(resp.read(4_000_000).decode("utf-8"))
            blocks = data.get("content") or []
            content = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("input_tokens") or 0)
            completion_tokens = int(usage.get("output_tokens") or 0)
        else:
            raise ValueError(f"Unsupported chat protocol for provider '{spec['id']}'.")
    except HTTPError as exc:
        err_body = exc.read(8192).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Cloud provider '{spec['id']}' HTTP {exc.code}: {err_body or exc.reason}") from exc

    if prompt_tokens <= 0:
        prompt_tokens = _estimate_tokens(" ".join(str(m.get("content") or "") for m in messages))
    if completion_tokens <= 0:
        completion_tokens = _estimate_tokens(content)
    elapsed = round(time.monotonic() - started, 3)
    tps = round(completion_tokens / elapsed, 2) if completion_tokens > 0 and elapsed > 0 else 0.0
    return {
        "backend": f"cloud:{spec['id']}",
        "provider": spec["id"],
        "model": selected_model,
        "content": content,
        "prompt_tokens": prompt_tokens,
        "eval_count": completion_tokens,
        "estimated_usd": estimate_cost_usd(spec["id"], prompt_tokens, completion_tokens),
        "elapsed_seconds": elapsed,
        "tokens_per_sec": tps,
        "used_cloud": True,
        "relayed_vram": False,
    }


def stream_chat_cloud(
    messages: list[dict[str, str]],
    *,
    provider: str,
    model: str | None = None,
    allow_cloud: bool = False,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    timeout: int = 120,
) -> Iterator[dict[str, Any]]:
    """Stream SSE token deltas live from OpenAI-compatible, Gemini, or Anthropic APIs."""
    spec, api_key = _require_cloud(provider, allow_cloud)
    if "stream" not in spec["capabilities"]:
        raise ValueError(f"Cloud provider '{spec['id']}' does not support streaming chat.")
    selected_model = (model or "").strip() or spec["default_model"]
    started = time.monotonic()
    chunks: list[str] = []
    prompt_tokens = _estimate_tokens(" ".join(str(m.get("content") or "") for m in messages))
    completion_tokens = 0

    try:
        if spec["protocol"] == "openai":
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            }
            if spec["id"] == "openrouter":
                headers["X-Title"] = "IA-Local-Community"
            body = {
                "model": selected_model,
                "messages": _format_openai_messages(messages),
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "stream": True,
            }
            req = Request(spec["base_url"] + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        evt = json.loads(data_str)
                    except ValueError:
                        continue
                    choices = evt.get("choices") or []
                    delta = str(((choices[0].get("delta") or {}).get("content") or "") if choices else "")
                    if delta:
                        chunks.append(delta)
                        completion_tokens += 1
                        yield {"delta": delta, "done": False, "backend": f"cloud:{spec['id']}", "model": selected_model, "used_cloud": True}
                    usage = evt.get("usage") or {}
                    if usage.get("prompt_tokens"):
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
        elif spec["protocol"] == "gemini":
            url = f"{spec['base_url']}/models/{quote(selected_model, safe='')}:streamGenerateContent?alt=sse"
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "x-goog-api-key": api_key,
                "User-Agent": USER_AGENT,
            }
            body = _format_gemini_payload(messages, temperature=temperature, max_tokens=max_tokens)
            req = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    try:
                        evt = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    cands = evt.get("candidates") or []
                    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                    delta = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
                    if delta:
                        chunks.append(delta)
                        completion_tokens += _estimate_tokens(delta)
                        yield {"delta": delta, "done": False, "backend": f"cloud:{spec['id']}", "model": selected_model, "used_cloud": True}
                    meta = evt.get("usageMetadata") or {}
                    if meta.get("promptTokenCount"):
                        prompt_tokens = int(meta["promptTokenCount"])
                    if meta.get("candidatesTokenCount"):
                        completion_tokens = int(meta["candidatesTokenCount"])
        elif spec["protocol"] == "anthropic":
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "User-Agent": USER_AGENT,
            }
            body = _format_anthropic_payload(
                messages, model=selected_model, temperature=temperature, max_tokens=max_tokens, stream=True,
            )
            req = Request(spec["base_url"] + "/messages", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    try:
                        evt = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if evt.get("type") == "content_block_delta":
                        delta = str((evt.get("delta") or {}).get("text") or "")
                        if delta:
                            chunks.append(delta)
                            completion_tokens += 1
                            yield {"delta": delta, "done": False, "backend": f"cloud:{spec['id']}", "model": selected_model, "used_cloud": True}
                    elif evt.get("type") == "message_delta":
                        usage = evt.get("usage") or {}
                        if usage.get("output_tokens"):
                            completion_tokens = int(usage["output_tokens"])
    except HTTPError as exc:
        err_body = exc.read(8192).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Cloud stream '{spec['id']}' HTTP {exc.code}: {err_body or exc.reason}") from exc

    full = "".join(chunks).strip()
    if completion_tokens <= 0:
        completion_tokens = _estimate_tokens(full)
    elapsed = round(time.monotonic() - started, 3)
    tps = round(completion_tokens / elapsed, 2) if completion_tokens > 0 and elapsed > 0 else 0.0
    yield {
        "delta": "",
        "done": True,
        "backend": f"cloud:{spec['id']}",
        "provider": spec["id"],
        "model": selected_model,
        "content": full,
        "prompt_tokens": prompt_tokens,
        "eval_count": completion_tokens,
        "estimated_usd": estimate_cost_usd(spec["id"], prompt_tokens, completion_tokens),
        "elapsed_seconds": elapsed,
        "tokens_per_sec": tps,
        "used_cloud": True,
        "relayed_vram": False,
    }


def generate_image_cloud(
    prompt: str,
    *,
    provider: str = "huggingface",
    model: str | None = None,
    allow_cloud: bool = False,
    negative: str = "",
    width: int = 1024,
    height: int = 1024,
    output_path: Path | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Generate an image via opt-in Hugging Face Inference Router or OpenAI Images API."""
    spec, api_key = _require_cloud(provider, allow_cloud)
    if "image" not in spec["capabilities"]:
        raise ValueError(f"Cloud provider '{spec['id']}' does not support image generation.")
    if not prompt.strip():
        raise ValueError("Provide an image prompt.")
    selected_model = (model or "").strip() or spec.get("default_image_model") or spec["default_model"]
    started = time.monotonic()

    try:
        if spec["protocol"] == "hf-image":
            url = f"{spec['base_url']}/{quote(selected_model, safe='/')}"
            headers = {
                "Content-Type": "application/json",
                "Accept": "image/png",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            }
            params: dict[str, Any] = {"width": int(width), "height": int(height)}
            if negative.strip():
                params["negative_prompt"] = negative.strip()
            body = {"inputs": prompt.strip(), "parameters": params}
            req = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                img_bytes = resp.read(25_000_000)
                ctype = resp.headers.get("Content-Type", "image/png").split(";")[0].strip()
            est_usd = 0.0
        elif spec["protocol"] == "openai":
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            }
            size_str = f"{int(width)}x{int(height)}"
            body = {"model": selected_model, "prompt": prompt.strip(), "size": size_str, "response_format": "b64_json"}
            req = Request(spec["base_url"] + "/images/generations", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with _open_https(req, timeout=timeout) as resp:
                data = json.loads(resp.read(30_000_000).decode("utf-8"))
            first = (data.get("data") or [{}])[0]
            b64 = str(first.get("b64_json") or "")
            if not b64:
                raise ValueError("OpenAI image response did not include b64_json image bytes.")
            img_bytes = base64.b64decode(b64)
            ctype = "image/png"
            est_usd = 0.04
        else:
            raise ValueError(f"Unsupported cloud image protocol for '{spec['id']}'.")
    except HTTPError as exc:
        err_body = exc.read(8192).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Cloud image '{spec['id']}' HTTP {exc.code}: {err_body or exc.reason}") from exc

    saved_path = None
    if output_path is not None:
        target = output_path.expanduser().resolve()
        if target.exists():
            raise FileExistsError(f"Output file already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(img_bytes)
        saved_path = str(target)

    return {
        "provider": spec["id"],
        "model": selected_model,
        "content_type": ctype,
        "bytes_len": len(img_bytes),
        "data_base64": base64.b64encode(img_bytes).decode("ascii"),
        "saved_local": saved_path,
        "estimated_usd": est_usd,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "used_cloud": True,
    }
