"""Loopback-only local LLM client (Ollama + OpenAI-compatible servers) with VRAM relay and prompt tools."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Iterator
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import config_store

MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]*\Z")
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback_url(env_key: str, default: str, cfg_key: str | None = None) -> str:
    raw_env = os.environ.get(env_key, "").strip()
    if raw_env:
        url = raw_env.rstrip("/")
    elif cfg_key:
        url = str(config_store.get_setting(cfg_key, default=default) or default).rstrip("/")
    else:
        url = default.rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in LOOPBACK_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{env_key}: expected a loopback HTTP URL with no path or credentials.")
    _ = parsed.port
    return url


def ollama_url() -> str:
    return _loopback_url("IA_OLLAMA_URL", "http://127.0.0.1:11434", "ollama_url")


def openai_url() -> str:
    """Loopback OpenAI-compatible server URL (llama.cpp llama-server, LM Studio, vLLM)."""
    return _loopback_url("IA_OPENAI_URL", "http://127.0.0.1:8081", "openai_url")


def comfyui_url() -> str:
    return _loopback_url("IA_COMFYUI_URL", "http://127.0.0.1:8188", "comfyui_url")


def _http_json(base: str, path: str, payload: dict[str, Any] | None = None, timeout: int = 120) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(req, timeout=timeout) as response:
            raw = response.read(4_000_000)
        return json.loads(raw.decode("utf-8")) if raw else {}
    except HTTPError as exc:
        body = exc.read(16_384).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Local LLM HTTP {exc.code} on {path}: {body or exc.reason}") from exc


def unload_ollama_models() -> list[str]:
    """VRAM Relay (LLM -> ComfyUI): unload all models currently resident in Ollama VRAM."""
    unloaded: list[str] = []
    try:
        ps = _http_json(ollama_url(), "/api/ps", timeout=5)
    except (OSError, ValueError):
        return unloaded
    for entry in ps.get("models") or []:
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        try:
            _http_json(ollama_url(), "/api/generate", {"model": name, "keep_alive": 0, "stream": False}, timeout=15)
            unloaded.append(name)
        except (OSError, ValueError):
            continue
    return unloaded


def release_comfyui_for_llm() -> bool:
    """VRAM Relay (ComfyUI -> LLM): unload models & free cache in ComfyUI before LLM inference."""
    try:
        _http_json(comfyui_url(), "/free", {"unload_models": True, "free_memory": True}, timeout=5)
        return True
    except (OSError, ValueError):
        return False


def list_models(backend: str = "ollama") -> list[str]:
    if backend == "ollama":
        data = _http_json(ollama_url(), "/api/tags", timeout=5)
        return [str(item["name"]) for item in data.get("models") or [] if item.get("name")]
    if backend == "openai":
        data = _http_json(openai_url(), "/v1/models", timeout=5)
        return [str(item["id"]) for item in data.get("data") or [] if item.get("id")]
    raise ValueError(f"Unsupported LLM backend: {backend}")


def pick_default_model(backend: str = "ollama") -> str:
    installed = list_models(backend)
    if not installed:
        hint = "python community.py models ollama-pull qwen3:1.7b" if backend == "ollama" else "start your loopback OpenAI-compatible server"
        raise ValueError(f"No models available on local '{backend}' backend. First run: {hint}")
    return installed[0]


def resolve_backend(backend: str = "auto") -> str:
    if backend in {"ollama", "openai"}:
        return backend
    if backend != "auto":
        raise ValueError("Backend must be 'auto', 'ollama', or 'openai'.")
    preferred = str(config_store.get_setting("default_llm_backend", default="auto") or "auto")
    order = ["openai", "ollama"] if preferred == "openai" else ["ollama", "openai"]
    for candidate in order:
        try:
            if list_models(candidate):
                return candidate
        except (OSError, ValueError):
            continue
    return order[0]


def _normalize_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if not messages or not isinstance(messages, list):
        raise ValueError("Provide at least one chat message.")
    clean_messages = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "").strip()
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Invalid message role: {role}")
        if content:
            clean_messages.append({"role": role, "content": content})
    if not clean_messages:
        raise ValueError("Chat messages cannot all be empty.")
    return clean_messages


def chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    *,
    backend: str = "ollama",
    temperature: float = 0.7,
    num_ctx: int | None = None,
    max_tokens: int = 1024,
    relay_vram: bool = False,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run a chat turn against loopback Ollama or OpenAI-compatible server (llama-server/LM Studio)."""
    resolved_backend = resolve_backend(backend)
    clean_messages = _normalize_messages(messages)

    selected = model or str(config_store.get_setting("default_llm_model", default="") or "") or pick_default_model(resolved_backend)
    if not MODEL_RE.fullmatch(selected):
        raise ValueError("Invalid local LLM model identifier.")

    relayed = release_comfyui_for_llm() if relay_vram else False
    started = time.monotonic()

    if resolved_backend == "ollama":
        options: dict[str, Any] = {"temperature": float(temperature), "num_predict": int(max_tokens)}
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        reply = _http_json(
            ollama_url(),
            "/api/chat",
            {"model": selected, "messages": clean_messages, "stream": False, "options": options},
            timeout=timeout,
        )
        content = str((reply.get("message") or {}).get("content") or "").strip()
        eval_count = int(reply.get("eval_count") or 0)
    else:
        reply = _http_json(
            openai_url(),
            "/v1/chat/completions",
            {
                "model": selected,
                "messages": clean_messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "stream": False,
            },
            timeout=timeout,
        )
        choices = reply.get("choices") or []
        content = str(((choices[0].get("message") or {}).get("content") or "") if choices else "").strip()
        eval_count = int((reply.get("usage") or {}).get("completion_tokens") or 0)

    elapsed = round(time.monotonic() - started, 3)
    tps = round(eval_count / elapsed, 2) if eval_count > 0 and elapsed > 0 else 0.0
    return {
        "backend": resolved_backend,
        "model": selected,
        "content": content,
        "eval_count": eval_count,
        "elapsed_seconds": elapsed,
        "tokens_per_sec": tps,
        "relayed_vram": relayed,
    }


def stream_chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    *,
    backend: str = "ollama",
    temperature: float = 0.7,
    num_ctx: int | None = None,
    max_tokens: int = 1024,
    relay_vram: bool = False,
    timeout: int = 180,
) -> Iterator[dict[str, Any]]:
    """Stream token deltas live from loopback Ollama NDJSON or OpenAI-compatible SSE."""
    resolved_backend = resolve_backend(backend)
    clean_messages = _normalize_messages(messages)
    selected = model or str(config_store.get_setting("default_llm_model", default="") or "") or pick_default_model(resolved_backend)
    if not MODEL_RE.fullmatch(selected):
        raise ValueError("Invalid local LLM model identifier.")

    relayed = release_comfyui_for_llm() if relay_vram else False
    started = time.monotonic()
    full_chunks: list[str] = []
    eval_count = 0

    if resolved_backend == "ollama":
        options: dict[str, Any] = {"temperature": float(temperature), "num_predict": int(max_tokens)}
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        payload = {"model": selected, "messages": clean_messages, "stream": True, "options": options}
        req = Request(
            ollama_url() + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with build_opener(ProxyHandler({}), _NoRedirect()).open(req, timeout=timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise ValueError(f"Ollama stream error: {event['error']}")
                    delta = str((event.get("message") or {}).get("content") or "")
                    if delta:
                        full_chunks.append(delta)
                        yield {"delta": delta, "done": False, "backend": resolved_backend, "model": selected}
                    if event.get("done"):
                        eval_count = int(event.get("eval_count") or len(full_chunks))
                        break
        except HTTPError as exc:
            body = exc.read(16_384).decode("utf-8", errors="replace").strip()
            raise ValueError(f"Local LLM HTTP {exc.code} on /api/chat: {body or exc.reason}") from exc
    else:
        payload = {
            "model": selected,
            "messages": clean_messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        req = Request(
            openai_url() + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            with build_opener(ProxyHandler({}), _NoRedirect()).open(req, timeout=timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except ValueError:
                            continue
                        choices = event.get("choices") or []
                        delta = str(((choices[0].get("delta") or {}).get("content") or "") if choices else "")
                        if delta:
                            full_chunks.append(delta)
                            eval_count += 1
                            yield {"delta": delta, "done": False, "backend": resolved_backend, "model": selected}
                        usage = event.get("usage") or {}
                        if usage.get("completion_tokens"):
                            eval_count = int(usage["completion_tokens"])
        except HTTPError as exc:
            body = exc.read(16_384).decode("utf-8", errors="replace").strip()
            raise ValueError(f"Local LLM HTTP {exc.code} on /v1/chat/completions: {body or exc.reason}") from exc

    elapsed = round(time.monotonic() - started, 3)
    tps = round(eval_count / elapsed, 2) if eval_count > 0 and elapsed > 0 else 0.0
    yield {
        "delta": "",
        "done": True,
        "backend": resolved_backend,
        "model": selected,
        "content": "".join(full_chunks).strip(),
        "eval_count": eval_count,
        "elapsed_seconds": elapsed,
        "tokens_per_sec": tps,
        "relayed_vram": relayed,
    }


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def enhance_prompt(
    idea: str,
    *,
    mode: str = "image",
    style: str = "cinematic",
    model: str | None = None,
    backend: str = "ollama",
    relay_vram: bool = False,
) -> dict[str, Any]:
    """Use a local LLM to expand a short PT-BR/EN idea into a rich English positive + negative prompt."""
    if not idea.strip():
        raise ValueError("Provide a short idea or prompt to enhance.")
    if mode not in {"image", "video"}:
        raise ValueError("Mode must be 'image' or 'video'.")

    system = (
        "You are an expert prompt engineer for local Stable Diffusion, SDXL, Flux, Wan 2.1, and LTX-Video. "
        "Convert the user's idea (in any language) into a vivid, detailed English prompt. "
        "For video, include clear subject motion and camera movement. "
        'Reply ONLY as valid JSON with keys "positive" and "negative". No markdown fences.'
    )
    user = f"Mode: {mode}\nStyle: {style}\nIdea: {idea.strip()}"
    result = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        backend=backend,
        temperature=0.6,
        max_tokens=400,
        relay_vram=relay_vram,
    )
    cleaned = _strip_think_tags(result["content"])
    positive = cleaned
    negative = "blurry, low quality, deformed, watermark, text, artifacts"

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict) and str(parsed.get("positive") or "").strip():
                positive = str(parsed["positive"]).strip()
                if str(parsed.get("negative") or "").strip():
                    negative = str(parsed["negative"]).strip()
        except ValueError:
            pass

    return {
        "positive": positive,
        "negative": negative,
        "mode": mode,
        "style": style,
        "model": result["model"],
        "backend": result["backend"],
        "elapsed_seconds": result["elapsed_seconds"],
    }


def expand_storyboard(
    idea: str,
    frames: int = 4,
    *,
    style: str = "cinematic",
    model: str | None = None,
    backend: str = "ollama",
    relay_vram: bool = False,
) -> dict[str, Any]:
    """Expand one concept into N sequential scene prompts for continuous Img2Img chaining."""
    if not idea.strip():
        raise ValueError("Provide a story idea.")
    count = max(2, min(int(frames), 20))
    system = (
        f"You are a storyboard writer for continuous image-to-image generation. "
        f"Write exactly {count} sequential visual scene prompts in English, keeping the same main subject, "
        f"palette, and lighting while progressing the action smoothly across frames. "
        'Reply ONLY as a JSON array of strings, e.g. ["scene 1...", "scene 2..."].'
    )
    user = f"Style: {style}\nFrames: {count}\nStory idea: {idea.strip()}"
    result = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        backend=backend,
        temperature=0.65,
        max_tokens=900,
        relay_vram=relay_vram,
    )
    cleaned = _strip_think_tags(result["content"])
    scenes: list[str] = []
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                scenes = [str(item).strip() for item in parsed if str(item).strip()]
        except ValueError:
            pass
    if not scenes:
        scenes = [line.lstrip("0123456789.-) ").strip() for line in cleaned.splitlines() if line.strip()]
    if not scenes:
        scenes = [f"{idea.strip()}, {style}, frame {i + 1} of {count}" for i in range(count)]
    while len(scenes) < count:
        scenes.append(scenes[-1])
    return {
        "prompts": scenes[:count],
        "model": result["model"],
        "backend": result["backend"],
        "elapsed_seconds": result["elapsed_seconds"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local loopback LLM client (Ollama & OpenAI-compatible).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chat = sub.add_parser("chat", help="Send a prompt to a local LLM.")
    p_chat.add_argument("prompt")
    p_chat.add_argument("--model")
    p_chat.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    p_chat.add_argument("--system", default="")
    p_chat.add_argument("--temperature", type=float, default=0.7)
    p_chat.add_argument("--relay-vram", action="store_true", help="Free ComfyUI VRAM before LLM call.")
    p_chat.add_argument("--json", action="store_true")

    p_enh = sub.add_parser("enhance", help="Expand a short idea into an optimized image/video prompt.")
    p_enh.add_argument("idea")
    p_enh.add_argument("--mode", choices=["image", "video"], default="image")
    p_enh.add_argument("--style", default="cinematic")
    p_enh.add_argument("--model")
    p_enh.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    p_enh.add_argument("--relay-vram", action="store_true")

    p_mod = sub.add_parser("models", help="List available models on Ollama or OpenAI-compatible loopback server.")
    p_mod.add_argument("--backend", choices=["ollama", "openai"], default="ollama")

    sub.add_parser("unload-ollama", help="Unload all Ollama models from VRAM (VRAM relay).")

    args = parser.parse_args(argv)
    try:
        if args.command == "chat":
            msgs = ([{"role": "system", "content": args.system}] if args.system else []) + [
                {"role": "user", "content": args.prompt}
            ]
            out = chat(msgs, model=args.model, backend=args.backend, temperature=args.temperature, relay_vram=args.relay_vram)
            print(json.dumps(out, indent=2, ensure_ascii=False) if args.json else out["content"])
        elif args.command == "enhance":
            out = enhance_prompt(args.idea, mode=args.mode, style=args.style, model=args.model, backend=args.backend, relay_vram=args.relay_vram)
            print(json.dumps(out, indent=2, ensure_ascii=False))
        elif args.command == "models":
            for name in list_models(args.backend):
                print(name)
        elif args.command == "unload-ollama":
            unloaded = unload_ollama_models()
            print(json.dumps({"unloaded": unloaded}, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
