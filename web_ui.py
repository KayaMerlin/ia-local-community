"""Zero-dependency loopback Web Studio v1.1.0 for IA-Local-Community (Local-First + Opt-in BYOK Cloud + OpenAI Gateway)."""
from __future__ import annotations

import argparse
import base64
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
import uuid
import webbrowser

import benchmark
import cloud_client
import community
import config_store
import hardware
import history_store
import llm_client
import model_registry
import modelpacks
import pipelines
import presets
import tts_local
import workflows

VERSION = community.VERSION
ALLOWED_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_JSON_BODY = 20 * 1024 * 1024


class JobStore:
    """Thread-safe in-memory tracker for downloads, pulls, continuous images, video, workflows, and pipelines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def start(self, kind: str, title: str, target: Callable[[Callable[[dict[str, Any]], None]], Any]) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        record: dict[str, Any] = {
            "id": job_id,
            "kind": kind,
            "title": title,
            "status": "running",
            "percent": 0.0,
            "message": "Starting...",
            "started_at": time.time(),
            "finished_at": None,
            "result": None,
            "error": None,
            "events": [],
        }
        with self._lock:
            self._jobs[job_id] = record

        def update(patch: dict[str, Any]) -> None:
            with self._lock:
                job = self._jobs[job_id]
                for key in ("percent", "message", "status", "result"):
                    if key in patch:
                        job[key] = patch[key]
                if "event" in patch:
                    job["events"].append(patch["event"])
                    if len(job["events"]) > 60:
                        job["events"] = job["events"][-60:]

        def runner() -> None:
            try:
                res = target(update)
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "completed"
                    job["percent"] = 100.0
                    job["result"] = res
                    job["finished_at"] = time.time()
                    if job["message"] == "Starting...":
                        job["message"] = "Completed"
            except Exception as exc:
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "failed"
                    job["error"] = str(exc)
                    job["message"] = f"Error: {exc}"
                    job["finished_at"] = time.time()

        threading.Thread(target=runner, daemon=True).start()
        return dict(record)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j["started_at"], reverse=True)
            return [dict(item) for item in items[:limit]]


def _build_video_graph_from_payload(body: dict[str, Any]) -> tuple[dict[str, Any], int, dict[str, Any]]:
    backend = str(body.get("backend") or "wan")
    prompt = str(body.get("prompt") or "").strip()
    negative = str(body.get("negative") or "")
    seed = int(body.get("seed", 42))
    reference = (str(body.get("reference") or "").strip() or None)
    clip_device = str(body.get("clip_device") or "cpu")
    tiled_vae = bool(body.get("tiled_vae", True))

    if backend == "wan":
        graph = community.wan_video_graph(
            prompt, seed, negative=negative, reference=reference,
            width=int(body.get("width") or 640), height=int(body.get("height") or 384),
            length=int(body.get("frames") or 33), steps=int(body.get("steps") or 20),
            cfg=float(body.get("cfg") or 6.0), sampler=str(body.get("sampler") or "uni_pc"),
            scheduler=str(body.get("scheduler") or "simple"), fps=int(body.get("fps") or 16),
            loader=str(body.get("loader") or "unet"),
            unet_name=str(body.get("unet") or "wan2.1_t2v_1.3B_fp16.safetensors"),
            clip_name=str(body.get("clip") or "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
            vae_name=str(body.get("vae") or "wan_2.1_vae.safetensors"),
            clip_device=clip_device, tiled_vae=tiled_vae,
        )
        return graph, 3500, {"backend": "wan", "pack": "wan21-t2v-1.3b"}
    if backend == "ltxv":
        graph = community.ltxv_video_graph(
            prompt, seed, negative=negative, reference=reference,
            width=int(body.get("width") or 512), height=int(body.get("height") or 320),
            length=int(body.get("frames") or 25), steps=int(body.get("steps") or 8),
            cfg=float(body.get("cfg") or 1.0), sampler=str(body.get("sampler") or "euler"),
            fps=int(body.get("fps") or 24),
            checkpoint=str(body.get("checkpoint") or "ltxv-2b-0.9.8-distilled-fp8.safetensors"),
            clip_name=str(body.get("clip") or "t5xxl_fp8_e4m3fn_scaled.safetensors"),
            clip_device=clip_device, tiled_vae=tiled_vae,
        )
        return graph, 3500, {"backend": "ltxv", "pack": "ltxv-2b-distilled-fp8"}
    if backend == "minimax-h3":
        graph = community.video_graph(
            prompt, seed, reference,
            width=int(body.get("width") or 320), height=int(body.get("height") or 192),
            length=int(body.get("frames") or 22), steps=int(body.get("steps") or 4),
            sampler=str(body.get("sampler") or "res_multistep"), scheduler=str(body.get("scheduler") or "beta"),
            loader=str(body.get("loader") or "gguf"),
            unet_name=str(body.get("unet") or "Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf"),
            clip_name=str(body.get("clip") or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            clip_device=clip_device, tiled_vae=tiled_vae, fps=int(body.get("fps") or 24),
        )
        return graph, 10240, {"backend": "minimax-h3", "pack": "minimax-h3-singularity-v2-q3"}
    if backend == "sequence":
        ckpt = str(body.get("checkpoint") or "v1-5-pruned-emaonly-fp16.safetensors")
        graph = community.image_graph(
            ckpt, prompt, seed, width=int(body.get("width") or 512), height=int(body.get("height") or 320),
            negative=negative, steps=int(body.get("steps") or 15), cfg=float(body.get("cfg") or 6.0),
            tiled_vae=tiled_vae,
        )
        return graph, 2200, {"backend": "sequence", "pack": "sd15-base"}
    raise ValueError(f"Unsupported video backend: {backend}")


def render_html(token: str) -> str:
    return HTML_TEMPLATE.replace("__COMMUNITY_TOKEN__", token).replace("__VERSION__", VERSION)


def make_handler(
    token: str,
    jobs: JobStore,
    hist: history_store.HistoryStore | None = None,
) -> type[BaseHTTPRequestHandler]:
    html_bytes = render_html(token).encode("utf-8")
    store = hist or history_store.HistoryStore()

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def _send_json(self, status: int, payload: Any) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, encoded, "application/json; charset=utf-8")

        def _is_authorized(self) -> bool:
            if self.headers.get("X-Community-Token") == token:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            return auth == f"Bearer {token}"

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length < 0 or length > MAX_JSON_BODY:
                raise ValueError("Request payload size out of bounds.")
            # Always drain small request bodies before replying 403 to avoid TCP RST on Windows.
            raw = self.rfile.read(length) if length else b"{}"
            if not self._is_authorized():
                raise PermissionError("Missing or invalid local session token.")
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path in {"/", "/index.html"}:
                    self._send_bytes(HTTPStatus.OK, html_bytes, "text/html; charset=utf-8")
                    return
                if path == "/api/health":
                    comfy_stats = None
                    queue_info = {"running": 0, "pending": 0}
                    services = community.service_statuses()
                    if services["images"]["reachable"]:
                        try:
                            comfy_stats = community.read_json("images", "/system_stats", timeout=3)
                        except (OSError, ValueError):
                            comfy_stats = None
                        try:
                            queue_info = community.comfyui_queue_summary()
                        except (OSError, ValueError):
                            pass
                    profile = hardware.build_profile(comfyui_stats=comfy_stats)
                    cfg = config_store.load_config()
                    disk = model_registry.check_disk_space(cfg.get("models_dir") or None)
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "version": VERSION,
                        "services": services,
                        "hardware": profile.to_dict(),
                        "comfyui_stats": comfy_stats,
                        "queue": queue_info,
                        "disk": disk,
                        "config": cfg,
                        "tts_engines": tts_local.available_engines(),
                    })
                    return
                if path == "/api/presets":
                    self._send_json(HTTPStatus.OK, {"ok": True, **presets.list_presets()})
                    return
                if path == "/api/config":
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "path": str(config_store.default_config_path()),
                        "settings": config_store.load_config(),
                    })
                    return
                if path == "/api/cloud/providers":
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "providers": cloud_client.list_providers(),
                        "usage": store.cloud_usage_summary(),
                    })
                    return
                if path == "/v1/models":
                    items: list[dict[str, Any]] = []
                    for b in ("ollama", "openai"):
                        try:
                            for m in llm_client.list_models(b):
                                items.append({"id": m, "object": "model", "owned_by": f"local:{b}"})
                        except (OSError, ValueError):
                            pass
                    for p in cloud_client.list_providers():
                        if p["configured"] and "chat" in p["capabilities"]:
                            items.append({"id": f"cloud:{p['id']}/{p['default_model']}", "object": "model", "owned_by": f"cloud:{p['id']}"})
                    self._send_json(HTTPStatus.OK, {"object": "list", "data": items})
                    return
                if path == "/api/comfyui/models":
                    self._send_json(HTTPStatus.OK, {"ok": True, "models": community.list_comfyui_models()})
                    return
                if path == "/api/comfyui/view":
                    fname = (qs.get("filename") or [""])[0]
                    sub = (qs.get("subfolder") or [""])[0]
                    ftype = (qs.get("type") or ["output"])[0]
                    blob = community.fetch_comfyui_file(fname, sub, ftype)
                    mime, _ = mimetypes.guess_type(fname)
                    self._send_bytes(HTTPStatus.OK, blob, mime or "application/octet-stream")
                    return
                if path == "/api/llm/models":
                    backend = (qs.get("backend") or ["ollama"])[0]
                    try:
                        models = llm_client.list_models(backend)
                        online = True
                    except (OSError, ValueError):
                        models, online = [], False
                    self._send_json(HTTPStatus.OK, {"ok": True, "backend": backend, "online": online, "models": models})
                    return
                if path == "/api/ollama/models":
                    profile = hardware.build_profile()
                    installed: list[dict[str, Any]] = []
                    running: list[dict[str, Any]] = []
                    online = True
                    try:
                        installed = model_registry.ollama_list()
                        running = model_registry.ollama_running()
                    except (OSError, ValueError):
                        online = False
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "online": online,
                        "installed": installed,
                        "running": running,
                        "catalog": model_registry.catalog_for_hardware(profile),
                    })
                    return
                if path == "/api/hf/search":
                    q = (qs.get("q") or [""])[0]
                    kind = (qs.get("kind") or ["all"])[0]
                    limit = int((qs.get("limit") or ["12"])[0])
                    items = model_registry.search_hf_models(q, kind=kind, limit=limit)
                    self._send_json(HTTPStatus.OK, {"ok": True, "items": [i.__dict__ for i in items]})
                    return
                if path == "/api/hf/inspect":
                    repo = (qs.get("repo") or [""])[0]
                    info = model_registry.inspect_hf_repo(repo)
                    self._send_json(HTTPStatus.OK, {"ok": True, "repo": info})
                    return
                if path == "/api/packs":
                    packs = modelpacks.manifest()
                    summary = {
                        name: {**p, "total_gib": round(sum(row[4] for row in p["assets"]) / 1024**3, 2), "file_count": len(p["assets"])}
                        for name, p in packs.items()
                    }
                    self._send_json(HTTPStatus.OK, {"ok": True, "packs": summary})
                    return
                if path == "/api/history":
                    kind = (qs.get("kind") or [None])[0] or None
                    q = (qs.get("q") or [None])[0] or None
                    tag = (qs.get("tag") or [None])[0] or None
                    favs = (qs.get("favorites") or ["0"])[0] in {"1", "true", "yes"}
                    limit = int((qs.get("limit") or ["40"])[0])
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "entries": store.list_entries(kind=kind, query=q, favorites_only=favs, tag=tag, limit=limit),
                        "stats": store.stats(),
                    })
                    return
                if path == "/api/history/export":
                    fmt = ((qs.get("format") or ["json"])[0] or "json").lower()
                    kind = (qs.get("kind") or [None])[0] or None
                    favs = (qs.get("favorites") or ["0"])[0] in {"1", "true", "yes"}
                    rows = store.list_entries(kind=kind, favorites_only=favs, limit=500)
                    if fmt == "csv":
                        buf = io.StringIO()
                        fields = ["id", "created_at", "kind", "favorite", "tags", "model", "backend", "seed", "width", "height", "steps", "cfg", "seconds", "prompt"]
                        writer = csv.DictWriter(buf, fieldnames=fields)
                        writer.writeheader()
                        for item in rows:
                            writer.writerow({
                                "id": item["id"], "created_at": item["created_at"], "kind": item["kind"],
                                "favorite": int(item["favorite"]), "tags": ",".join(item["tags"]),
                                "model": item["model"], "backend": item["backend"], "seed": item["seed"],
                                "width": item["width"], "height": item["height"], "steps": item["steps"],
                                "cfg": item["cfg"], "seconds": item["seconds"], "prompt": item["prompt"],
                            })
                        self._send_bytes(HTTPStatus.OK, buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8")
                    else:
                        payload = json.dumps({"schema_version": 1, "entries": rows}, indent=2, ensure_ascii=False).encode("utf-8")
                        self._send_bytes(HTTPStatus.OK, payload, "application/json; charset=utf-8")
                    return
                if path == "/api/jobs":
                    self._send_json(HTTPStatus.OK, {"ok": True, "jobs": jobs.list_recent()})
                    return
                if path.startswith("/api/jobs/"):
                    jid = path.split("/", 3)[-1]
                    job = jobs.get(jid)
                    if not job:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Job not found."})
                        return
                    self._send_json(HTTPStatus.OK, {"ok": True, "job": job})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/comfyui/free":
                    community.free_comfyui_memory(unload_models=bool(body.get("unload_models", False)))
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if path == "/api/comfyui/interrupt":
                    community.interrupt_comfyui()
                    if bool(body.get("clear_queue", False)):
                        community.clear_comfyui_queue()
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if path == "/api/comfyui/promote":
                    promoted = community.promote_output_to_input(
                        str(body.get("filename") or "").strip(),
                        str(body.get("subfolder") or ""),
                        str(body.get("type") or "output"),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "name": promoted})
                    return
                if path == "/api/comfyui/upload":
                    fname = str(body.get("filename") or "reference.png")
                    b64 = str(body.get("data_base64") or "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    raw = base64.b64decode(b64, validate=True)
                    uploaded = community.upload_image_to_comfyui(raw, filename=fname, overwrite=True)
                    self._send_json(HTTPStatus.OK, {"ok": True, "name": uploaded})
                    return
                if path == "/api/config":
                    if bool(body.get("reset", False)):
                        settings = config_store.reset_config()
                    else:
                        raw_settings = body.get("settings") if isinstance(body.get("settings"), dict) else body
                        settings = config_store.save_config(raw_settings)
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "path": str(config_store.default_config_path()),
                        "settings": settings,
                    })
                    return
                if path == "/api/llm/unload":
                    unloaded = llm_client.unload_ollama_models()
                    self._send_json(HTTPStatus.OK, {"ok": True, "unloaded": unloaded})
                    return
                if path == "/api/llm/chat/stream":
                    c_prov = (str(body.get("cloud_provider") or "").strip() or None)
                    allow_cld = bool(body.get("allow_cloud", False))
                    rmode = (str(body.get("routing_mode") or "").strip() or None)
                    stream = llm_client.stream_chat(
                        body.get("messages") or [],
                        model=(str(body.get("model") or "").strip() or None),
                        backend=str(body.get("backend") or "auto"),
                        temperature=float(body.get("temperature", 0.7)),
                        max_tokens=int(body.get("max_tokens", 1024)),
                        relay_vram=bool(body.get("relay_vram", False)),
                        cloud_provider=c_prov,
                        allow_cloud=allow_cld,
                        routing_mode=rmode,
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    try:
                        for chunk in stream:
                            if chunk.get("done") and chunk.get("used_cloud"):
                                try:
                                    store.record_cloud_usage(
                                        str(chunk.get("provider") or c_prov or "cloud"),
                                        str(chunk.get("model") or ""),
                                        "chat",
                                        prompt_tokens=int(chunk.get("prompt_tokens") or 0),
                                        completion_tokens=int(chunk.get("eval_count") or 0),
                                        estimated_usd=float(chunk.get("estimated_usd") or 0.0),
                                    )
                                except Exception:
                                    pass
                            line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                        return
                    except Exception as exc:
                        try:
                            err_line = f"data: {json.dumps({'error': str(exc), 'done': True}, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(err_line)
                            self.wfile.flush()
                        except OSError:
                            pass
                    return
                if path == "/api/llm/chat":
                    c_prov = (str(body.get("cloud_provider") or "").strip() or None)
                    allow_cld = bool(body.get("allow_cloud", False))
                    rmode = (str(body.get("routing_mode") or "").strip() or None)
                    reply = llm_client.chat(
                        body.get("messages") or [],
                        model=(str(body.get("model") or "").strip() or None),
                        backend=str(body.get("backend") or "auto"),
                        temperature=float(body.get("temperature", 0.7)),
                        max_tokens=int(body.get("max_tokens", 1024)),
                        relay_vram=bool(body.get("relay_vram", False)),
                        cloud_provider=c_prov,
                        allow_cloud=allow_cld,
                        routing_mode=rmode,
                    )
                    if reply.get("used_cloud"):
                        try:
                            store.record_cloud_usage(
                                str(reply.get("provider") or c_prov or "cloud"),
                                str(reply.get("model") or ""),
                                "chat",
                                prompt_tokens=int(reply.get("prompt_tokens") or 0),
                                completion_tokens=int(reply.get("eval_count") or 0),
                                estimated_usd=float(reply.get("estimated_usd") or 0.0),
                            )
                        except Exception:
                            pass
                    self._send_json(HTTPStatus.OK, {"ok": True, "reply": reply})
                    return
                if path == "/api/llm/enhance":
                    enhanced = llm_client.enhance_prompt(
                        str(body.get("idea") or ""),
                        mode=str(body.get("mode") or "image"),
                        style=str(body.get("style") or "cinematic"),
                        model=(str(body.get("model") or "").strip() or None),
                        backend=str(body.get("backend") or "auto"),
                        relay_vram=bool(body.get("relay_vram", False)),
                        cloud_provider=(str(body.get("cloud_provider") or "").strip() or None),
                        allow_cloud=bool(body.get("allow_cloud", False)),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "enhanced": enhanced})
                    return
                if path == "/api/llm/vision":
                    b64 = str(body.get("data_base64") or "").strip()
                    if not b64:
                        raise ValueError("Upload an image first for multimodal vision analysis.")
                    c_prov = (str(body.get("cloud_provider") or "").strip() or None)
                    res = llm_client.describe_image(
                        b64,
                        task=str(body.get("task") or "reverse-prompt"),
                        custom_prompt=(str(body.get("custom_prompt") or "").strip() or None),
                        model=(str(body.get("model") or "").strip() or None),
                        backend=str(body.get("backend") or "auto"),
                        cloud_provider=c_prov,
                        allow_cloud=bool(body.get("allow_cloud", False)),
                        relay_vram=bool(body.get("relay_vram", False)),
                    )
                    if res.get("used_cloud"):
                        try:
                            store.record_cloud_usage(str(c_prov or "cloud"), str(res.get("model") or ""), "vision", estimated_usd=float(res.get("estimated_usd") or 0.0))
                        except Exception:
                            pass
                    self._send_json(HTTPStatus.OK, {"ok": True, "vision": res})
                    return
                if path == "/api/image/cloud":
                    res = cloud_client.generate_image_cloud(
                        str(body.get("prompt") or ""),
                        provider=str(body.get("provider") or "huggingface"),
                        model=(str(body.get("model") or "").strip() or None),
                        allow_cloud=bool(body.get("allow_cloud", False)),
                        negative=str(body.get("negative") or ""),
                        width=int(body.get("width") or 1024),
                        height=int(body.get("height") or 1024),
                    )
                    try:
                        store.record_cloud_usage(res["provider"], res["model"], "image", estimated_usd=float(res.get("estimated_usd") or 0.0))
                        store.record("image", str(body.get("prompt") or ""), negative=str(body.get("negative") or ""), model=res["model"], backend=f"cloud:{res['provider']}", width=int(body.get("width") or 1024), height=int(body.get("height") or 1024), seconds=res["elapsed_seconds"])
                    except Exception:
                        pass
                    self._send_json(HTTPStatus.OK, {"ok": True, "cloud_image": res})
                    return
                if path == "/v1/chat/completions":
                    # Local OpenAI-compatible gateway (supports VRAM relay + optional X-Allow-Cloud: 1)
                    raw_model = str(body.get("model") or "").strip()
                    allow_cld = self.headers.get("X-Allow-Cloud") in {"1", "true", "yes"} or bool(body.get("allow_cloud", False))
                    c_prov = None
                    model_name = raw_model or None
                    if raw_model.startswith("cloud:"):
                        rest = raw_model[6:]
                        if "/" in rest:
                            c_prov, model_name = rest.split("/", 1)
                        else:
                            c_prov, model_name = rest, None
                    messages = body.get("messages") or []
                    temp = float(body.get("temperature", 0.7))
                    max_tok = int(body.get("max_tokens", 1024))
                    relay = bool(config_store.get_setting("relay_vram", default=True))
                    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                    created = int(time.time())
                    if bool(body.get("stream", False)):
                        stream = llm_client.stream_chat(
                            messages, model=model_name, backend="auto", temperature=temp, max_tokens=max_tok,
                            relay_vram=relay, cloud_provider=c_prov, allow_cloud=allow_cld,
                        )
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        try:
                            for chunk in stream:
                                if chunk.get("delta"):
                                    frame = {
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": chunk.get("model") or (model_name or "local"),
                                        "choices": [{"index": 0, "delta": {"content": chunk["delta"]}, "finish_reason": None}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                            return
                        return
                    reply = llm_client.chat(
                        messages, model=model_name, backend="auto", temperature=temp, max_tokens=max_tok,
                        relay_vram=relay, cloud_provider=c_prov, allow_cloud=allow_cld,
                    )
                    self._send_json(HTTPStatus.OK, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": reply["model"],
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply["content"]}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": int(reply.get("prompt_tokens") or 0), "completion_tokens": int(reply.get("eval_count") or 0), "total_tokens": int(reply.get("prompt_tokens") or 0) + int(reply.get("eval_count") or 0)},
                    })
                    return
                if path == "/api/ollama/pull":
                    tag = str(body.get("model") or "").strip()
                    if not tag:
                        raise ValueError("Provide an Ollama model tag or hf.co/owner/repo:quant.")

                    def run_pull(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        def on_evt(evt: dict[str, Any]) -> None:
                            total = int(evt.get("total") or 0)
                            done = int(evt.get("completed") or 0)
                            pct = round(min(100.0, (done / total) * 100.0), 1) if total > 0 else 0.0
                            update({"percent": pct, "message": str(evt.get("status") or "pulling")})

                        final = model_registry.ollama_pull(tag, progress_cb=on_evt)
                        return {"model": tag, "final": final}

                    job = jobs.start("ollama_pull", f"Ollama pull: {tag}", run_pull)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/ollama/delete":
                    model_registry.ollama_delete(str(body.get("model") or "").strip())
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if path == "/api/hf/download":
                    repo = str(body.get("repo") or "").strip()
                    rfile = str(body.get("file") or "").strip()
                    store_dir = Path(str(body.get("store") or "").strip())
                    category = body.get("category") or None
                    if not bool(body.get("accept_license", False)):
                        raise ValueError("License acceptance checkbox is required before downloading.")

                    def run_hf(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        def on_prog(done: int, total: int, speed: float) -> None:
                            pct = round(min(100.0, (done / max(1, total)) * 100.0), 1)
                            update({"percent": pct, "message": f"{done / 1024**3:.2f}/{total / 1024**3:.2f} GiB ({speed / 1024**2:.1f} MiB/s)"})

                        target = model_registry.download_hf_file(
                            repo, rfile, store_dir, category=category, accept_license=True, progress_cb=on_prog
                        )
                        return {"saved": str(target)}

                    job = jobs.start("hf_download", f"HF: {repo}/{Path(rfile).name}", run_hf)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/packs/verify":
                    pack_name = str(body.get("pack") or "")
                    store_dir = Path(str(body.get("store") or "").strip()).resolve()
                    packs = modelpacks.manifest()
                    if pack_name not in packs:
                        raise ValueError("Unknown model pack.")
                    if not store_dir.is_dir() or store_dir.is_relative_to(modelpacks.ROOT):
                        raise ValueError("Store must be an existing directory outside the repository.")
                    assets = [modelpacks.Asset(*row) for row in packs[pack_name]["assets"]]
                    verified, missing = [], []
                    for asset in assets:
                        t = asset.target(store_dir)
                        (verified if modelpacks.existing(asset, t) else missing).append(t.name)
                    self._send_json(HTTPStatus.OK, {"ok": True, "pack": pack_name, "complete": not missing, "verified": verified, "missing": missing})
                    return
                if path == "/api/packs/install":
                    pack_name = str(body.get("pack") or "")
                    store_dir = Path(str(body.get("store") or "").strip()).resolve()
                    accept = bool(body.get("accept_license", False))
                    allow_exp = bool(body.get("allow_experimental", False))
                    packs = modelpacks.manifest()
                    if pack_name not in packs:
                        raise ValueError("Unknown model pack.")
                    pack = packs[pack_name]
                    if not store_dir.is_dir() or store_dir.is_relative_to(modelpacks.ROOT):
                        raise ValueError("Store must be an existing directory outside the repository.")
                    if not accept or (pack["experimental"] and not allow_exp):
                        raise ValueError("Accept the license (and experimental opt-in if applicable).")

                    def run_pack(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        assets = [modelpacks.Asset(*row) for row in pack["assets"]]
                        targets = [(a, a.target(store_dir)) for a in assets]
                        pending = [(a, p) for a, p in targets if not modelpacks.existing(a, p)]
                        total_all = sum(a.size for a, _ in pending) or 1
                        done_prev = 0
                        for idx, (asset, target) in enumerate(pending, start=1):
                            def on_prog(done: int, total: int, speed: float) -> None:
                                overall = ((done_prev + done) / total_all) * 100.0
                                update({"percent": round(min(99.9, overall), 1), "message": f"[{idx}/{len(pending)}] {target.name} ({speed / 1024**2:.1f} MiB/s)"})

                            modelpacks.download(asset, target, progress_cb=on_prog, resume=True)
                            done_prev += asset.size
                        return {"pack": pack_name, "verified_files": [p.name for _, p in targets]}

                    job = jobs.start("pack_install", f"Pack: {pack_name}", run_pack)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/history/delete":
                    deleted = store.delete_entry(int(body.get("id")))
                    self._send_json(HTTPStatus.OK, {"ok": True, "deleted": deleted})
                    return
                if path == "/api/history/favorite":
                    updated = store.set_favorite(int(body.get("id")), bool(body.get("favorite", True)))
                    self._send_json(HTTPStatus.OK, {"ok": True, "updated": updated})
                    return
                if path == "/api/history/tag":
                    updated = store.update_tags(int(body.get("id")), body.get("tags") or "", notes=body.get("notes"))
                    self._send_json(HTTPStatus.OK, {"ok": True, "updated": updated})
                    return
                if path == "/api/image/upscale":
                    img_name = str(body.get("image") or "").strip()
                    if not img_name:
                        raise ValueError("Provide an input image filename in ComfyUI.")
                    up_model = (str(body.get("upscale_model") or "").strip() or None)
                    scale_by = float(body.get("scale_by") or 2.0)
                    post_scale = float(body.get("post_scale") or 1.0)
                    method = str(body.get("method") or "lanczos")
                    relay_vram = bool(body.get("relay_vram", False))
                    allow_low = bool(body.get("allow_low_memory", False))

                    def run_up(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        update({"percent": 15.0, "message": f"Upscaling {img_name}..."})
                        res = community.run_upscale(
                            img_name,
                            upscale_model=up_model,
                            scale_by=scale_by,
                            post_scale=post_scale,
                            method=method,
                            relay_vram=relay_vram,
                            allow_low_memory=allow_low,
                            history=store,
                        )
                        update({"percent": 100.0, "message": "Upscale complete."})
                        return {"images": [{"index": 1, "seed": 0, "files": res["files"], "seconds": res["seconds"]}], "upscale": res}

                    job = jobs.start("upscale", f"Upscale: {img_name}", run_up)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/workflow/inspect":
                    raw_wf = body.get("workflow")
                    graph = workflows.validate_api_workflow(json.loads(raw_wf) if isinstance(raw_wf, str) else raw_wf)
                    fields = workflows.extract_editable_fields(graph)
                    pf = None
                    if bool(body.get("preflight", False)):
                        pf = community.preflight_comfyui_graph(graph)
                    self._send_json(HTTPStatus.OK, {"ok": True, "node_count": len(graph), "fields": fields, "preflight": pf})
                    return
                if path == "/api/workflow/run":
                    raw_wf = body.get("workflow")
                    graph = workflows.validate_api_workflow(json.loads(raw_wf) if isinstance(raw_wf, str) else raw_wf)
                    overrides = body.get("overrides") or {}
                    if overrides:
                        graph = workflows.apply_overrides(graph, overrides)
                    relay_vram = bool(body.get("relay_vram", False))
                    allow_low = bool(body.get("allow_low_memory", False))

                    def run_wf(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        update({"percent": 5.0, "message": "Preflight check on imported workflow..."})
                        pf = community.preflight_comfyui_graph(graph)
                        if not pf["ok"]:
                            raise ValueError(f"Workflow preflight failed: {json.dumps(pf, ensure_ascii=False)}")
                        cid = f"wf-{uuid.uuid4().hex[:10]}"
                        jid = community.submit(graph, 2048, allow_low, wait_queue=True, free_vram_before=True, relay_vram=relay_vram, client_id=cid)

                        def on_step(evt: dict[str, Any]) -> None:
                            if evt.get("event") == "progress":
                                update({"percent": round(10.0 + evt.get("percent", 0.0) * 0.85, 1), "message": f"Step {evt['step']}/{evt['total_steps']} (node {evt['node']})"})
                            elif evt.get("event") == "executing":
                                update({"message": f"Executing node {evt['node']}..."})

                        done = community.wait_for_job(jid, client_id=cid, step_cb=on_step)
                        if done["error"]:
                            raise ValueError(done["error"])
                        store.record("workflow", f"Imported workflow ({len(graph)} nodes)", backend="comfyui-workflow", seconds=done["seconds"], files=done["files"], params={"overrides": overrides})
                        return done

                    job = jobs.start("workflow", f"Workflow ({len(graph)} nodes)", run_wf)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/image/flux":
                    unet = str(body.get("unet") or "").strip()
                    prompt = str(body.get("prompt") or "").strip()
                    graph = community.flux_image_graph(
                        unet, prompt, int(body.get("seed", 42)),
                        clip_name1=str(body.get("clip1") or "clip_l.safetensors"),
                        clip_name2=str(body.get("clip2") or "t5xxl_fp8_e4m3fn_scaled.safetensors"),
                        vae_name=str(body.get("vae") or "ae.safetensors"),
                        loader=str(body.get("loader") or "unet"),
                        clip_type=str(body.get("clip_type") or "flux"),
                        clip_device=str(body.get("clip_device") or "cpu"),
                        width=int(body.get("width") or 1024),
                        height=int(body.get("height") or 1024),
                        steps=int(body.get("steps") or 20),
                        guidance=float(body.get("guidance") or 3.5),
                        tiled_vae=bool(body.get("tiled_vae", True)),
                        loras=body.get("loras") or [],
                    )
                    relay_vram = bool(body.get("relay_vram", True))
                    allow_low = bool(body.get("allow_low_memory", False))

                    def run_flux(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        pf = community.preflight_comfyui_graph(graph)
                        if not pf["ok"]:
                            raise ValueError(f"Flux preflight failed: {json.dumps(pf, ensure_ascii=False)}")
                        cid = f"flux-{uuid.uuid4().hex[:10]}"
                        jid = community.submit(graph, 4096, allow_low, wait_queue=True, free_vram_before=True, relay_vram=relay_vram, client_id=cid)

                        def on_step(evt: dict[str, Any]) -> None:
                            if evt.get("event") == "progress":
                                update({"percent": round(10.0 + evt.get("percent", 0.0) * 0.85, 1), "message": f"Flux step {evt['step']}/{evt['total_steps']}"})

                        done = community.wait_for_job(jid, client_id=cid, step_cb=on_step)
                        if done["error"]:
                            raise ValueError(done["error"])
                        store.record("flux", prompt, model=unet, backend="flux", seed=int(body.get("seed", 42)), width=int(body.get("width") or 1024), height=int(body.get("height") or 1024), steps=int(body.get("steps") or 20), seconds=done["seconds"], files=done["files"])
                        return {"images": [{"index": 1, "seed": int(body.get("seed", 42)), "files": done["files"], "seconds": done["seconds"]}]}

                    job = jobs.start("image", f"Flux: {prompt[:36]}", run_flux)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/image/generate":
                    ckpt = str(body.get("checkpoint") or "").strip()
                    raw_prompts = body.get("prompts")
                    if isinstance(raw_prompts, list):
                        prompts = [str(p).strip() for p in raw_prompts if str(p).strip()]
                    else:
                        prompts = [line.strip() for line in str(body.get("prompt") or "").splitlines() if line.strip()]
                    if not prompts:
                        raise ValueError("Enter at least one prompt.")
                    count = int(body.get("count") or 1)
                    chain = bool(body.get("chain", False))
                    make_video = bool(body.get("make_video", False))
                    fps = int(body.get("fps") or 8)
                    style_preset = (str(body.get("preset") or "").strip() or None)
                    quality_preset = (str(body.get("quality") or "").strip() or None)
                    negative_val = str(body.get("negative") or "")
                    steps_val = int(body.get("steps") or 20)
                    cfg_val = float(body.get("cfg") or 6.0)
                    sampler_val = str(body.get("sampler") or "euler")
                    scheduler_val = str(body.get("scheduler") or "normal")
                    tiled_val = bool(body.get("tiled_vae", False))
                    if style_preset or quality_preset:
                        styled = [
                            presets.apply_preset(
                                p, negative_val,
                                style=style_preset, quality=quality_preset,
                                steps=int(body["steps"]) if body.get("steps") else None,
                                cfg=float(body["cfg"]) if body.get("cfg") else None,
                                sampler=str(body["sampler"]) if body.get("sampler") else None,
                                scheduler=str(body["scheduler"]) if body.get("scheduler") else None,
                                tiled_vae=bool(body["tiled_vae"]) if "tiled_vae" in body else None,
                            )
                            for p in prompts
                        ]
                        prompts = [s["prompt"] for s in styled]
                        negative_val = styled[0]["negative"]
                        steps_val = styled[0]["steps"]
                        cfg_val = styled[0]["cfg"]
                        sampler_val = styled[0]["sampler"]
                        scheduler_val = styled[0]["scheduler"]
                        tiled_val = styled[0]["tiled_vae"]

                    def run_img(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        frame_num = [1]

                        def on_step(evt: dict[str, Any]) -> None:
                            if evt.get("event") == "progress":
                                base_pct = ((frame_num[0] - 1) / max(1, count)) * (85.0 if make_video else 100.0)
                                frac = (evt.get("percent", 0.0) / 100.0) * ((85.0 if make_video else 100.0) / max(1, count))
                                update({"percent": round(min(99.0, base_pct + frac), 1), "message": f"Frame {frame_num[0]}/{count} · Step {evt['step']}/{evt['total_steps']}"})

                        def on_frame(entry: dict[str, Any]) -> None:
                            frame_num[0] = entry["index"] + 1
                            pct = round((entry["index"] / max(1, count)) * (85.0 if make_video else 100.0), 1)
                            update({"percent": pct, "message": f"Frame {entry['index']}/{count} ready ({entry.get('seconds', 0)}s)", "event": entry})

                        resolved_ckpt = community.resolve_checkpoint(ckpt)
                        items = community.generate_images(
                            resolved_ckpt, prompts,
                            count=count, seed=int(body.get("seed", 42)), seed_step=int(body.get("seed_step", 1)),
                            width=int(body.get("width") or 512), height=int(body.get("height") or 512),
                            negative=negative_val, steps=steps_val,
                            cfg=cfg_val, sampler=sampler_val,
                            scheduler=scheduler_val, batch_size=int(body.get("batch_size") or 1),
                            tiled_vae=tiled_val,
                            init_image=(str(body.get("init_image") or "").strip() or None),
                            denoise=float(body.get("denoise") or 0.55),
                            chain=chain,
                            anchor_image=(str(body.get("anchor_image") or "").strip() or None),
                            anchor_first=bool(body.get("anchor_first", False)),
                            anchor_interval=int(body.get("anchor_interval") or 3),
                            loras=body.get("loras") or [],
                            controlnet=(str(body.get("controlnet") or "").strip() or None),
                            control_image=(str(body.get("control_image") or "").strip() or None),
                            control_strength=float(body.get("control_strength") or 0.8),
                            mask_image=(str(body.get("mask_image") or "").strip() or None),
                            mask_channel=str(body.get("mask_channel") or "red"),
                            grow_mask_by=int(body.get("grow_mask_by") or 6),
                            allow_low_memory=bool(body.get("allow_low_memory", False)),
                            free_vram_between=bool(body.get("free_vram", True)),
                            relay_vram=bool(body.get("relay_vram", False)),
                            wait_queue=True, wait_result=True, run_preflight=True,
                            progress_cb=on_frame, step_cb=on_step, history=store,
                        )
                        video_out = None
                        if make_video and len(items) >= 2:
                            update({"percent": 90.0, "message": "Assembling MP4 from continuous frames..."})
                            uploaded_frames: list[str] = []
                            for idx, it in enumerate(items):
                                f = it["files"][0]
                                blob = community.fetch_comfyui_file(f["filename"], f["subfolder"], f["type"])
                                uploaded_frames.append(community.upload_image_to_comfyui(blob, filename=f"seq_ui_{idx + 1:03d}.png"))
                            vg = community.stitch_frames_video_graph(uploaded_frames, fps=fps)
                            vj = community.submit(vg, 0, allow_low_memory=True, wait_queue=True, free_vram_before=True)
                            video_out = community.wait_for_job(vj)
                        return {"images": items, "video": video_out}

                    mode = "Chained Img2Img" if chain else (f"Continuous x{count}" if count > 1 else "Single Image")
                    job = jobs.start("image", f"{mode}: {prompts[0][:36]}", run_img)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/video/preflight":
                    graph, _, meta = _build_video_graph_from_payload(body)
                    check = community.preflight_comfyui_graph(graph)
                    self._send_json(HTTPStatus.OK, {"ok": True, "meta": meta, "preflight": check})
                    return
                if path == "/api/video/generate":
                    backend = str(body.get("backend") or "wan")
                    if backend != "sequence" and not bool(body.get("allow_experimental", False)):
                        raise ValueError("Check the experimental opt-in box before running this video backend.")
                    allow_low = bool(body.get("allow_low_memory", False))
                    relay_vram = bool(body.get("relay_vram", False))

                    def run_vid(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        if backend == "sequence":
                            ckpt = community.resolve_checkpoint(str(body.get("checkpoint") or "v1-5-pruned-emaonly-fp16.safetensors"))
                            frames = max(2, int(body.get("frames") or 12))
                            update({"percent": 5.0, "message": f"Generating {frames} chained frames..."})

                            def on_frame(entry: dict[str, Any]) -> None:
                                update({"percent": round((entry["index"] / frames) * 85.0, 1), "message": f"Frame {entry['index']}/{frames} ready"})

                            seq = community.generate_images(
                                ckpt, [str(body.get("prompt") or "")], count=frames, seed=int(body.get("seed", 42)),
                                width=int(body.get("width") or 512), height=int(body.get("height") or 320),
                                negative=str(body.get("negative") or ""), steps=int(body.get("steps") or 15),
                                cfg=float(body.get("cfg") or 6.0), tiled_vae=bool(body.get("tiled_vae", True)),
                                init_image=(str(body.get("reference") or "").strip() or None),
                                denoise=float(body.get("denoise") or 0.45), chain=True, anchor_first=True,
                                allow_low_memory=allow_low, free_vram_between=True, relay_vram=relay_vram,
                                wait_queue=True, wait_result=True, run_preflight=True, progress_cb=on_frame,
                            )
                            update({"percent": 90.0, "message": "Stitching frames into MP4..."})
                            uploaded = []
                            for idx, it in enumerate(seq):
                                f = it["files"][0]
                                blob = community.fetch_comfyui_file(f["filename"], f["subfolder"], f["type"])
                                uploaded.append(community.upload_image_to_comfyui(blob, filename=f"vid_seq_{idx + 1:03d}.png"))
                            vg = community.stitch_frames_video_graph(uploaded, fps=int(body.get("fps") or 8))
                            vj = community.submit(vg, 0, allow_low_memory=True, wait_queue=True, free_vram_before=True)
                            done = community.wait_for_job(vj)
                            if done["error"]:
                                raise ValueError(done["error"])
                            store.record("video", str(body.get("prompt") or ""), model=ckpt, backend="sequence", seed=int(body.get("seed", 42)), width=int(body.get("width") or 512), height=int(body.get("height") or 320), seconds=done["seconds"], files=done["files"])
                            return {"backend": "sequence", "frames": frames, "files": done["files"], "seconds": done["seconds"]}

                        graph, min_vram, meta = _build_video_graph_from_payload(body)
                        update({"percent": 5.0, "message": "Running ComfyUI preflight check..."})
                        check = community.preflight_comfyui_graph(graph)
                        if not check["ok"]:
                            raise ValueError(f"Preflight failed: {json.dumps(check, ensure_ascii=False)}")
                        cid = f"vid-{uuid.uuid4().hex[:10]}"
                        jid = community.submit(graph, min_vram, allow_low_memory=allow_low, wait_queue=True, free_vram_before=True, relay_vram=relay_vram, client_id=cid)

                        def on_step(evt: dict[str, Any]) -> None:
                            if evt.get("event") == "progress":
                                update({"percent": round(15.0 + evt.get("percent", 0.0) * 0.80, 1), "message": f"{backend} · Step {evt['step']}/{evt['total_steps']}"})
                            elif evt.get("event") == "executing":
                                update({"message": f"{backend} · Node {evt['node']}"})

                        done = community.wait_for_job(jid, client_id=cid, step_cb=on_step)
                        if done["error"]:
                            raise ValueError(done["error"])
                        if not done["success"]:
                            raise ValueError(f"Video failed in ComfyUI (status={done['status']}).")
                        store.record("video", str(body.get("prompt") or ""), model=str(body.get("unet") or body.get("checkpoint") or ""), backend=backend, seed=int(body.get("seed", 42)), width=int(body.get("width") or 0), height=int(body.get("height") or 0), seconds=done["seconds"], files=done["files"])
                        return {**meta, "prompt_id": jid, "files": done["files"], "seconds": done["seconds"]}

                    job = jobs.start("video", f"Video ({backend})", run_vid)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/pipeline/storyboard":
                    idea = str(body.get("idea") or "").strip()
                    if not idea:
                        raise ValueError("Provide a story idea.")

                    def run_sb(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        return pipelines.run_storyboard_to_video(
                            idea,
                            checkpoint=str(body.get("checkpoint") or "auto"),
                            frames=int(body.get("frames") or 4),
                            style=str(body.get("style") or "cinematic"),
                            width=int(body.get("width") or 512),
                            height=int(body.get("height") or 320),
                            llm_model=(str(body.get("llm_model") or "").strip() or None),
                            llm_backend=str(body.get("llm_backend") or "ollama"),
                            relay_vram=bool(body.get("relay_vram", True)),
                            allow_low_memory=bool(body.get("allow_low_memory", False)),
                            progress_cb=update,
                        )

                    job = jobs.start("pipeline", f"Storyboard->Video: {idea[:32]}", run_sb)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/tools/docs-qa":
                    question = str(body.get("question") or "").strip()
                    raw_paths = body.get("sources") or []
                    sources = [Path(str(p).strip()) for p in raw_paths if str(p).strip()]
                    res = history_store.answer_documents(
                        question, sources,
                        model=(str(body.get("model") or "").strip() or None),
                        backend=str(body.get("backend") or "auto"),
                        top_k=int(body.get("top_k") or 4),
                        relay_vram=bool(body.get("relay_vram", False)),
                        use_embeddings=bool(body.get("use_embeddings", False)),
                        embed_model=(str(body.get("embed_model") or "").strip() or None),
                        cloud_provider=(str(body.get("cloud_provider") or "").strip() or None),
                        allow_cloud=bool(body.get("allow_cloud", False)),
                        allow_cloud_docs=bool(body.get("allow_cloud_docs", False)),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "qa": res})
                    return
                if path == "/api/tools/benchmark":
                    if bool(body.get("dry_run", False)):
                        rep = benchmark.run_benchmark(mode=str(body.get("mode") or "all"), dry_run=True)
                        self._send_json(HTTPStatus.OK, {"ok": True, "benchmark": rep})
                        return

                    def run_bench(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        update({"percent": 15.0, "message": "Running standardized multi-GPU benchmark..."})
                        rep = benchmark.run_benchmark(
                            mode=str(body.get("mode") or "all"),
                            llm_model=(str(body.get("llm_model") or "").strip() or None),
                            checkpoint=str(body.get("checkpoint") or "auto"),
                            image_size=int(body.get("image_size") or 512),
                            image_steps=int(body.get("image_steps") or 20),
                        )
                        update({"percent": 100.0, "message": "Benchmark finished."})
                        return rep

                    job = jobs.start("benchmark", "Community Multi-GPU Benchmark", run_bench)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/tools/speak":
                    text = str(body.get("text") or "").strip()
                    output = Path(str(body.get("output") or "").strip())
                    vmodel = str(body.get("voice_model") or "").strip()
                    res = tts_local.synthesize(
                        text, output,
                        engine=str(body.get("engine") or "auto"),
                        voice_model=Path(vmodel) if vmodel else None,
                        language=str(body.get("language") or "pt-br"),
                        speed=float(body.get("speed") or 1.0),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "tts": res})
                    return
                if path == "/api/tools/pdf-merge":
                    output = Path(str(body.get("output") or "").strip())
                    raw_inputs = body.get("inputs") or []
                    if not output.name or not isinstance(raw_inputs, list) or len(raw_inputs) < 2:
                        raise ValueError("Provide an output PDF path and at least two input PDF paths.")
                    community.merge_pdf(output, [Path(str(p).strip()) for p in raw_inputs if str(p).strip()])
                    self._send_json(HTTPStatus.OK, {"ok": True, "output": str(output)})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

    return StudioHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    history_db: Path | None = None,
) -> tuple[ThreadingHTTPServer, str, JobStore]:
    if host not in ALLOWED_BIND_HOSTS:
        raise ValueError("Web Studio must bind strictly to a loopback host (127.0.0.1, localhost, or ::1).")
    token = secrets.token_urlsafe(24)
    jobs = JobStore()
    hist = history_store.HistoryStore(history_db)
    server = ThreadingHTTPServer((host, port), make_handler(token, jobs, hist))
    return server, token, jobs


def validate_ui() -> int:
    server, token, _ = create_server("127.0.0.1", 0)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{actual_port}"
        with urlopen(base + "/", timeout=5) as resp:
            page = resp.read().decode("utf-8")
            if "IA-Local-Community" not in page or token not in page:
                raise RuntimeError("Web Studio HTML failed self-check.")
        with urlopen(base + "/api/packs", timeout=5) as resp:
            packs = json.loads(resp.read().decode("utf-8"))
            if not packs.get("ok") or "sd15-base" not in packs.get("packs", {}):
                raise RuntimeError("Web Studio /api/packs failed self-check.")
        with urlopen(base + "/api/presets", timeout=5) as resp:
            pre = json.loads(resp.read().decode("utf-8"))
            if not pre.get("ok") or not pre.get("styles"):
                raise RuntimeError("Web Studio /api/presets failed self-check.")
        with urlopen(base + "/api/config", timeout=5) as resp:
            cfg = json.loads(resp.read().decode("utf-8"))
            if not cfg.get("ok") or "settings" not in cfg:
                raise RuntimeError("Web Studio /api/config failed self-check.")
        with urlopen(base + "/api/cloud/providers", timeout=5) as resp:
            cld = json.loads(resp.read().decode("utf-8"))
            if not cld.get("ok") or not cld.get("providers"):
                raise RuntimeError("Web Studio /api/cloud/providers failed self-check.")
        print("Web Studio initialized and validated successfully.")
        return 0
    finally:
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IA-Local-Community Local Web Studio (loopback only).")
    parser.add_argument("--version", action="version", version=f"IA-Local-Community Web Studio {VERSION}")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765).")
    parser.add_argument("--open", action="store_true", help="Open in default web browser.")
    parser.add_argument("--validate-ui", action="store_true", help="Run headless self-check and exit.")
    args = parser.parse_args(argv)
    if args.validate_ui:
        return validate_ui()
    server, _, _ = create_server(args.host, args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f"IA-Local-Community Web Studio v{VERSION} running on {url} (loopback only). Press Ctrl+C to stop.")
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Web Studio...")
    finally:
        server.server_close()
    return 0


HTML_TEMPLATE = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IA-Local-Community Studio v__VERSION__</title>
<style>
  :root {
    --bg: #0b1020; --surface: #131b31; --surface2: #1b2542; --border: #2a375d;
    --text: #e6ecf8; --muted: #98a6c8; --accent: #6366f1; --accent2: #22d3ee;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; align-items: center; justify-content: space-between; padding: 14px 22px; background: var(--surface); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; gap: 10px; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px; flex-wrap: wrap; }
  .pill { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: var(--surface2); border: 1px solid var(--border); color: var(--accent2); }
  nav { display: flex; gap: 8px; padding: 12px 22px; background: #0e1529; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  nav button { background: transparent; color: var(--muted); border: 1px solid transparent; padding: 8px 13px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }
  nav button.active { background: var(--surface2); color: var(--text); border-color: var(--accent); }
  main { max-width: 1260px; margin: 0 auto; padding: 20px; }
  .tab { display: none; }
  .tab.active { display: block; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }
  .grid2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }
  h2 { margin: 0 0 12px; font-size: 17px; }
  h3 { margin: 0 0 8px; font-size: 14px; color: var(--accent2); }
  label { display: block; font-size: 12px; color: var(--muted); margin: 8px 0 4px; }
  input, select, textarea { width: 100%; background: #0b1122; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font: inherit; }
  textarea { min-height: 74px; resize: vertical; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .row > * { flex: 1; min-width: 105px; }
  .pills { display: flex; gap: 6px; flex-wrap: wrap; margin: 6px 0; }
  .btn { background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: 9px 14px; font-weight: 600; cursor: pointer; }
  .btn:hover { filter: brightness(1.1); }
  .btn.sec { background: var(--surface2); border: 1px solid var(--border); color: var(--text); }
  .btn.danger { background: #991b1b; }
  .btn.sm { padding: 5px 10px; font-size: 12px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .b-ok { background: rgba(34,197,94,.18); color: #86efac; }
  .b-warn { background: rgba(245,158,11,.18); color: #fcd34d; }
  .b-err { background: rgba(239,68,68,.18); color: #fca5a5; }
  .b-info { background: rgba(34,211,238,.16); color: #67e8f9; }
  pre { background: #070b16; border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; }
  .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 10px; margin-top: 12px; }
  .thumb { background: #090e1c; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .thumb img, .thumb video { width: 100%; display: block; }
  .thumb .meta { padding: 7px 8px; font-size: 11px; color: var(--muted); display: flex; flex-direction: column; gap: 6px; }
  .chat-box { max-height: 360px; overflow-y: auto; background: #080d1a; border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
  .msg { padding: 8px 11px; border-radius: 8px; margin-bottom: 8px; font-size: 13px; white-space: pre-wrap; }
  .msg.user { background: rgba(99,102,241,.22); margin-left: 14%; }
  .msg.assistant { background: var(--surface2); margin-right: 10%; }
  .prog-wrap { background: #090e1c; border: 1px solid var(--border); border-radius: 999px; height: 10px; overflow: hidden; margin: 6px 0; }
  .prog-bar { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width .25s; }
  .check { display: flex; align-items: center; gap: 8px; margin: 7px 0; font-size: 13px; color: var(--text); }
  .check input { width: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  .muted { color: var(--muted); font-size: 12px; }
  details { border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin-top: 12px; background: #0f162a; }
  summary { cursor: pointer; font-weight: 600; color: var(--accent2); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>IA-Local-Community Studio</span>
    <span class="pill">v__VERSION__ · loopback 127.0.0.1</span>
    <span class="pill" id="queuePill">ComfyUI: -</span>
  </div>
  <div class="row" style="flex:0;gap:8px">
    <button class="btn danger sm" data-i18n="btn_stop" onclick="interruptComfy()">■ Parar ComfyUI</button>
    <button class="btn sec sm" data-i18n="btn_refresh" onclick="refreshAll()">↻ Atualizar</button>
    <button class="btn sec sm" id="langBtn" onclick="toggleLang()">PT-BR / EN</button>
  </div>
</header>

<nav>
  <button class="active" data-tab="dash" data-i18n="tab_dash" onclick="openTab('dash', this)">1. Painel &amp; GPU</button>
  <button data-tab="chat" data-i18n="tab_chat" onclick="openTab('chat', this)">2. Chat &amp; Prompt IA</button>
  <button data-tab="models" data-i18n="tab_models" onclick="openTab('models', this)">3. Modelos (API)</button>
  <button data-tab="images" data-i18n="tab_images" onclick="openTab('images', this)">4. Imagens &amp; Flux</button>
  <button data-tab="video" data-i18n="tab_video" onclick="openTab('video', this)">5. Vídeo</button>
  <button data-tab="workflows" data-i18n="tab_workflows" onclick="openTab('workflows', this)">6. Workflows &amp; Ferramentas</button>
  <button data-tab="history" data-i18n="tab_history" onclick="openTab('history', this)">7. Histórico &amp; Fila</button>
  <button data-tab="config" data-i18n="tab_config" onclick="openTab('config', this)">8. Config &amp; Perfil</button>
</nav>

<main>
  <!-- TAB 1: DASHBOARD & HARDWARE -->
  <section id="tab-dash" class="tab active">
    <div class="grid">
      <div class="card">
        <h2 data-i18n="hw_title">Hardware &amp; Otimização Multi-GPU</h2>
        <div id="hwSummary" class="muted">Detectando GPU e RAM...</div>
        <label data-i18n="lbl_comfy_flags">Flags recomendadas para iniciar o ComfyUI</label>
        <pre id="comfyFlags">-</pre>
        <label data-i18n="lbl_ollama_env">Variáveis recomendadas para o Ollama</label>
        <pre id="ollamaEnv">-</pre>
        <button class="btn sec sm" data-i18n="btn_apply_hw" onclick="applyHardwarePreset()">Aplicar perfil da minha GPU nas abas</button>
        <div id="hwWarnings"></div>
      </div>
      <div class="card">
        <h2 data-i18n="svc_title">Serviços Locais &amp; Revezamento de VRAM</h2>
        <div id="svcList">Verificando...</div>
        <div class="row" style="margin-top:12px">
          <button class="btn sec sm" data-i18n="btn_free_cache" onclick="freeVram(false)">Limpar cache ComfyUI</button>
          <button class="btn sec sm" data-i18n="btn_unload" onclick="freeVram(true)">Descarregar ComfyUI</button>
          <button class="btn sec sm" data-i18n="btn_unload_llm" onclick="unloadOllama()">Descarregar Ollama VRAM</button>
        </div>
        <p class="muted" style="margin-top:10px" data-i18n="vram_tip">Modo Revezamento (VRAM Relay): descarrega o Ollama antes do ComfyUI e vice-versa para rodar LLMs + Imagens/Vídeo sem estourar placas de 4–8 GB.</p>
      </div>
    </div>
  </section>

  <!-- TAB 2: LOCAL CHAT & PROMPT ASSISTANT -->
  <section id="tab-chat" class="tab">
    <div class="grid2">
      <div class="card">
        <h2 data-i18n="chat_title">Chat Local (Ollama / llama.cpp / LM Studio)</h2>
        <div class="row">
          <div>
            <label>Backend LLM Local</label>
            <select id="llmBackend" onchange="loadLlmModels()">
              <option value="ollama">Ollama (127.0.0.1:11434)</option>
              <option value="openai">OpenAI-compatible / llama-server (127.0.0.1:8081)</option>
            </select>
          </div>
          <div>
            <label>Modelo Local</label>
            <select id="llmModel"></select>
          </div>
        </div>
        <div class="row" style="margin-top:6px">
          <div>
            <label>☁️ Provedor Nuvem (BYOK Opt-in)</label>
            <select id="chatCloudProv"><option value="">(100% Local — sem nuvem)</option></select>
          </div>
          <div>
            <label>Modelo Nuvem (opcional)</label>
            <input id="chatCloudModel" placeholder="padrão do provedor">
          </div>
        </div>
        <div id="chatBox" class="chat-box"><span class="muted">Converse localmente com privacidade total em loopback.</span></div>
        <div id="chatMeta" class="muted" style="font-size:12px;margin:4px 0"></div>
        <div class="row">
          <input id="chatInput" placeholder="Digite sua mensagem... (Enter ou Ctrl+Enter)" onkeydown="if(event.key==='Enter' && !event.shiftKey)sendChat()">
          <button class="btn" id="chatSendBtn" style="flex:0 0 auto" onclick="sendChat()">Enviar</button>
          <button class="btn danger sm" id="chatStopBtn" style="flex:0 0 auto;display:none" onclick="stopChat()">■ Parar</button>
          <button class="btn sec sm" style="flex:0 0 auto" onclick="exportChatMd()">Exportar .md</button>
          <button class="btn sec sm" style="flex:0 0 auto" onclick="clearChat()">Limpar</button>
        </div>
        <label class="check"><input type="checkbox" id="chatRelay" checked> <span data-i18n="chk_relay_llm">Modo Revezamento: liberar VRAM do ComfyUI antes do chat</span></label>
        <label class="check"><input type="checkbox" id="chatAllowCloud"> <span>☁️ Permitir envio à API de Nuvem selecionada (BYOK opt-in; chaves apenas via variável de ambiente)</span></label>
      </div>

      <div class="card">
        <h2 data-i18n="enh_title">✨ Melhorador de Prompts (PT-BR → EN otimizado)</h2>
        <label>Ideia curta (em qualquer idioma)</label>
        <textarea id="enhIdea" placeholder="Ex: barco de papel vermelho numa poça de chuva à noite com reflexos neon"></textarea>
        <div class="row">
          <div><label>Modo</label><select id="enhMode"><option value="image">Imagem (SD/SDXL/Flux)</option><option value="video">Vídeo (Wan/LTX/MiniMax)</option></select></div>
          <div><label>Estilo</label><select id="enhStyle"><option>cinematic</option><option>photorealistic</option><option>anime</option><option>watercolour illustration</option><option>3d render</option></select></div>
        </div>
        <button class="btn" style="margin-top:8px;width:100%" onclick="runEnhanceWorkbench()">✨ Expandir Prompt com LLM</button>
        <label>Prompt Positivo</label>
        <textarea id="enhPos"></textarea>
        <label>Prompt Negativo</label>
        <input id="enhNeg">
        <div class="row" style="margin-top:8px">
          <button class="btn sec sm" onclick="sendEnhancedTo('image')">→ Usar em Imagens</button>
          <button class="btn sec sm" onclick="sendEnhancedTo('video')">→ Usar em Vídeo</button>
        </div>
        <hr style="border:0;border-top:1px solid var(--border);margin:14px 0">
        <h3>👁️ Visão Multimodal (Imagem → Prompt Reverso / OCR)</h3>
        <div class="row">
          <div><label>Imagem local</label><input type="file" id="visFile" accept="image/png,image/jpeg,image/webp"></div>
          <div><label>Tarefa</label><select id="visTask"><option value="reverse-prompt">Prompt Reverso (SD/Flux)</option><option value="describe">Descrever Cena</option><option value="ocr">Extrair Texto (OCR)</option></select></div>
        </div>
        <div class="row" style="margin-top:6px">
          <button class="btn sm" onclick="runVisionUi()">👁️ Analisar Imagem</button>
          <button class="btn sec sm" onclick="sendVisionToImage()">→ Jogar no Prompt de Imagem</button>
        </div>
        <textarea id="visOut" style="margin-top:6px;min-height:70px" placeholder="Resultado da visão multimodal aparecerá aqui..."></textarea>
      </div>
    </div>
  </section>

  <!-- TAB 3: MODELS (API) -->
  <section id="tab-models" class="tab">
    <div class="grid2">
      <div class="card">
        <h2 data-i18n="ollama_title">Ollama — Modelos Locais &amp; Pull via API</h2>
        <div class="row">
          <input id="ollamaPullInput" placeholder="Ex: qwen3:4b ou hf.co/owner/repo:Q4_K_M">
          <button class="btn" style="flex:0 0 auto" data-i18n="btn_pull" onclick="pullOllama()">Baixar via API</button>
        </div>
        <h3 style="margin-top:14px" data-i18n="ollama_cat">Catálogo recomendado para sua GPU</h3>
        <div id="ollamaCatalog" class="muted">Carregando...</div>
        <h3 style="margin-top:14px" data-i18n="ollama_inst">Instalados no Ollama</h3>
        <div id="ollamaInstalled" class="muted">Carregando...</div>
      </div>

      <div class="card">
        <h2 data-i18n="hf_title">Hugging Face Hub API — Buscar &amp; Baixar Pesos</h2>
        <label data-i18n="lbl_store">Pasta de modelos externa do ComfyUI (--store)</label>
        <input id="storeDir" placeholder="Ex: /caminho/externo/ComfyUI/models">
        <div class="row" style="margin-top:8px">
          <input id="hfQuery" placeholder="Buscar: sd15, sdxl, flux gguf, wan 2.1, ltx...">
          <select id="hfKind" style="max-width:130px">
            <option value="all">Todos / All</option>
            <option value="gguf">GGUF</option>
            <option value="image">Image</option>
            <option value="video">Video</option>
          </select>
          <button class="btn" style="flex:0 0 auto" data-i18n="btn_search_hf" onclick="searchHF()">Buscar HF</button>
        </div>
        <label class="check"><input type="checkbox" id="hfAcceptLic"> <span data-i18n="chk_lic">Confirmo que revisei e aceito a licença do modelo antes de baixar.</span></label>
        <div id="hfResults" class="muted" style="margin-top:8px">Pesquise na API oficial do Hugging Face Hub para listar arquivos verificados por SHA-256.</div>
        <div id="hfInspect" style="margin-top:12px"></div>
      </div>
    </div>

    <div class="card">
      <h2 data-i18n="packs_title">Pacotes Curados Verificados (SHA-256 + Revisão Fixada)</h2>
      <label class="check"><input type="checkbox" id="packAcceptExp"> <span data-i18n="chk_pack_exp">Autorizo pacotes experimentais (Wan 2.1, LTX-Video, MiniMax H3).</span></label>
      <div id="packsList" class="grid"></div>
    </div>
  </section>

  <!-- TAB 4: IMAGES, LORA, ANCHOR CONTINUITY & FLUX -->
  <section id="tab-images" class="tab">
    <div class="grid2">
      <div class="card">
        <h2 data-i18n="img_title">Estúdio de Imagens, Contínuo &amp; LoRAs</h2>
        <div class="row">
          <div><label>Checkpoint (.safetensors)</label><select id="imgCkpt"></select></div>
          <div><label>LoRA opcional</label><select id="imgLora"><option value="">(nenhum / none)</option></select></div>
          <div style="max-width:95px"><label>Força LoRA</label><input id="imgLoraStr" type="number" step="0.05" value="0.8"></div>
        </div>
        <div class="row">
          <div><label data-i18n="lbl_preset">Preset Criativo (v1.0)</label><select id="imgPreset" onchange="applySelectedPreset()"><option value="">(personalizado / custom)</option></select></div>
          <div><label data-i18n="lbl_quality">Qualidade / Velocidade</label><select id="imgQuality" onchange="applySelectedPreset()"><option value="">(manual)</option></select></div>
        </div>
        <label data-i18n="lbl_img_prompt">Prompt (para storyboard contínuo, coloque 1 prompt por linha)</label>
        <div class="row" style="align-items:stretch">
          <textarea id="imgPrompt" placeholder="A red origami boat floating in a puddle, watercolour illustration"></textarea>
          <button class="btn sec sm" style="flex:0 0 auto" onclick="quickEnhanceField('imgPrompt','imgNeg','image')">✨ Melhorar</button>
        </div>
        <label data-i18n="lbl_neg">Prompt negativo</label>
        <input id="imgNeg" value="blurry, low quality, deformed, watermark">
        <div class="pills">
          <button class="btn sec sm" onclick="setImgSize(512,512)">1:1 512</button>
          <button class="btn sec sm" onclick="setImgSize(768,768)">1:1 768</button>
          <button class="btn sec sm" onclick="setImgSize(512,768)">9:16 512×768</button>
          <button class="btn sec sm" onclick="setImgSize(768,512)">16:9 768×512</button>
          <button class="btn sec sm" onclick="setImgSize(1024,1024)">SDXL 1024</button>
        </div>
        <div class="row">
          <div><label>W</label><input id="imgW" type="number" step="64" value="512"></div>
          <div><label>H</label><input id="imgH" type="number" step="64" value="512"></div>
          <div><label>Steps</label><input id="imgSteps" type="number" value="20"></div>
          <div><label>CFG</label><input id="imgCfg" type="number" step="0.5" value="6.0"></div>
        </div>
        <div class="row">
          <div><label>Count</label><input id="imgCount" type="number" min="1" max="50" value="4"></div>
          <div><label>Seed</label><input id="imgSeed" type="number" value="42"></div>
          <div><label>Seed step</label><input id="imgSeedStep" type="number" value="1"></div>
          <div><label>Denoise</label><input id="imgDenoise" type="number" step="0.05" min="0.1" max="1.0" value="0.55"></div>
        </div>
        <div class="row">
          <div><label>Sampler</label><select id="imgSampler"><option>euler</option><option>euler_ancestral</option><option>dpmpp_2m</option><option>dpmpp_2m_sde</option><option>uni_pc</option></select></div>
          <div><label>Scheduler</label><select id="imgSched"><option>normal</option><option>karras</option><option>simple</option><option>sgm_uniform</option></select></div>
          <div><label>Init / Anchor</label><input id="imgInit" placeholder="ComfyUI input/ file"></div>
        </div>
        <input type="file" id="imgUpload" accept="image/png,image/jpeg,image/webp" style="margin-top:6px" onchange="uploadLocalRef(this, 'imgInit')">
        <label class="check"><input type="checkbox" id="imgChain" checked> <span data-i18n="chk_chain">Encadeamento contínuo Img2Img (--chain)</span></label>
        <label class="check"><input type="checkbox" id="imgAnchorFirst" checked> <span data-i18n="chk_anchor">Âncora de identidade no frame 1 (evita deriva em séries longas)</span></label>
        <label class="check"><input type="checkbox" id="imgTiled"> <span data-i18n="chk_tiled">Usar VAEDecodeTiled (GPUs 4–8 GB ou &gt;512 px)</span></label>
        <label class="check"><input type="checkbox" id="imgFree" checked> <span data-i18n="chk_free">Liberar cache VRAM entre frames</span></label>
        <label class="check"><input type="checkbox" id="imgRelay" checked> <span data-i18n="chk_relay">Modo Revezamento: descarregar Ollama antes do ComfyUI</span></label>
        <label class="check"><input type="checkbox" id="imgVideo"> <span data-i18n="chk_mkvid">Montar MP4 com os frames gerados (8 FPS)</span></label>
        <label class="check"><input type="checkbox" id="imgLowMem"> <span data-i18n="chk_lowmem">Permitir tentativa com pouca VRAM (--allow-low-memory)</span></label>
        <div class="row" style="margin-top:8px">
          <button class="btn" data-i18n="btn_gen_img" onclick="generateImages()">Gerar Imagens</button>
          <button class="btn sec" data-i18n="btn_copy_cli" onclick="copyImageCli()">Copiar CLI</button>
        </div>

        <details>
          <summary>Flux / SD3.5 GGUF &amp; FP8 (DualCLIPLoader)</summary>
          <div class="row" style="margin-top:8px">
            <div><label>UNET / GGUF</label><input id="fluxUnet" placeholder="flux1-dev-Q4_K_S.gguf"></div>
            <div><label>Loader</label><select id="fluxLoader"><option value="gguf">UnetLoaderGGUF</option><option value="unet">UNETLoader</option></select></div>
          </div>
          <div class="row">
            <div><label>CLIP 1</label><input id="fluxClip1" value="clip_l.safetensors"></div>
            <div><label>CLIP 2</label><input id="fluxClip2" value="t5xxl_fp8_e4m3fn_scaled.safetensors"></div>
            <div><label>VAE</label><input id="fluxVae" value="ae.safetensors"></div>
          </div>
          <div class="row">
            <div><label>W</label><input id="fluxW" type="number" value="1024"></div>
            <div><label>H</label><input id="fluxH" type="number" value="1024"></div>
            <div><label>Steps</label><input id="fluxSteps" type="number" value="20"></div>
            <div><label>Guidance</label><input id="fluxGuid" type="number" step="0.5" value="3.5"></div>
          </div>
          <button class="btn sm" style="margin-top:8px" onclick="generateFlux()">Gerar com Flux</button>
        </details>

        <details>
          <summary>ControlNet &amp; Inpainting (Máscara)</summary>
          <div class="row" style="margin-top:8px">
            <div><label>ControlNet (.safetensors)</label><select id="imgCtrlNet"><option value="">(desativado / off)</option></select></div>
            <div style="max-width:110px"><label>Força CN</label><input id="imgCtrlStr" type="number" step="0.05" min="0" max="2" value="0.8"></div>
          </div>
          <div class="row">
            <div><label>Imagem guia ControlNet</label><input id="imgCtrlImg" placeholder="ComfyUI input/ file"></div>
            <div><label>Upload guia</label><input type="file" accept="image/png,image/jpeg,image/webp" onchange="uploadLocalRef(this, 'imgCtrlImg')"></div>
          </div>
          <div class="row">
            <div><label>Máscara Inpainting (requer Init)</label><input id="imgMask" placeholder="mask.png em ComfyUI input/"></div>
            <div style="max-width:110px"><label>Canal</label><select id="imgMaskCh"><option value="red">red (B&amp;W)</option><option value="alpha">alpha</option></select></div>
            <div><label>Upload máscara</label><input type="file" accept="image/png,image/jpeg,image/webp" onchange="uploadLocalRef(this, 'imgMask')"></div>
          </div>
          <div style="margin-top:10px;padding:10px;border:1px solid var(--border);border-radius:8px;background:var(--surface2)">
            <b>🖌️ Editor Visual de Máscara (Canvas HTML5)</b>
            <div class="row" style="margin-top:6px">
              <input type="file" id="maskBaseFile" accept="image/png,image/jpeg,image/webp" onchange="loadMaskCanvasImage(this)">
              <label style="margin:0;flex:0 0 auto">Pincel <input id="maskBrush" type="range" min="6" max="64" value="24" style="width:90px"></label>
              <button class="btn sec sm" style="flex:0 0 auto" onclick="clearMaskCanvas()">Limpar</button>
              <button class="btn sm" style="flex:0 0 auto" onclick="applyCanvasMask()">Usar Base + Máscara</button>
            </div>
            <canvas id="maskCanvas" width="384" height="384" style="margin-top:8px;max-width:100%;border-radius:6px;border:1px dashed var(--accent2);cursor:crosshair;background:#090d1a;display:block"></canvas>
            <div id="maskCanvasMsg" class="muted" style="font-size:12px;margin-top:4px">Carregue uma imagem e pinte em branco a região que deseja repintar (Inpainting).</div>
          </div>
        </details>

        <details>
          <summary>☁️ Gerar Imagem em Nuvem (BYOK Opt-in — HF Flux / OpenAI)</summary>
          <div class="row" style="margin-top:8px">
            <div><label>Provedor</label><select id="cloudImgProv"><option value="huggingface">Hugging Face Inference (FLUX.1-schnell)</option><option value="openai">OpenAI Images (gpt-image-1)</option></select></div>
            <div><label>Modelo (opcional)</label><input id="cloudImgModel" placeholder="padrão do provedor"></div>
          </div>
          <label class="check"><input type="checkbox" id="cloudImgAllow"> Autorizo enviar este prompt à API de Nuvem selecionada (requer HF_TOKEN ou OPENAI_API_KEY no ambiente)</label>
          <button class="btn sm" style="margin-top:6px" onclick="generateCloudImageUi()">☁️ Gerar na Nuvem</button>
        </details>

        <details>
          <summary>Upscale 2x / 4x (Modelo ESRGAN ou Lanczos)</summary>
          <div class="row" style="margin-top:8px">
            <div><label>Imagem no ComfyUI input/</label><input id="upImg" placeholder="ComfyUI input/ file"></div>
            <div><label>Upload imagem</label><input type="file" accept="image/png,image/jpeg,image/webp" onchange="uploadLocalRef(this, 'upImg')"></div>
          </div>
          <div class="row">
            <div><label>Modelo Upscaler (opcional)</label><select id="upModel"><option value="">(sem modelo — Lanczos)</option></select></div>
            <div style="max-width:100px"><label>Escala</label><input id="upScale" type="number" step="0.5" min="0.5" max="8" value="2.0"></div>
            <div style="max-width:120px"><label>Método</label><select id="upMethod"><option value="lanczos">lanczos</option><option value="bicubic">bicubic</option></select></div>
          </div>
          <button class="btn sm" style="margin-top:8px" onclick="runUpscaleUi()">Ampliar Imagem (Upscale)</button>
        </details>
      </div>

      <div class="card">
        <h2 data-i18n="gallery_title">Galeria &amp; Progresso ao Vivo (WebSocket)</h2>
        <div id="imgStatus" class="muted">Nenhuma geração iniciada nesta sessão.</div>
        <div id="imgProgWrap" class="prog-wrap" style="display:none"><div id="imgProgBar" class="prog-bar" style="width:0%"></div></div>
        <div id="imgGallery" class="gallery"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: VIDEO STUDIO -->
  <section id="tab-video" class="tab">
    <div class="grid2">
      <div class="card">
        <h2 data-i18n="vid_title">Estúdio de Vídeo Local (Multi-Backend)</h2>
        <label>Backend</label>
        <select id="vidBackend" onchange="applyVideoDefaults()">
          <option value="wan">Wan 2.1 1.3B (Native ComfyUI · 6–12 GB · Apache-2.0)</option>
          <option value="ltxv">LTX-Video 2B Distilled (Fast 8 steps · 6–8 GB)</option>
          <option value="sequence">SD Chained Sequence (Universal · 4 GB+ / CPU)</option>
          <option value="minimax-h3">MiniMax H3 AV (Fixed · Audio+Video · 12+ GB)</option>
        </select>
        <label>Prompt</label>
        <div class="row" style="align-items:stretch">
          <textarea id="vidPrompt" placeholder="A red paper boat drifting smoothly across a puddle in soft morning rain"></textarea>
          <button class="btn sec sm" style="flex:0 0 auto" onclick="quickEnhanceField('vidPrompt','vidNeg','video')">✨ Melhorar</button>
        </div>
        <label data-i18n="lbl_neg">Prompt negativo</label>
        <input id="vidNeg" value="blurry, low quality, distorted, watermark">
        <div class="row">
          <div><label>W</label><input id="vidW" type="number" step="16" value="640"></div>
          <div><label>H</label><input id="vidH" type="number" step="16" value="384"></div>
          <div><label>Frames</label><input id="vidFrames" type="number" value="33"></div>
          <div><label>Steps</label><input id="vidSteps" type="number" value="20"></div>
          <div><label>FPS</label><input id="vidFps" type="number" value="16"></div>
        </div>
        <div class="row">
          <div><label>Model / Checkpoint</label><input id="vidModel" value="wan2.1_t2v_1.3B_fp16.safetensors"></div>
          <div><label>Text Encoder (CLIP)</label><input id="vidClip" value="umt5_xxl_fp8_e4m3fn_scaled.safetensors"></div>
          <div><label>VAE</label><input id="vidVae" value="wan_2.1_vae.safetensors"></div>
        </div>
        <div class="row">
          <div><label>Loader</label><select id="vidLoader"><option value="unet">UNETLoader (.safetensors)</option><option value="gguf">UnetLoaderGGUF (.gguf)</option></select></div>
          <div><label>CLIP Device</label><select id="vidClipDev"><option value="cpu">CPU (saves VRAM)</option><option value="default">GPU (default)</option></select></div>
          <div><label>Reference image</label><input id="vidRef" placeholder="ComfyUI input/ file"></div>
        </div>
        <input type="file" id="vidUpload" accept="image/png,image/jpeg,image/webp" style="margin-top:6px" onchange="uploadLocalRef(this, 'vidRef')">
        <label class="check"><input type="checkbox" id="vidTiled" checked> <span data-i18n="chk_vtiled">Usar VAEDecodeTiled (reduz picos de VRAM)</span></label>
        <label class="check"><input type="checkbox" id="vidRelay" checked> <span data-i18n="chk_relay">Modo Revezamento: descarregar Ollama antes do vídeo</span></label>
        <label class="check"><input type="checkbox" id="vidExp"> <span data-i18n="chk_vexp">Autorizo backend experimental (--allow-experimental)</span></label>
        <label class="check"><input type="checkbox" id="vidLowMem"> <span data-i18n="chk_lowmem">Permitir tentativa com pouca VRAM (--allow-low-memory)</span></label>
        <div class="row" style="margin-top:8px">
          <button class="btn sec" data-i18n="btn_preflight" onclick="videoPreflight()">1. Verificar Nós &amp; Pesos</button>
          <button class="btn" data-i18n="btn_gen_vid" onclick="generateVideo()">2. Gerar Vídeo</button>
          <button class="btn sec" data-i18n="btn_copy_cli" onclick="copyVideoCli()">Copiar CLI</button>
        </div>
      </div>

      <div class="card">
        <h2 data-i18n="vid_diag_title">Diagnóstico Preflight &amp; Player</h2>
        <div id="vidPreflight" class="muted">Clique em "Verificar Nós &amp; Pesos" antes de renderizar.</div>
        <div id="vidStatus" class="muted" style="margin-top:10px"></div>
        <div id="vidProgWrap" class="prog-wrap" style="display:none"><div id="vidProgBar" class="prog-bar" style="width:0%"></div></div>
        <div id="vidPlayer" style="margin-top:12px"></div>
      </div>
    </div>
  </section>

  <!-- TAB 6: WORKFLOWS, PIPELINES, RAG & TTS -->
  <section id="tab-workflows" class="tab">
    <div class="grid2">
      <div class="card">
        <h2 data-i18n="wf_title">Importador de Workflows ComfyUI (API JSON)</h2>
        <label>Cole o JSON (Export API no ComfyUI) ou selecione arquivo</label>
        <input type="file" accept=".json" onchange="loadWfFile(this)">
        <textarea id="wfJson" style="margin-top:6px;min-height:110px" placeholder='{"1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"..."}}}'></textarea>
        <div class="row" style="margin-top:8px">
          <button class="btn sec" onclick="inspectWorkflow()">Extrair Campos &amp; Preflight</button>
          <button class="btn" onclick="runWorkflow()">Executar Workflow</button>
        </div>
        <div id="wfFields" style="margin-top:10px"></div>
      </div>

      <div class="card">
        <h2 data-i18n="pipe_title">Pipeline 1-Clique: Ideia → Storyboard → Vídeo MP4</h2>
        <label>Descreva sua história</label>
        <textarea id="pipeIdea" placeholder="Um robô explorando uma floresta iluminada por vaga-lumes ao entardecer"></textarea>
        <div class="row">
          <div><label>Cenas (frames)</label><input id="pipeFrames" type="number" min="2" max="16" value="4"></div>
          <div><label>Estilo</label><input id="pipeStyle" value="cinematic"></div>
        </div>
        <button class="btn" style="margin-top:8px;width:100%" onclick="runStoryboardPipe()">Rodar Pipeline Storyboard → MP4</button>
        <div id="pipeStatus" class="muted" style="margin-top:8px"></div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>📚 Perguntas sobre Documentos Offline (RAG Híbrido)</h2>
        <label>Caminhos (.txt, .md, .pdf ou pasta — 1 por linha)</label>
        <textarea id="ragPaths" placeholder="notas.md&#10;manual.pdf"></textarea>
        <label>Pergunta</label>
        <input id="ragQuestion" placeholder="Quais são os requisitos principais?">
        <div class="row" style="margin-top:6px">
          <label class="check" style="margin:0"><input type="checkbox" id="ragHybrid"> RAG Híbrido (BM25 + Embeddings Ollama)</label>
          <input id="ragEmbedModel" value="nomic-embed-text" style="max-width:180px" placeholder="nomic-embed-text">
        </div>
        <button class="btn sm" style="margin-top:8px" onclick="runDocsQa()">Perguntar ao LLM Local</button>
        <pre id="ragAnswer" style="margin-top:8px;display:none"></pre>
      </div>
      <div class="card">
        <h2>🎙️ Narração Local Leve (Piper ONNX / SAPI / espeak)</h2>
        <label>Texto para narrar</label>
        <textarea id="ttsText" placeholder="Olá! Esta narração foi gerada 100% localmente."></textarea>
        <div class="row">
          <div><label>Motor</label><select id="ttsEngine"><option value="auto">auto</option><option value="piper">piper (ONNX)</option><option value="sapi">sapi (Windows)</option><option value="espeak">espeak-ng</option></select></div>
          <div><label>Saída (.wav)</label><input id="ttsOut" placeholder="narracao.wav"></div>
        </div>
        <label>Modelo .onnx (apenas para Piper)</label>
        <input id="ttsVoice" placeholder="/caminho/pt_BR-faber-medium.onnx">
        <button class="btn sm" style="margin-top:8px" onclick="runSpeak()">Gerar Áudio WAV</button>
        <div id="ttsMsg" class="muted" style="margin-top:6px"></div>
      </div>
      <div class="card">
        <h2>📄 Mesclar PDFs &amp; Atalhos CLI</h2>
        <label>PDF de saída (novo)</label>
        <input id="pdfOut" placeholder="combinado.pdf">
        <label>PDFs de entrada (1 por linha)</label>
        <textarea id="pdfIns" placeholder="parte1.pdf&#10;parte2.pdf"></textarea>
        <button class="btn sm" style="margin-top:8px" onclick="mergePdfUi()">Mesclar PDFs</button>
        <div id="pdfMsg" class="muted" style="margin-top:6px"></div>
        <hr style="border:0;border-top:1px solid var(--border);margin:12px 0">
        <h3>⚡ Benchmark Multi-GPU Comunitário</h3>
        <div class="row">
          <button class="btn sec sm" onclick="runBenchmarkUi(true)">Dry-Run (Hardware)</button>
          <button class="btn sm" onclick="runBenchmarkUi(false)">Rodar Benchmark</button>
        </div>
        <pre id="benchOut" style="margin-top:8px;display:none"></pre>
      </div>
    </div>
  </section>

  <!-- TAB 7: HISTORY & JOBS -->
  <section id="tab-history" class="tab">
    <div class="card">
      <h2 data-i18n="hist_title">Histórico Persistente (SQLite Local) &amp; Comparação</h2>
      <div class="row">
        <input id="histQuery" placeholder="Filtrar por prompt, modelo ou tag...">
        <select id="histKind" style="max-width:150px"><option value="">Todos</option><option value="image">image</option><option value="flux">flux</option><option value="video">video</option><option value="workflow">workflow</option><option value="upscale">upscale</option></select>
        <label class="check" style="margin:0;flex:0 0 auto"><input type="checkbox" id="histFavOnly" onchange="loadHistory()"> ★ Favoritos</label>
        <button class="btn sec sm" style="flex:0 0 auto" onclick="loadHistory()">Buscar</button>
        <button class="btn sec sm" style="flex:0 0 auto" onclick="exportHistory('json')">Export JSON</button>
        <button class="btn sec sm" style="flex:0 0 auto" onclick="exportHistory('csv')">Export CSV</button>
      </div>
      <div id="compareSliderBox" style="margin-top:10px;display:none"></div>
      <div id="compareBox" class="grid2" style="margin-top:10px;display:none"></div>
      <div id="histList" style="margin-top:10px" class="muted">Carregando histórico...</div>
    </div>
    <div class="card">
      <h2 data-i18n="jobs_title">Fila de Tarefas em Segundo Plano</h2>
      <div id="jobsList" class="muted">Nenhuma tarefa registrada ainda.</div>
    </div>
  </section>

  <!-- TAB 8: PERSISTENT CONFIG & PROFILE -->
  <section id="tab-config" class="tab">
    <div class="card">
      <h2 data-i18n="cfg_title">Configurações Persistentes, Nuvem BYOK &amp; Gateway OpenAI (v1.1)</h2>
      <p class="muted">Salvas fora do repositório em <code id="cfgPath">-</code>. Chaves e tokens (como <code>OPENAI_API_KEY</code>, <code>GEMINI_API_KEY</code>, <code>HF_TOKEN</code>) <b>nunca</b> são gravados neste arquivo.</p>
      <div class="grid2">
        <div>
          <label>ComfyUI URL (loopback)</label><input id="cfgComfyUrl">
          <label>Ollama URL (loopback)</label><input id="cfgOllamaUrl">
          <label>OpenAI-compatible / llama-server URL</label><input id="cfgOpenaiUrl">
          <label>Pasta externa de modelos (models_dir)</label><input id="cfgModelsDir" placeholder="/caminho/externo/modelos">
          <label>Modo de Roteamento Híbrido</label>
          <select id="cfgRouting"><option value="local-only">local-only (100% offline padrão)</option><option value="local-first">local-first (fallback nuvem se opt-in)</option><option value="cloud">cloud (provedor BYOK padrão)</option></select>
        </div>
        <div>
          <label>Idioma padrão</label><select id="cfgLang"><option value="pt-BR">Português (pt-BR)</option><option value="en">English (en)</option></select>
          <label>Backend LLM padrão</label><select id="cfgLlmBackend"><option value="auto">auto</option><option value="ollama">ollama</option><option value="openai">openai</option></select>
          <label>Provedor Nuvem Padrão (BYOK)</label><select id="cfgCloudProv"><option value="">(nenhum)</option><option value="openai">openai</option><option value="openrouter">openrouter</option><option value="groq">groq</option><option value="deepseek">deepseek</option><option value="gemini">gemini</option><option value="anthropic">anthropic</option></select>
          <label>Modelo de Embeddings (RAG Híbrido)</label><input id="cfgEmbedModel" value="nomic-embed-text">
          <label>Qualidade padrão</label><select id="cfgQuality"><option value="fast-draft">fast-draft</option><option value="balanced">balanced</option><option value="high-detail">high-detail</option></select>
          <label>Porta do Web Studio</label><input id="cfgWebPort" type="number" min="1024" max="65535" value="8765">
          <label class="check"><input type="checkbox" id="cfgRelayVram" checked> Ativar VRAM Relay por padrão</label>
        </div>
      </div>
      <div class="row" style="margin-top:12px">
        <button class="btn" onclick="saveConfigUi()">Salvar Configurações</button>
        <button class="btn danger sm" style="flex:0 0 auto" onclick="resetConfigUi()">Restaurar Padrões</button>
      </div>
      <div id="cfgMsg" style="margin-top:8px"></div>
      <hr style="border:0;border-top:1px solid var(--border);margin:14px 0">
      <h3>☁️ Provedores BYOK (Status das Variáveis de Ambiente) &amp; Gateway OpenAI Local</h3>
      <p class="muted">Gateway OpenAI-compatible ativo em <code id="gatewayUrl">-</code> (use <code>Authorization: Bearer &lt;token da sessão&gt;</code> em clientes locais como VS Code / Continue / Obsidian).</p>
      <div id="cloudProvidersTable" class="muted">Carregando provedores...</div>
    </div>
  </section>
</main>

<script>
const TOKEN = "__COMMUNITY_TOKEN__";
let lang = "pt";
let lastHardware = null;
let chatHistory = [];
let chatAbort = null;
let presetCatalog = {styles: [], qualities: []};
let compareSlots = [];
let histCache = {};

const I18N = {
  pt: {
    btn_stop: "■ Parar ComfyUI", btn_refresh: "↻ Atualizar",
    tab_dash: "1. Painel & GPU", tab_chat: "2. Chat & Prompt IA", tab_models: "3. Modelos (API)",
    tab_images: "4. Imagens & Flux", tab_video: "5. Vídeo", tab_workflows: "6. Workflows & Ferramentas", tab_history: "7. Histórico & Fila", tab_config: "8. Config & Perfil",
    hw_title: "Hardware & Otimização Multi-GPU", lbl_comfy_flags: "Flags recomendadas para iniciar o ComfyUI",
    lbl_ollama_env: "Variáveis recomendadas para o Ollama", btn_apply_hw: "Aplicar perfil da minha GPU nas abas",
    svc_title: "Serviços Locais & Revezamento de VRAM", btn_free_cache: "Limpar cache ComfyUI", btn_unload: "Descarregar ComfyUI", btn_unload_llm: "Descarregar Ollama VRAM",
    chat_title: "Chat Local (Ollama / llama.cpp / LM Studio)", enh_title: "✨ Melhorador de Prompts (PT-BR → EN otimizado)",
    ollama_title: "Ollama — Modelos Locais & Pull via API", btn_pull: "Baixar via API",
    hf_title: "Hugging Face Hub API — Buscar & Baixar Pesos", btn_search_hf: "Buscar HF",
    packs_title: "Pacotes Curados Verificados (SHA-256 + Revisão Fixada)",
    img_title: "Estúdio de Imagens, Contínuo & LoRAs", btn_gen_img: "Gerar Imagens", btn_copy_cli: "Copiar CLI",
    lbl_preset: "Preset Criativo (v1.0)", lbl_quality: "Qualidade / Velocidade",
    gallery_title: "Galeria & Progresso ao Vivo (WebSocket)", vid_title: "Estúdio de Vídeo Local (Multi-Backend)",
    btn_preflight: "1. Verificar Nós & Pesos", btn_gen_vid: "2. Gerar Vídeo",
    wf_title: "Importador de Workflows ComfyUI (API JSON)", pipe_title: "Pipeline 1-Clique: Ideia → Storyboard → Vídeo MP4",
    hist_title: "Histórico Persistente (SQLite Local) & Comparação", jobs_title: "Fila de Tarefas em Segundo Plano",
    cfg_title: "Configurações Persistentes & Perfil Local (v1.0)",
  },
  en: {
    btn_stop: "■ Stop ComfyUI", btn_refresh: "↻ Refresh",
    tab_dash: "1. Dashboard & GPU", tab_chat: "2. Chat & Prompt AI", tab_models: "3. Models (API)",
    tab_images: "4. Images & Flux", tab_video: "5. Video", tab_workflows: "6. Workflows & Tools", tab_history: "7. History & Queue", tab_config: "8. Config & Profile",
    hw_title: "Hardware & Multi-GPU Optimization", lbl_comfy_flags: "Recommended ComfyUI launch flags",
    lbl_ollama_env: "Recommended Ollama environment variables", btn_apply_hw: "Apply my GPU profile to forms",
    svc_title: "Local Services & VRAM Relay", btn_free_cache: "Clear ComfyUI Cache", btn_unload: "Unload ComfyUI", btn_unload_llm: "Unload Ollama VRAM",
    chat_title: "Local Chat (Ollama / llama.cpp / LM Studio)", enh_title: "✨ Prompt Enhancer (Any Language → Optimized EN)",
    ollama_title: "Ollama — Local Models & API Pull", btn_pull: "Pull via API",
    hf_title: "Hugging Face Hub API — Search & Verified Download", btn_search_hf: "Search HF",
    packs_title: "Curated Verified Model Packs (SHA-256 + Pinned Revision)",
    img_title: "Image Studio, Continuous & LoRAs", btn_gen_img: "Generate Images", btn_copy_cli: "Copy CLI",
    lbl_preset: "Creative Preset (v1.0)", lbl_quality: "Quality / Speed",
    gallery_title: "Gallery & Live Progress (WebSocket)", vid_title: "Local Video Studio (Multi-Backend)",
    btn_preflight: "1. Preflight Check", btn_gen_vid: "2. Generate Video",
    wf_title: "ComfyUI API Workflow Importer (JSON)", pipe_title: "1-Click Pipeline: Idea → Storyboard → MP4 Video",
    hist_title: "Persistent Local History (SQLite) & Compare", jobs_title: "Background Job Queue",
    cfg_title: "Persistent Local Settings & Profile (v1.0)",
  }
};

function applyI18n() {
  const dict = I18N[lang] || I18N.pt;
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const k = el.getAttribute("data-i18n");
    if (dict[k]) el.textContent = dict[k];
  });
}

function openTab(id, btn) {
  document.querySelectorAll(".tab").forEach(el => el.classList.remove("active"));
  document.querySelectorAll("nav button").forEach(el => el.classList.remove("active"));
  document.getElementById("tab-" + id).classList.add("active");
  if (btn) btn.classList.add("active");
  else document.querySelector(`nav button[data-tab="${id}"]`)?.classList.add("active");
  if (id === "history") loadHistory();
  if (id === "config") loadConfigUi();
}

function toggleLang() {
  lang = lang === "pt" ? "en" : "pt";
  document.getElementById("langBtn").textContent = lang === "pt" ? "PT-BR / EN" : "EN / PT-BR";
  applyI18n();
  refreshAll();
}

function setImgSize(w, h) {
  document.getElementById("imgW").value = w;
  document.getElementById("imgH").value = h;
  if (w > 512 || h > 512) document.getElementById("imgTiled").checked = true;
}

function copyText(text) {
  navigator.clipboard?.writeText(text).then(() => alert("Copied:\\n" + text)).catch(() => prompt("CLI:", text));
}

async function apiGet(path) { return await (await fetch(path)).json(); }
async function apiPost(path, body) {
  return await (await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Community-Token": TOKEN},
    body: JSON.stringify(body || {})
  })).json();
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[m])); }

function applyHardwarePreset() {
  if (!lastHardware) return;
  const img = lastHardware.image_defaults || {};
  const vid = lastHardware.video_defaults || {};
  document.getElementById("imgW").value = img.width || 512;
  document.getElementById("imgH").value = img.height || 512;
  document.getElementById("imgSteps").value = img.steps || 20;
  document.getElementById("imgTiled").checked = Boolean(img.tiled_vae);
  if (vid.backend) { document.getElementById("vidBackend").value = vid.backend; applyVideoDefaults(); }
  document.getElementById("vidW").value = vid.width || 640;
  document.getElementById("vidH").value = vid.height || 384;
  document.getElementById("vidFrames").value = vid.frames || 33;
  document.getElementById("vidSteps").value = vid.steps || 20;
  document.getElementById("vidClipDev").value = vid.clip_device || "cpu";
  document.getElementById("vidTiled").checked = Boolean(vid.tiled_vae);
  alert(lang === "pt" ? "Perfil da GPU aplicado." : "GPU profile applied.");
}

async function refreshAll() {
  const h = await apiGet("/api/health");
  if (h.ok) {
    const hw = h.hardware;
    lastHardware = hw;
    const gpu = hw.primary_gpu;
    const gpuLine = gpu
      ? `<b>${esc(gpu.name)}</b> · ${esc(gpu.vendor)}/${esc(gpu.backend)} · ${gpu.vram_total_mib} MiB VRAM` + (gpu.vram_free_mib != null ? ` (${gpu.vram_free_mib} MiB free)` : "")
      : "<b>CPU-only</b>";
    const disk = h.disk;
    const diskLine = disk ? `<p>Disco (${esc(disk.probe_path)}): <b>${disk.free_gib} GiB</b> livres / ${disk.total_gib} GiB ${disk.fits_disk ? '<span class="badge b-ok">OK</span>' : '<span class="badge b-warn">Pouco espaço</span>'}</p>` : "";
    document.getElementById("hwSummary").innerHTML =
      `<p><span class="badge b-info">${esc(hw.tier)}</span> ${esc(lang === "pt" ? hw.label_pt : hw.label_en)}</p>` +
      `<p>${gpuLine} · RAM: ${(hw.ram_total_mib/1024).toFixed(1)} GiB</p>${diskLine}`;
    document.getElementById("comfyFlags").textContent = "python main.py " + (hw.comfyui_args || []).join(" ");
    document.getElementById("ollamaEnv").textContent = Object.entries(hw.ollama_env || {}).map(([k,v]) => `${k}=${v}`).join("\\n");
    document.getElementById("hwWarnings").innerHTML = (hw.warnings || []).map(w => `<p class="badge b-warn" style="display:block;margin:6px 0;white-space:normal">${esc(w)}</p>`).join("");
    const q = h.queue || {running:0, pending:0};
    const imgOn = Boolean(h.services?.images?.reachable);
    document.getElementById("queuePill").textContent = imgOn ? `ComfyUI: ${q.running} run / ${q.pending} queue` : "ComfyUI: offline";
    const svcs = Object.entries(h.services || {}).map(([name, info]) =>
      `<tr><td><b>${esc(name)}</b></td><td>${esc(info.url)}</td><td><span class="badge ${info.reachable ? 'b-ok' : 'b-err'}">${info.reachable ? 'ONLINE' : 'offline'}</span></td></tr>`
    ).join("");
    document.getElementById("svcList").innerHTML = `<table><tr><th>Service</th><th>Loopback</th><th>Status</th></tr>${svcs}</table>`;
  }
  loadComfyModels();
  loadPresets();
  loadLlmModels();
  loadCloudProviders();
  loadOllama();
  loadPacks();
  loadConfigUi();
  refreshJobs();
}

async function unloadOllama() {
  const res = await apiPost("/api/llm/unload", {});
  alert(res.ok ? `VRAM Relay: unloaded [${(res.unloaded||[]).join(", ") || "none"}]` : res.error);
  refreshAll();
}
async function interruptComfy() {
  const res = await apiPost("/api/comfyui/interrupt", {clear_queue: true});
  alert(res.ok ? "ComfyUI interrupted." : res.error);
  refreshAll();
}
async function freeVram(unload) {
  const res = await apiPost("/api/comfyui/free", {unload_models: unload});
  alert(res.ok ? "ComfyUI VRAM cleared." : res.error);
  refreshAll();
}

async function loadLlmModels() {
  const backend = document.getElementById("llmBackend").value;
  const res = await apiGet(`/api/llm/models?backend=${encodeURIComponent(backend)}`);
  const sel = document.getElementById("llmModel");
  const models = res.models || [];
  sel.innerHTML = models.length ? models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join("") : `<option value="">(${backend} offline / no models)</option>`;
}

function renderChat() {
  const box = document.getElementById("chatBox");
  box.innerHTML = chatHistory.length
    ? chatHistory.map(m => `<div class="msg ${m.role === 'user' ? 'user' : 'assistant'}"><b>${m.role}:</b> ${esc(m.content)}</div>`).join("")
    : `<span class="muted">Converse localmente com privacidade total em loopback.</span>`;
  box.scrollTop = box.scrollHeight;
}
function clearChat() { chatHistory = []; document.getElementById("chatMeta").textContent = ""; renderChat(); }
function stopChat() { if (chatAbort) { chatAbort.abort(); chatAbort = null; } }
function exportChatMd() {
  if (!chatHistory.length) return alert("Chat vazio.");
  const md = chatHistory.map(m => `### ${m.role.toUpperCase()}\n\n${m.content}\n`).join("\n");
  const blob = new Blob([md], {type: "text/markdown;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "ia-local-chat.md";
  a.click();
}
async function sendChat() {
  const inp = document.getElementById("chatInput");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  chatHistory.push({role: "user", content: text});
  const replyMsg = {role: "assistant", content: ""};
  chatHistory.push(replyMsg);
  renderChat();
  chatAbort = new AbortController();
  document.getElementById("chatStopBtn").style.display = "inline-block";
  document.getElementById("chatMeta").textContent = "Streaming...";
  try {
    const cProv = document.getElementById("chatCloudProv")?.value || null;
    const allowCld = Boolean(document.getElementById("chatAllowCloud")?.checked);
    const modelSel = cProv ? (document.getElementById("chatCloudModel")?.value.trim() || null) : (document.getElementById("llmModel").value || null);
    const resp = await fetch("/api/llm/chat/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Community-Token": TOKEN},
      body: JSON.stringify({
        messages: chatHistory.slice(0, -1),
        model: modelSel,
        backend: document.getElementById("llmBackend").value,
        relay_vram: document.getElementById("chatRelay").checked,
        cloud_provider: cProv,
        allow_cloud: allowCld,
      }),
      signal: chatAbort.signal,
    });
    if (!resp.ok || !resp.body) {
      const err = await resp.json().catch(() => ({error: "HTTP " + resp.status}));
      replyMsg.content = "Error: " + (err.error || resp.statusText);
      renderChat();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const parts = buf.split("\\n\\n");
      buf = parts.pop() || "";
      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        try {
          const evt = JSON.parse(line.slice(5).trim());
          if (evt.error) { replyMsg.content += "\\n[Error: " + evt.error + "]"; }
          else if (evt.delta) { replyMsg.content += evt.delta; }
          if (evt.done && evt.elapsed_seconds != null) {
            const usd = evt.estimated_usd ? ` · ~$${evt.estimated_usd}` : "";
            document.getElementById("chatMeta").textContent = `${evt.backend}/${evt.model} · ${evt.eval_count || 0} tok · ${evt.elapsed_seconds}s (${evt.tokens_per_sec || 0} tok/s)${usd}`;
            if (evt.used_cloud) loadCloudProviders();
          }
          renderChat();
        } catch (_) {}
      }
    }
  } catch (e) {
    if (e.name === "AbortError") document.getElementById("chatMeta").textContent = "Interrompido.";
    else { replyMsg.content = "Error: " + e.message; renderChat(); }
  } finally {
    chatAbort = null;
    document.getElementById("chatStopBtn").style.display = "none";
  }
}

async function runEnhanceWorkbench() {
  const idea = document.getElementById("enhIdea").value.trim();
  if (!idea) return;
  document.getElementById("enhPos").value = "Expanding prompt via local LLM...";
  const res = await apiPost("/api/llm/enhance", {
    idea, mode: document.getElementById("enhMode").value, style: document.getElementById("enhStyle").value,
    model: document.getElementById("llmModel").value || null, backend: document.getElementById("llmBackend").value,
    relay_vram: document.getElementById("chatRelay").checked,
  });
  if (!res.ok) return alert(res.error);
  document.getElementById("enhPos").value = res.enhanced.positive;
  document.getElementById("enhNeg").value = res.enhanced.negative;
}
function sendEnhancedTo(target) {
  if (target === "image") {
    document.getElementById("imgPrompt").value = document.getElementById("enhPos").value;
    document.getElementById("imgNeg").value = document.getElementById("enhNeg").value;
    openTab("images");
  } else {
    document.getElementById("vidPrompt").value = document.getElementById("enhPos").value;
    document.getElementById("vidNeg").value = document.getElementById("enhNeg").value;
    openTab("video");
  }
}
async function quickEnhanceField(promptId, negId, mode) {
  const idea = document.getElementById(promptId).value.trim();
  if (!idea) return alert("Digite uma ideia curta primeiro.");
  const res = await apiPost("/api/llm/enhance", {
    idea, mode, style: "cinematic",
    model: document.getElementById("llmModel").value || null,
    backend: document.getElementById("llmBackend").value,
    relay_vram: true,
  });
  if (!res.ok) return alert(res.error);
  document.getElementById(promptId).value = res.enhanced.positive;
  if (negId) document.getElementById(negId).value = res.enhanced.negative;
}

async function loadComfyModels() {
  const res = await apiGet("/api/comfyui/models");
  const ckpts = res.models?.checkpoints || [];
  const loras = res.models?.loras || [];
  const cns = res.models?.controlnet || [];
  const ups = res.models?.upscale_models || [];
  document.getElementById("imgCkpt").innerHTML = ckpts.length
    ? ckpts.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("")
    : `<option value="v1-5-pruned-emaonly-fp16.safetensors">v1-5-pruned-emaonly-fp16.safetensors (offline)</option>`;
  document.getElementById("imgLora").innerHTML = `<option value="">(nenhum / none)</option>` + loras.map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
  document.getElementById("imgCtrlNet").innerHTML = `<option value="">(desativado / off)</option>` + cns.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  document.getElementById("upModel").innerHTML = `<option value="">(sem modelo — Lanczos)</option>` + ups.map(u => `<option value="${esc(u)}">${esc(u)}</option>`).join("");
}

async function loadPresets() {
  const res = await apiGet("/api/presets");
  if (!res.ok) return;
  presetCatalog = {styles: res.styles || [], qualities: res.qualities || []};
  document.getElementById("imgPreset").innerHTML = `<option value="">(personalizado / custom)</option>` +
    presetCatalog.styles.map(p => `<option value="${esc(p.id)}">${esc(lang === "pt" ? p.name_pt : p.name_en)}</option>`).join("");
  document.getElementById("imgQuality").innerHTML = `<option value="">(manual)</option>` +
    presetCatalog.qualities.map(q => `<option value="${esc(q.id)}">${esc(lang === "pt" ? q.name_pt : q.name_en)}</option>`).join("");
}

function applySelectedPreset() {
  const sid = document.getElementById("imgPreset").value;
  const qid = document.getElementById("imgQuality").value;
  const s = presetCatalog.styles.find(x => x.id === sid);
  const q = presetCatalog.qualities.find(x => x.id === qid);
  if (s) {
    document.getElementById("imgSteps").value = s.steps;
    document.getElementById("imgCfg").value = s.cfg;
    document.getElementById("imgSampler").value = s.sampler;
    document.getElementById("imgSched").value = s.scheduler;
  }
  if (q) {
    document.getElementById("imgSteps").value = q.steps;
    document.getElementById("imgCfg").value = q.cfg;
    document.getElementById("imgSampler").value = q.sampler;
    document.getElementById("imgSched").value = q.scheduler;
    if (q.tiled_vae) document.getElementById("imgTiled").checked = true;
  }
}

async function loadOllama() {
  const res = await apiGet("/api/ollama/models");
  const fitClass = {fits_gpu:"b-ok", tight_gpu:"b-warn", cpu_or_offload:"b-info", heavy:"b-err"};
  const rows = (res.catalog || []).map(m =>
    `<tr><td><b>${esc(m.tag)}</b><br><span class="muted">${esc(lang==="pt"?m.note_pt:m.note_en)}</span></td><td>${m.size_gib} GiB</td><td><span class="badge ${fitClass[m.fit]||'b-info'}">${esc(m.fit)}</span></td><td><button class="btn sm" onclick="pullOllama('${esc(m.tag)}')">Pull</button></td></tr>`
  ).join("");
  document.getElementById("ollamaCatalog").innerHTML = `<table><tr><th>Model</th><th>Size</th><th>GPU</th><th></th></tr>${rows}</table>`;
  if (!res.online) { document.getElementById("ollamaInstalled").innerHTML = `<span class="badge b-err">Ollama offline</span>`; return; }
  const inst = (res.installed || []).map(m =>
    `<tr><td>${esc(m.name)}</td><td>${((m.size||0)/1073741824).toFixed(2)} GiB</td><td><button class="btn danger sm" onclick="delOllama('${esc(m.name)}')">Del</button></td></tr>`
  ).join("");
  document.getElementById("ollamaInstalled").innerHTML = inst ? `<table>${inst}</table>` : `<span class="muted">No models installed.</span>`;
}
async function pullOllama(tag) {
  const model = tag || document.getElementById("ollamaPullInput").value.trim();
  if (!model) return;
  const res = await apiPost("/api/ollama/pull", {model});
  if (!res.ok) return alert(res.error);
  watchJob(res.job.id, () => { loadOllama(); loadLlmModels(); });
}
async function delOllama(model) {
  if (!confirm("Delete " + model + "?")) return;
  const res = await apiPost("/api/ollama/delete", {model});
  if (!res.ok) return alert(res.error);
  loadOllama(); loadLlmModels();
}
async function searchHF() {
  const q = document.getElementById("hfQuery").value.trim();
  const kind = document.getElementById("hfKind").value;
  if (!q) return;
  document.getElementById("hfResults").textContent = "Querying Hugging Face Hub API...";
  const res = await apiGet(`/api/hf/search?q=${encodeURIComponent(q)}&kind=${encodeURIComponent(kind)}&limit=10`);
  if (!res.ok) { document.getElementById("hfResults").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`; return; }
  const rows = (res.items || []).map(i =>
    `<tr><td><b>${esc(i.repo_id)}</b><br><span class="muted">lic: ${esc(i.license)} · dl: ${i.downloads.toLocaleString()}</span></td><td><button class="btn sec sm" onclick="inspectHF('${esc(i.repo_id)}')">Files</button></td></tr>`
  ).join("");
  document.getElementById("hfResults").innerHTML = rows ? `<table>${rows}</table>` : "No results.";
}
async function inspectHF(repo) {
  document.getElementById("hfInspect").textContent = "Reading commit SHA & SHA-256...";
  const res = await apiGet(`/api/hf/inspect?repo=${encodeURIComponent(repo)}`);
  if (!res.ok) { document.getElementById("hfInspect").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`; return; }
  const info = res.repo;
  const rows = (info.files || []).map(f => {
    const actions = [];
    if (f.sha256) actions.push(`<button class="btn sm" onclick="downloadHF('${esc(info.repo_id)}','${esc(f.rfilename)}','${esc(f.category)}')">Download (${esc(f.category)})</button>`);
    if (f.ollama_pull_hint) actions.push(`<button class="btn sec sm" onclick="pullOllama('${esc(f.ollama_pull_hint)}')">Ollama Pull</button>`);
    return `<tr><td><code>${esc(f.rfilename)}</code><br><span class="muted">${f.size_gib} GiB</span></td><td>${actions.join(" ")}</td></tr>`;
  }).join("");
  document.getElementById("hfInspect").innerHTML = `<h3>${esc(info.repo_id)}</h3>` + (rows ? `<table>${rows}</table>` : "No weight files.");
}
async function downloadHF(repo, file, category) {
  const store = document.getElementById("storeDir").value.trim();
  if (!store || !document.getElementById("hfAcceptLic").checked) return alert("Enter external --store and accept license.");
  const res = await apiPost("/api/hf/download", {repo, file, store, category, accept_license: true});
  if (!res.ok) return alert(res.error);
  watchJob(res.job.id, () => loadComfyModels());
}
async function loadPacks() {
  const res = await apiGet("/api/packs");
  document.getElementById("packsList").innerHTML = Object.entries(res.packs || {}).map(([name, p]) =>
    `<div class="card" style="margin:0"><h3>${esc(name)} ${p.experimental ? '<span class="badge b-warn">experimental</span>' : '<span class="badge b-ok">stable</span>'}</h3>
    <p class="muted">${p.total_gib} GiB · VRAM ≥ ${(p.recommended_vram_mib/1024).toFixed(0)} GiB</p>
    <div class="row" style="gap:6px"><button class="btn sm" onclick="installPack('${esc(name)}')">Install</button><button class="btn sec sm" onclick="verifyPack('${esc(name)}')">Verify</button></div></div>`
  ).join("");
}
async function installPack(pack) {
  const store = document.getElementById("storeDir").value.trim();
  if (!store) return alert("Enter external --store.");
  const res = await apiPost("/api/packs/install", {pack, store, accept_license: document.getElementById("hfAcceptLic").checked, allow_experimental: document.getElementById("packAcceptExp").checked});
  if (!res.ok) return alert(res.error);
  watchJob(res.job.id, () => loadComfyModels());
}
async function verifyPack(pack) {
  const store = document.getElementById("storeDir").value.trim();
  if (!store) return alert("Enter external --store.");
  const res = await apiPost("/api/packs/verify", {pack, store});
  if (!res.ok) return alert(res.error);
  alert(res.complete ? "Verified: " + res.verified.join(", ") : "Missing: " + res.missing.join(", "));
}

function uploadLocalRef(input, targetId) {
  const file = input.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    const res = await apiPost("/api/comfyui/upload", {filename: file.name, data_base64: reader.result});
    if (res.ok) document.getElementById(targetId).value = res.name;
    else alert("Upload failed: " + res.error);
  };
  reader.readAsDataURL(file);
}
async function promoteImage(filename, subfolder, type, target) {
  const res = await apiPost("/api/comfyui/promote", {filename, subfolder, type});
  if (!res.ok) return alert(res.error);
  if (target === "img2img") { document.getElementById("imgInit").value = res.name; document.getElementById("imgChain").checked = true; }
  else { document.getElementById("vidRef").value = res.name; openTab("video"); }
}

function copyImageCli() {
  const p = (document.getElementById("imgPrompt").value.split("\\n")[0] || "").replace(/"/g, '\\"');
  const flags = [`python community.py image --checkpoint "${document.getElementById("imgCkpt").value}" --prompt "${p}"`,
    `--width ${document.getElementById("imgW").value} --height ${document.getElementById("imgH").value} --count ${document.getElementById("imgCount").value}`];
  const lora = document.getElementById("imgLora").value;
  if (lora) flags.push(`--lora "${lora}:${document.getElementById("imgLoraStr").value}"`);
  if (document.getElementById("imgChain").checked) flags.push(`--chain --denoise ${document.getElementById("imgDenoise").value}`);
  if (document.getElementById("imgAnchorFirst").checked) flags.push("--anchor-first");
  if (document.getElementById("imgRelay").checked) flags.push("--relay-vram");
  if (document.getElementById("imgTiled").checked) flags.push("--tiled-vae");
  flags.push("--free-vram --wait");
  copyText(flags.join(" "));
}
function copyVideoCli() {
  const v = videoPayload();
  const flags = [`python community.py video --backend ${v.backend} --prompt "${(v.prompt||"").replace(/"/g,'\\"')}"`,
    `--width ${v.width} --height ${v.height} --frames ${v.frames} --steps ${v.steps} --fps ${v.fps} --clip-device ${v.clip_device}`];
  if (v.tiled_vae) flags.push("--tiled-vae");
  if (v.relay_vram) flags.push("--relay-vram");
  if (v.backend !== "sequence") flags.push("--allow-experimental");
  flags.push("--measure");
  copyText(flags.join(" "));
}

async function generateImages() {
  const lora = document.getElementById("imgLora").value;
  const payload = {
    checkpoint: document.getElementById("imgCkpt").value,
    prompt: document.getElementById("imgPrompt").value,
    negative: document.getElementById("imgNeg").value,
    preset: document.getElementById("imgPreset").value || null,
    quality: document.getElementById("imgQuality").value || null,
    width: Number(document.getElementById("imgW").value), height: Number(document.getElementById("imgH").value),
    steps: Number(document.getElementById("imgSteps").value), cfg: Number(document.getElementById("imgCfg").value),
    count: Number(document.getElementById("imgCount").value), seed: Number(document.getElementById("imgSeed").value),
    seed_step: Number(document.getElementById("imgSeedStep").value), denoise: Number(document.getElementById("imgDenoise").value),
    sampler: document.getElementById("imgSampler").value, scheduler: document.getElementById("imgSched").value,
    init_image: document.getElementById("imgInit").value.trim() || null,
    loras: lora ? [{name: lora, strength_model: Number(document.getElementById("imgLoraStr").value), strength_clip: Number(document.getElementById("imgLoraStr").value)}] : [],
    controlnet: document.getElementById("imgCtrlNet").value || null,
    control_image: document.getElementById("imgCtrlImg").value.trim() || null,
    control_strength: Number(document.getElementById("imgCtrlStr").value || 0.8),
    mask_image: document.getElementById("imgMask").value.trim() || null,
    mask_channel: document.getElementById("imgMaskCh").value || "red",
    chain: document.getElementById("imgChain").checked, anchor_first: document.getElementById("imgAnchorFirst").checked,
    tiled_vae: document.getElementById("imgTiled").checked, free_vram: document.getElementById("imgFree").checked,
    relay_vram: document.getElementById("imgRelay").checked, make_video: document.getElementById("imgVideo").checked,
    allow_low_memory: document.getElementById("imgLowMem").checked,
  };
  const res = await apiPost("/api/image/generate", payload);
  if (!res.ok) return alert(res.error);
  document.getElementById("imgProgWrap").style.display = "block";
  watchJob(res.job.id, job => renderImageResult(job));
}
async function runUpscaleUi() {
  const image = document.getElementById("upImg").value.trim();
  if (!image) return alert("Informe ou envie uma imagem primeiro.");
  const res = await apiPost("/api/image/upscale", {
    image,
    upscale_model: document.getElementById("upModel").value || null,
    scale_by: Number(document.getElementById("upScale").value || 2.0),
    method: document.getElementById("upMethod").value || "lanczos",
    relay_vram: document.getElementById("imgRelay").checked,
    allow_low_memory: document.getElementById("imgLowMem").checked,
  });
  if (!res.ok) return alert(res.error);
  document.getElementById("imgProgWrap").style.display = "block";
  watchJob(res.job.id, job => renderImageResult(job));
}
async function generateFlux() {
  const lora = document.getElementById("imgLora").value;
  const res = await apiPost("/api/image/flux", {
    unet: document.getElementById("fluxUnet").value.trim(),
    loader: document.getElementById("fluxLoader").value,
    prompt: document.getElementById("imgPrompt").value.trim(),
    clip1: document.getElementById("fluxClip1").value.trim(),
    clip2: document.getElementById("fluxClip2").value.trim(),
    vae: document.getElementById("fluxVae").value.trim(),
    width: Number(document.getElementById("fluxW").value), height: Number(document.getElementById("fluxH").value),
    steps: Number(document.getElementById("fluxSteps").value), guidance: Number(document.getElementById("fluxGuid").value),
    seed: Number(document.getElementById("imgSeed").value),
    loras: lora ? [{name: lora, strength_model: Number(document.getElementById("imgLoraStr").value)}] : [],
    relay_vram: document.getElementById("imgRelay").checked,
    allow_low_memory: document.getElementById("imgLowMem").checked,
  });
  if (!res.ok) return alert(res.error);
  document.getElementById("imgProgWrap").style.display = "block";
  watchJob(res.job.id, job => renderImageResult(job));
}
function renderImageResult(job) {
  document.getElementById("imgProgBar").style.width = (job.percent || 0) + "%";
  document.getElementById("imgStatus").innerHTML = job.status === "completed"
    ? `<span class="badge b-ok">Completed</span>`
    : (job.status === "running" ? `<span class="badge b-info">${esc(job.message)} (${job.percent}%)</span>` : `<span class="badge b-err">${esc(job.error || job.message)}</span>`);
  const items = job.result?.images || job.events || [];
  let html = "";
  for (const it of items) {
    for (const f of (it.files || [])) {
      const src = `/api/comfyui/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder||"")}&type=${encodeURIComponent(f.type||"output")}`;
      html += `<div class="thumb"><img src="${src}" loading="lazy"><div class="meta"><span>#${it.index} · seed ${it.seed}</span>
        <div class="row" style="gap:4px"><button class="btn sec sm" onclick="promoteImage('${esc(f.filename)}','${esc(f.subfolder||"")}','${esc(f.type||"output")}','img2img')">→ Img2Img</button>
        <button class="btn sec sm" onclick="promoteImage('${esc(f.filename)}','${esc(f.subfolder||"")}','${esc(f.type||"output")}','video')">→ Video</button></div></div></div>`;
    }
  }
  if (job.result?.video?.files?.length) {
    const vf = job.result.video.files[0];
    html += `<div class="thumb" style="grid-column:1/-1"><video src="/api/comfyui/view?filename=${encodeURIComponent(vf.filename)}&subfolder=${encodeURIComponent(vf.subfolder||"")}&type=${encodeURIComponent(vf.type||"output")}" controls autoplay loop></video></div>`;
  }
  document.getElementById("imgGallery").innerHTML = html;
}

function applyVideoDefaults() {
  const b = document.getElementById("vidBackend").value;
  const presets = {
    wan: {w:640,h:384,f:33,s:20,fps:16,m:"wan2.1_t2v_1.3B_fp16.safetensors",c:"umt5_xxl_fp8_e4m3fn_scaled.safetensors",v:"wan_2.1_vae.safetensors",l:"unet"},
    ltxv: {w:512,h:320,f:25,s:8,fps:24,m:"ltxv-2b-0.9.8-distilled-fp8.safetensors",c:"t5xxl_fp8_e4m3fn_scaled.safetensors",v:"(bundled)",l:"unet"},
    sequence: {w:512,h:320,f:12,s:15,fps:8,m:"v1-5-pruned-emaonly-fp16.safetensors",c:"(bundled)",v:"(bundled)",l:"unet"},
    "minimax-h3": {w:320,h:192,f:22,s:4,fps:24,m:"Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf",c:"qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",v:"minimax_h3_video_vae_fp16.safetensors",l:"gguf"},
  }[b];
  document.getElementById("vidW").value = presets.w; document.getElementById("vidH").value = presets.h;
  document.getElementById("vidFrames").value = presets.f; document.getElementById("vidSteps").value = presets.s;
  document.getElementById("vidFps").value = presets.fps; document.getElementById("vidModel").value = presets.m;
  document.getElementById("vidClip").value = presets.c; document.getElementById("vidVae").value = presets.v;
  document.getElementById("vidLoader").value = presets.l;
}
function videoPayload() {
  const m = document.getElementById("vidModel").value.trim();
  return {
    backend: document.getElementById("vidBackend").value, prompt: document.getElementById("vidPrompt").value,
    negative: document.getElementById("vidNeg").value, width: Number(document.getElementById("vidW").value),
    height: Number(document.getElementById("vidH").value), frames: Number(document.getElementById("vidFrames").value),
    steps: Number(document.getElementById("vidSteps").value), fps: Number(document.getElementById("vidFps").value),
    unet: m, checkpoint: m, clip: document.getElementById("vidClip").value.trim(), vae: document.getElementById("vidVae").value.trim(),
    loader: document.getElementById("vidLoader").value, clip_device: document.getElementById("vidClipDev").value,
    reference: document.getElementById("vidRef").value.trim() || null,
    tiled_vae: document.getElementById("vidTiled").checked, relay_vram: document.getElementById("vidRelay").checked,
    allow_experimental: document.getElementById("vidExp").checked, allow_low_memory: document.getElementById("vidLowMem").checked,
  };
}
async function videoPreflight() {
  const res = await apiPost("/api/video/preflight", videoPayload());
  if (!res.ok) { document.getElementById("vidPreflight").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`; return; }
  const pf = res.preflight;
  let html = pf.ok ? `<span class="badge b-ok">PREFLIGHT OK</span>` : `<span class="badge b-err">Missing nodes/weights</span>`;
  if (pf.missing_nodes?.length) html += `<p><b>Missing nodes:</b> ${esc(pf.missing_nodes.join(", "))}</p>`;
  if (pf.missing_models?.length) html += `<ul>` + pf.missing_models.map(m => `<li><code>${esc(m.requested)}</code> (${esc(m.class_type)})</li>`).join("") + `</ul>`;
  if (pf.warnings?.length) html += pf.warnings.map(w => `<p class="badge b-warn" style="display:block;white-space:normal">${esc(w)}</p>`).join("");
  document.getElementById("vidPreflight").innerHTML = html;
}
async function generateVideo() {
  const res = await apiPost("/api/video/generate", videoPayload());
  if (!res.ok) return alert(res.error);
  document.getElementById("vidProgWrap").style.display = "block";
  watchJob(res.job.id, job => {
    document.getElementById("vidProgBar").style.width = (job.percent || 0) + "%";
    document.getElementById("vidStatus").innerHTML = job.status === "completed"
      ? `<span class="badge b-ok">Ready (${job.result?.seconds || 0}s)</span>`
      : (job.status === "running" ? `<span class="badge b-info">${esc(job.message)}</span>` : `<span class="badge b-err">${esc(job.error || job.message)}</span>`);
    const files = job.result?.files || [];
    if (files.length) {
      const f = files[0];
      document.getElementById("vidPlayer").innerHTML = `<video src="/api/comfyui/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder||"")}&type=${encodeURIComponent(f.type||"output")}" controls autoplay loop style="width:100%;border-radius:8px"></video>`;
    }
  });
}

function loadWfFile(inp) {
  const f = inp.files?.[0];
  if (!f) return;
  f.text().then(t => { document.getElementById("wfJson").value = t; inspectWorkflow(); });
}
async function inspectWorkflow() {
  const res = await apiPost("/api/workflow/inspect", {workflow: document.getElementById("wfJson").value, preflight: true});
  if (!res.ok) { document.getElementById("wfFields").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`; return; }
  const pf = res.preflight;
  let html = `<p><span class="badge ${pf?.ok ? 'b-ok' : 'b-warn'}">${res.node_count} nodes · Preflight ${pf?.ok ? 'OK' : 'issues'}</span></p>`;
  for (const field of (res.fields || [])) {
    html += `<label>${esc(field.label)}</label>`;
    if (field.type === "textarea") html += `<textarea class="wf-field" data-key="${esc(field.key)}">${esc(field.value)}</textarea>`;
    else html += `<input class="wf-field" data-key="${esc(field.key)}" value="${esc(field.value)}">`;
  }
  document.getElementById("wfFields").innerHTML = html;
}
async function runWorkflow() {
  const overrides = {};
  document.querySelectorAll(".wf-field").forEach(el => { overrides[el.getAttribute("data-key")] = el.value; });
  const res = await apiPost("/api/workflow/run", {workflow: document.getElementById("wfJson").value, overrides, relay_vram: true});
  if (!res.ok) return alert(res.error);
  openTab("history");
  watchJob(res.job.id, () => loadHistory());
}
async function runStoryboardPipe() {
  const res = await apiPost("/api/pipeline/storyboard", {
    idea: document.getElementById("pipeIdea").value,
    frames: Number(document.getElementById("pipeFrames").value),
    style: document.getElementById("pipeStyle").value,
    llm_model: document.getElementById("llmModel").value || null,
    llm_backend: document.getElementById("llmBackend").value,
    relay_vram: true,
  });
  if (!res.ok) return alert(res.error);
  document.getElementById("pipeStatus").textContent = "Pipeline running...";
  watchJob(res.job.id, job => {
    document.getElementById("pipeStatus").innerHTML = job.status === "completed"
      ? `<span class="badge b-ok">Storyboard MP4 complete!</span>`
      : `<span class="badge b-err">${esc(job.error || job.message)}</span>`;
  });
}
async function runDocsQa() {
  const sources = document.getElementById("ragPaths").value.split("\\n").map(s => s.trim()).filter(Boolean);
  const question = document.getElementById("ragQuestion").value.trim();
  const res = await apiPost("/api/tools/docs-qa", {
    sources, question,
    model: document.getElementById("llmModel").value || null,
    backend: document.getElementById("llmBackend").value,
    use_embeddings: Boolean(document.getElementById("ragHybrid")?.checked),
    embed_model: document.getElementById("ragEmbedModel")?.value.trim() || "nomic-embed-text",
    relay_vram: true,
  });
  const pre = document.getElementById("ragAnswer");
  pre.style.display = "block";
  pre.textContent = res.ok ? `[${res.qa.retrieval_mode || "bm25"}]\n` + res.qa.answer : ("Error: " + res.error);
}
async function loadCloudProviders() {
  const res = await apiGet("/api/cloud/providers");
  if (!res.ok) return;
  const provs = res.providers || [];
  const chatProvs = provs.filter(p => (p.capabilities || []).includes("chat"));
  const sel = document.getElementById("chatCloudProv");
  if (sel) {
    const prev = sel.value;
    sel.innerHTML = `<option value="">(100% Local — sem nuvem)</option>` + chatProvs.map(p =>
      `<option value="${esc(p.id)}">${esc(p.name)} (${p.configured ? "✓ " + p.env_var : "✗ falta " + p.env_var})</option>`
    ).join("");
    if (prev) sel.value = prev;
  }
  const gw = document.getElementById("gatewayUrl");
  if (gw) gw.textContent = location.origin + "/v1";
  const tbl = document.getElementById("cloudProvidersTable");
  if (tbl) {
    const u = res.usage || {};
    const rows = provs.map(p =>
      `<tr><td><b>${esc(p.name)}</b></td><td><code>${esc(p.env_var)}</code></td><td><span class="badge ${p.configured ? 'b-ok' : 'b-warn'}">${p.configured ? 'Configurada' : 'Ausente'}</span></td><td>${esc(p.default_model)}</td></tr>`
    ).join("");
    tbl.innerHTML = `<p class="muted">Chamadas nuvem registradas: <b>${u.total_calls || 0}</b> · Custo estimado acumulado: <b>$${u.total_estimated_usd || 0}</b></p><table><tr><th>Provedor</th><th>Variável de Ambiente</th><th>Status</th><th>Modelo Padrão</th></tr>${rows}</table>`;
  }
}
let lastVisionPrompt = {positive: "", negative: ""};
async function runVisionUi() {
  const file = document.getElementById("visFile")?.files?.[0];
  if (!file) return alert("Selecione uma imagem primeiro.");
  const reader = new FileReader();
  reader.onload = async () => {
    document.getElementById("visOut").value = "Analisando imagem...";
    const cProv = document.getElementById("chatCloudProv")?.value || null;
    const res = await apiPost("/api/llm/vision", {
      data_base64: reader.result,
      task: document.getElementById("visTask").value,
      model: cProv ? (document.getElementById("chatCloudModel")?.value.trim() || null) : (document.getElementById("llmModel").value || null),
      backend: document.getElementById("llmBackend").value,
      cloud_provider: cProv,
      allow_cloud: Boolean(document.getElementById("chatAllowCloud")?.checked),
      relay_vram: document.getElementById("chatRelay").checked,
    });
    if (!res.ok) { document.getElementById("visOut").value = "Error: " + res.error; return; }
    const v = res.vision;
    lastVisionPrompt = {positive: v.positive || v.content, negative: v.negative || ""};
    document.getElementById("visOut").value = v.positive ? (v.positive + (v.negative ? "\n\nNegative: " + v.negative : "")) : v.content;
    if (v.used_cloud) loadCloudProviders();
  };
  reader.readAsDataURL(file);
}
function sendVisionToImage() {
  const pos = lastVisionPrompt.positive || document.getElementById("visOut").value.trim();
  if (!pos) return;
  document.getElementById("imgPrompt").value = pos;
  if (lastVisionPrompt.negative) document.getElementById("imgNeg").value = lastVisionPrompt.negative;
  openTab("images");
}
async function generateCloudImageUi() {
  const prompt = document.getElementById("imgPrompt").value.trim();
  if (!prompt) return alert("Digite um prompt de imagem primeiro.");
  const res = await apiPost("/api/image/cloud", {
    prompt,
    negative: document.getElementById("imgNeg").value,
    provider: document.getElementById("cloudImgProv").value,
    model: document.getElementById("cloudImgModel").value.trim() || null,
    width: Number(document.getElementById("imgW").value || 1024),
    height: Number(document.getElementById("imgH").value || 1024),
    allow_cloud: Boolean(document.getElementById("cloudImgAllow").checked),
  });
  if (!res.ok) return alert(res.error);
  const ci = res.cloud_image;
  document.getElementById("imgStatus").innerHTML = `<span class="badge b-ok">Cloud ${esc(ci.provider)}/${esc(ci.model)} (${ci.elapsed_seconds}s)</span>`;
  document.getElementById("imgGallery").innerHTML = `<div class="shot"><img src="data:${esc(ci.content_type)};base64,${ci.data_base64}"><div class="meta">☁️ ${esc(ci.provider)} · ${esc(ci.model)}</div></div>`;
  loadCloudProviders();
}
async function runBenchmarkUi(dryRun) {
  const pre = document.getElementById("benchOut");
  pre.style.display = "block";
  pre.textContent = dryRun ? "Detectando hardware..." : "Executando benchmark local...";
  const res = await apiPost("/api/tools/benchmark", {mode: "all", dry_run: dryRun});
  if (!res.ok) { pre.textContent = "Error: " + res.error; return; }
  if (res.benchmark) { pre.textContent = res.benchmark.markdown || JSON.stringify(res.benchmark, null, 2); return; }
  watchJob(res.job.id, job => {
    if (job.status === "completed") pre.textContent = job.result?.markdown || JSON.stringify(job.result, null, 2);
    else if (job.status === "failed") pre.textContent = "Error: " + job.error;
  });
}
// Visual HTML5 Canvas Mask Painter for Inpainting
let maskBaseImg = null;
let maskBaseDataUrl = null;
let maskLayerCanvas = null;
let maskPainting = false;
function initMaskCanvas() {
  const c = document.getElementById("maskCanvas");
  if (!c || c._bound) return;
  c._bound = true;
  maskLayerCanvas = document.createElement("canvas");
  maskLayerCanvas.width = c.width; maskLayerCanvas.height = c.height;
  const resetLayer = () => {
    const mctx = maskLayerCanvas.getContext("2d");
    mctx.fillStyle = "#000000"; mctx.fillRect(0, 0, maskLayerCanvas.width, maskLayerCanvas.height);
  };
  resetLayer();
  const drawPoint = (ev) => {
    const rect = c.getBoundingClientRect();
    const x = (ev.clientX - rect.left) * (c.width / rect.width);
    const y = (ev.clientY - rect.top) * (c.height / rect.height);
    const r = Number(document.getElementById("maskBrush")?.value || 24) / 2;
    const mctx = maskLayerCanvas.getContext("2d");
    mctx.fillStyle = "#ffffff"; mctx.beginPath(); mctx.arc(x, y, r, 0, Math.PI * 2); mctx.fill();
    redrawMaskPreview();
  };
  c.addEventListener("pointerdown", e => { maskPainting = true; drawPoint(e); });
  c.addEventListener("pointermove", e => { if (maskPainting) drawPoint(e); });
  window.addEventListener("pointerup", () => { maskPainting = false; });
}
function redrawMaskPreview() {
  const c = document.getElementById("maskCanvas");
  if (!c) return;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (maskBaseImg) ctx.drawImage(maskBaseImg, 0, 0, c.width, c.height);
  else { ctx.fillStyle = "#090d1a"; ctx.fillRect(0, 0, c.width, c.height); }
  if (maskLayerCanvas) { ctx.save(); ctx.globalAlpha = 0.55; ctx.drawImage(maskLayerCanvas, 0, 0); ctx.restore(); }
}
function loadMaskCanvasImage(input) {
  initMaskCanvas();
  const file = input.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    maskBaseDataUrl = reader.result;
    const img = new Image();
    img.onload = () => {
      maskBaseImg = img;
      const c = document.getElementById("maskCanvas");
      const ratio = Math.min(512 / img.width, 512 / img.height, 1);
      c.width = Math.max(128, Math.round(img.width * ratio));
      c.height = Math.max(128, Math.round(img.height * ratio));
      maskLayerCanvas.width = c.width; maskLayerCanvas.height = c.height;
      clearMaskCanvas();
    };
    img.src = maskBaseDataUrl;
  };
  reader.readAsDataURL(file);
}
function clearMaskCanvas() {
  initMaskCanvas();
  const mctx = maskLayerCanvas.getContext("2d");
  mctx.fillStyle = "#000000"; mctx.fillRect(0, 0, maskLayerCanvas.width, maskLayerCanvas.height);
  redrawMaskPreview();
}
async function applyCanvasMask() {
  initMaskCanvas();
  if (!maskBaseDataUrl) return alert("Carregue uma imagem base no editor de máscara primeiro.");
  document.getElementById("maskCanvasMsg").textContent = "Enviando imagem base e máscara ao ComfyUI...";
  const r1 = await apiPost("/api/comfyui/upload", {filename: "inpaint_base.png", data_base64: maskBaseDataUrl});
  if (!r1.ok) return alert("Falha ao enviar base: " + r1.error);
  const r2 = await apiPost("/api/comfyui/upload", {filename: "inpaint_mask.png", data_base64: maskLayerCanvas.toDataURL("image/png")});
  if (!r2.ok) return alert("Falha ao enviar máscara: " + r2.error);
  document.getElementById("imgInit").value = r1.name;
  document.getElementById("imgMask").value = r2.name;
  document.getElementById("imgMaskCh").value = "red";
  document.getElementById("maskCanvasMsg").innerHTML = `<span class="badge b-ok">Pronto! Base: ${esc(r1.name)} · Máscara: ${esc(r2.name)}</span>`;
}
async function runSpeak() {
  const res = await apiPost("/api/tools/speak", {
    text: document.getElementById("ttsText").value,
    engine: document.getElementById("ttsEngine").value,
    output: document.getElementById("ttsOut").value.trim(),
    voice_model: document.getElementById("ttsVoice").value.trim() || null,
  });
  document.getElementById("ttsMsg").innerHTML = res.ok
    ? `<span class="badge b-ok">WAV saved (${res.tts.engine}, ${res.tts.bytes} bytes)</span>`
    : `<span class="badge b-err">${esc(res.error)}</span>`;
}
async function mergePdfUi() {
  const output = document.getElementById("pdfOut").value.trim();
  const inputs = document.getElementById("pdfIns").value.split("\\n").map(s => s.trim()).filter(Boolean);
  const res = await apiPost("/api/tools/pdf-merge", {output, inputs});
  document.getElementById("pdfMsg").innerHTML = res.ok ? `<span class="badge b-ok">Saved: ${esc(res.output)}</span>` : `<span class="badge b-err">${esc(res.error)}</span>`;
}

async function loadHistory() {
  const q = document.getElementById("histQuery").value.trim();
  const kind = document.getElementById("histKind").value;
  const fav = document.getElementById("histFavOnly")?.checked ? "1" : "0";
  const res = await apiGet(`/api/history?kind=${encodeURIComponent(kind)}&q=${encodeURIComponent(q)}&favorites=${fav}&limit=50`);
  const entries = res.entries || [];
  histCache = {};
  if (!entries.length) { document.getElementById("histList").innerHTML = `<span class="muted">No saved generations yet.</span>`; return; }
  const rows = entries.map(e => {
    histCache[e.id] = e;
    const star = e.favorite ? "★" : "☆";
    return `<tr><td><button class="btn sec sm" onclick="toggleFav(${e.id}, ${!e.favorite})">${star}</button> #${e.id}</td><td><span class="badge b-info">${esc(e.kind)}</span></td><td>${esc(e.prompt.slice(0, 70))}</td><td>${esc(e.model)} · seed ${e.seed ?? "-"}</td><td>
      <button class="btn sec sm" onclick="cloneHist(${e.id})">Clonar</button>
      <button class="btn sec sm" onclick="addCompare(${e.id})">Comparar</button>
      <button class="btn danger sm" onclick="delHist(${e.id})">×</button></td></tr>`;
  }).join("");
  document.getElementById("histList").innerHTML = `<table><tr><th>ID</th><th>Tipo</th><th>Prompt</th><th>Modelo</th><th>Ações</th></tr>${rows}</table>`;
}
async function toggleFav(id, favorite) {
  await apiPost("/api/history/favorite", {id, favorite});
  loadHistory();
}
function exportHistory(fmt) {
  const kind = document.getElementById("histKind").value;
  const fav = document.getElementById("histFavOnly")?.checked ? "1" : "0";
  window.open(`/api/history/export?format=${encodeURIComponent(fmt)}&kind=${encodeURIComponent(kind)}&favorites=${fav}`, "_blank");
}
async function loadConfigUi() {
  const res = await apiGet("/api/config");
  if (!res.ok) return;
  const s = res.settings || {};
  document.getElementById("cfgPath").textContent = res.path || "-";
  document.getElementById("cfgComfyUrl").value = s.comfyui_url || "";
  document.getElementById("cfgOllamaUrl").value = s.ollama_url || "";
  document.getElementById("cfgOpenaiUrl").value = s.openai_url || "";
  document.getElementById("cfgModelsDir").value = s.models_dir || "";
  document.getElementById("cfgLang").value = s.language || "pt-BR";
  document.getElementById("cfgLlmBackend").value = s.default_llm_backend || "auto";
  if (document.getElementById("cfgRouting")) document.getElementById("cfgRouting").value = s.routing_mode || "local-only";
  if (document.getElementById("cfgCloudProv")) document.getElementById("cfgCloudProv").value = s.default_cloud_provider || "";
  if (document.getElementById("cfgEmbedModel")) document.getElementById("cfgEmbedModel").value = s.default_embed_model || "nomic-embed-text";
  document.getElementById("cfgQuality").value = s.default_quality || "balanced";
  document.getElementById("cfgWebPort").value = s.web_port || 8765;
  document.getElementById("cfgRelayVram").checked = Boolean(s.relay_vram);
}
async function saveConfigUi() {
  const payload = {
    settings: {
      comfyui_url: document.getElementById("cfgComfyUrl").value.trim(),
      ollama_url: document.getElementById("cfgOllamaUrl").value.trim(),
      openai_url: document.getElementById("cfgOpenaiUrl").value.trim(),
      models_dir: document.getElementById("cfgModelsDir").value.trim(),
      routing_mode: document.getElementById("cfgRouting")?.value || "local-only",
      default_cloud_provider: document.getElementById("cfgCloudProv")?.value || "",
      default_embed_model: document.getElementById("cfgEmbedModel")?.value.trim() || "nomic-embed-text",
      language: document.getElementById("cfgLang").value,
      default_llm_backend: document.getElementById("cfgLlmBackend").value,
      default_quality: document.getElementById("cfgQuality").value,
      web_port: Number(document.getElementById("cfgWebPort").value || 8765),
      relay_vram: document.getElementById("cfgRelayVram").checked,
    }
  };
  const res = await apiPost("/api/config", payload);
  document.getElementById("cfgMsg").innerHTML = res.ok
    ? `<span class="badge b-ok">Configurações salvas em ${esc(res.path)}</span>`
    : `<span class="badge b-err">${esc(res.error)}</span>`;
  if (res.ok) refreshAll();
}
async function resetConfigUi() {
  if (!confirm("Restaurar todas as configurações padrão?")) return;
  const res = await apiPost("/api/config", {reset: true});
  if (res.ok) { loadConfigUi(); refreshAll(); }
}
function cloneHist(id) {
  const e = histCache[id];
  if (!e) return;
  if (e.kind === "video") {
    document.getElementById("vidPrompt").value = e.prompt;
    if (e.width) document.getElementById("vidW").value = e.width;
    if (e.height) document.getElementById("vidH").value = e.height;
    openTab("video");
  } else {
    document.getElementById("imgPrompt").value = e.prompt;
    document.getElementById("imgNeg").value = e.negative || "";
    if (e.seed != null) document.getElementById("imgSeed").value = e.seed;
    if (e.width) document.getElementById("imgW").value = e.width;
    if (e.height) document.getElementById("imgH").value = e.height;
    openTab("images");
  }
}
function addCompare(id) {
  const e = histCache[id];
  if (!e) return;
  compareSlots = [e, ...compareSlots.filter(x => x.id !== id)].slice(0, 2);
  const box = document.getElementById("compareBox");
  box.style.display = "grid";
  const imgUrl = (item) => {
    const f = (item.files || [])[0];
    return f ? `/api/comfyui/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder||"")}&type=${encodeURIComponent(f.type||"output")}` : "";
  };
  box.innerHTML = compareSlots.map(item => {
    const u = imgUrl(item);
    const media = u ? `<img src="${u}" style="width:100%;border-radius:8px">` : "";
    return `<div class="card" style="margin:0"><h3>#${item.id} · ${esc(item.model)} · seed ${item.seed ?? "-"}</h3>${media}<p class="muted">${esc(item.prompt)}</p></div>`;
  }).join("");
  const sbox = document.getElementById("compareSliderBox");
  if (sbox && compareSlots.length === 2 && imgUrl(compareSlots[0]) && imgUrl(compareSlots[1])) {
    sbox.style.display = "block";
    sbox.innerHTML = `<div class="card" style="margin:0"><h3>↔️ Comparador Antes / Depois (#${compareSlots[1].id} vs #${compareSlots[0].id})</h3>
      <div style="position:relative;max-width:640px;margin:8px auto;overflow:hidden;border-radius:8px">
        <img src="${imgUrl(compareSlots[1])}" style="width:100%;display:block">
        <img id="cmpTopImg" src="${imgUrl(compareSlots[0])}" style="position:absolute;top:0;left:0;width:100%;height:100%;object-fit:cover;clip-path:inset(0 50% 0 0)">
      </div>
      <input type="range" min="0" max="100" value="50" style="width:100%" oninput="document.getElementById('cmpTopImg').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)'"></div>`;
  } else if (sbox) {
    sbox.style.display = "none";
  }
}
async function delHist(id) {
  await apiPost("/api/history/delete", {id});
  loadHistory();
}

async function refreshJobs() {
  const res = await apiGet("/api/jobs");
  const list = res.jobs || [];
  document.getElementById("jobsList").innerHTML = list.length ? list.map(j => {
    const cls = j.status === "completed" ? "b-ok" : (j.status === "failed" ? "b-err" : "b-info");
    return `<div class="card" style="margin-bottom:10px"><div class="row" style="justify-content:space-between"><b>${esc(j.title)}</b><span class="badge ${cls}">${esc(j.status)} · ${j.percent}%</span></div>
      <div class="prog-wrap"><div class="prog-bar" style="width:${j.percent}%"></div></div><div class="muted">${esc(j.message)}</div></div>`;
  }).join("") : `<span class="muted">No background jobs yet.</span>`;
}
function watchJob(jobId, onUpdate) {
  refreshJobs();
  const check = async () => {
    const res = await apiGet("/api/jobs/" + jobId);
    refreshJobs();
    if (!res.ok) return;
    const job = res.job;
    if (onUpdate) onUpdate(job);
    if (job.status === "running") setTimeout(check, 900);
  };
  setTimeout(check, 600);
}

applyI18n();
refreshAll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
