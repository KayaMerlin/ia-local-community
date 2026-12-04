"""Zero-dependency loopback Web Studio for IA-Local-Community."""
from __future__ import annotations

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

import community
import hardware
import model_registry
import modelpacks

VERSION = community.VERSION
ALLOWED_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_JSON_BODY = 20 * 1024 * 1024  # allows base64 reference image upload up to ~15 MB


class JobStore:
    """Thread-safe in-memory tracker for downloads, pulls, continuous image runs, and video jobs."""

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
            prompt,
            seed,
            negative=negative,
            reference=reference,
            width=int(body.get("width") or 640),
            height=int(body.get("height") or 384),
            length=int(body.get("frames") or 33),
            steps=int(body.get("steps") or 20),
            cfg=float(body.get("cfg") or 6.0),
            sampler=str(body.get("sampler") or "uni_pc"),
            scheduler=str(body.get("scheduler") or "simple"),
            fps=int(body.get("fps") or 16),
            loader=str(body.get("loader") or "unet"),
            unet_name=str(body.get("unet") or "wan2.1_t2v_1.3B_fp16.safetensors"),
            clip_name=str(body.get("clip") or "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
            vae_name=str(body.get("vae") or "wan_2.1_vae.safetensors"),
            clip_device=clip_device,
            tiled_vae=tiled_vae,
        )
        return graph, 3500, {"backend": "wan", "pack": "wan21-t2v-1.3b"}
    if backend == "ltxv":
        graph = community.ltxv_video_graph(
            prompt,
            seed,
            negative=negative,
            reference=reference,
            width=int(body.get("width") or 512),
            height=int(body.get("height") or 320),
            length=int(body.get("frames") or 25),
            steps=int(body.get("steps") or 8),
            cfg=float(body.get("cfg") or 1.0),
            sampler=str(body.get("sampler") or "euler"),
            fps=int(body.get("fps") or 24),
            checkpoint=str(body.get("checkpoint") or "ltxv-2b-0.9.8-distilled-fp8.safetensors"),
            clip_name=str(body.get("clip") or "t5xxl_fp8_e4m3fn_scaled.safetensors"),
            clip_device=clip_device,
            tiled_vae=tiled_vae,
        )
        return graph, 3500, {"backend": "ltxv", "pack": "ltxv-2b-distilled-fp8"}
    if backend == "minimax-h3":
        graph = community.video_graph(
            prompt,
            seed,
            reference,
            width=int(body.get("width") or 320),
            height=int(body.get("height") or 192),
            length=int(body.get("frames") or 22),
            steps=int(body.get("steps") or 4),
            sampler=str(body.get("sampler") or "res_multistep"),
            scheduler=str(body.get("scheduler") or "beta"),
            loader=str(body.get("loader") or "gguf"),
            unet_name=str(body.get("unet") or "Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf"),
            clip_name=str(body.get("clip") or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            clip_device=clip_device,
            tiled_vae=tiled_vae,
            fps=int(body.get("fps") or 24),
        )
        return graph, 10240, {"backend": "minimax-h3", "pack": "minimax-h3-singularity-v2-q3"}
    if backend == "sequence":
        ckpt = str(body.get("checkpoint") or "v1-5-pruned-emaonly-fp16.safetensors")
        graph = community.image_graph(
            ckpt,
            prompt,
            seed,
            width=int(body.get("width") or 512),
            height=int(body.get("height") or 320),
            negative=negative,
            steps=int(body.get("steps") or 15),
            cfg=float(body.get("cfg") or 6.0),
            tiled_vae=tiled_vae,
        )
        return graph, 2200, {"backend": "sequence", "pack": "sd15-base"}
    raise ValueError(f"Unsupported video backend: {backend}")


def render_html(token: str) -> str:
    return HTML_TEMPLATE.replace("__COMMUNITY_TOKEN__", token).replace("__VERSION__", VERSION)


def make_handler(token: str, jobs: JobStore) -> type[BaseHTTPRequestHandler]:
    html_bytes = render_html(token).encode("utf-8")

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

        def _read_json_body(self) -> dict[str, Any]:
            if self.headers.get("X-Community-Token") != token:
                raise PermissionError("Missing or invalid local session token.")
            length = int(self.headers.get("Content-Length") or "0")
            if length < 0 or length > MAX_JSON_BODY:
                raise ValueError("Request payload size out of bounds.")
            raw = self.rfile.read(length) if length else b"{}"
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
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "version": VERSION,
                        "services": services,
                        "hardware": profile.to_dict(),
                        "comfyui_stats": comfy_stats,
                        "queue": queue_info,
                    })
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
                    summary = {}
                    for name, p in packs.items():
                        summary[name] = {
                            **p,
                            "total_gib": round(sum(row[4] for row in p["assets"]) / 1024**3, 2),
                            "file_count": len(p["assets"]),
                        }
                    self._send_json(HTTPStatus.OK, {"ok": True, "packs": summary})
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
                    fname = str(body.get("filename") or "").strip()
                    sub = str(body.get("subfolder") or "")
                    ftype = str(body.get("type") or "output")
                    promoted = community.promote_output_to_input(fname, sub, ftype)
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
                    tag = str(body.get("model") or "").strip()
                    model_registry.ollama_delete(tag)
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if path == "/api/hf/download":
                    repo = str(body.get("repo") or "").strip()
                    rfile = str(body.get("file") or "").strip()
                    store = Path(str(body.get("store") or "").strip())
                    category = body.get("category") or None
                    accept = bool(body.get("accept_license", False))
                    if not accept:
                        raise ValueError("License acceptance checkbox is required before downloading.")

                    def run_hf(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        def on_prog(done: int, total: int, speed: float) -> None:
                            pct = round(min(100.0, (done / max(1, total)) * 100.0), 1)
                            update({
                                "percent": pct,
                                "message": f"{done / 1024**3:.2f}/{total / 1024**3:.2f} GiB ({speed / 1024**2:.1f} MiB/s)",
                            })

                        target = model_registry.download_hf_file(
                            repo, rfile, store, category=category, accept_license=True, progress_cb=on_prog
                        )
                        return {"saved": str(target)}

                    job = jobs.start("hf_download", f"HF: {repo}/{Path(rfile).name}", run_hf)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/packs/verify":
                    pack_name = str(body.get("pack") or "")
                    store = Path(str(body.get("store") or "").strip()).resolve()
                    packs = modelpacks.manifest()
                    if pack_name not in packs:
                        raise ValueError("Unknown model pack.")
                    if not store.is_dir() or store.is_relative_to(modelpacks.ROOT):
                        raise ValueError("Store must be an existing directory outside the repository.")
                    assets = [modelpacks.Asset(*row) for row in packs[pack_name]["assets"]]
                    verified: list[str] = []
                    missing: list[str] = []
                    for asset in assets:
                        target = asset.target(store)
                        if modelpacks.existing(asset, target):
                            verified.append(target.name)
                        else:
                            missing.append(target.name)
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "pack": pack_name,
                        "complete": not missing,
                        "verified": verified,
                        "missing": missing,
                    })
                    return
                if path == "/api/packs/install":
                    pack_name = str(body.get("pack") or "")
                    store = Path(str(body.get("store") or "").strip()).resolve()
                    accept = bool(body.get("accept_license", False))
                    allow_exp = bool(body.get("allow_experimental", False))
                    packs = modelpacks.manifest()
                    if pack_name not in packs:
                        raise ValueError("Unknown model pack.")
                    pack = packs[pack_name]
                    if not store.is_dir() or store.is_relative_to(modelpacks.ROOT):
                        raise ValueError("Store must be an existing directory outside the repository.")
                    if not accept or (pack["experimental"] and not allow_exp):
                        raise ValueError("Accept the license (and experimental opt-in if applicable).")

                    def run_pack(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        assets = [modelpacks.Asset(*row) for row in pack["assets"]]
                        targets = [(a, a.target(store)) for a in assets]
                        pending = [(a, p) for a, p in targets if not modelpacks.existing(a, p)]
                        total_all = sum(a.size for a, _ in pending) or 1
                        done_prev = 0
                        for idx, (asset, target) in enumerate(pending, start=1):
                            def on_prog(done: int, total: int, speed: float) -> None:
                                overall = ((done_prev + done) / total_all) * 100.0
                                update({
                                    "percent": round(min(99.9, overall), 1),
                                    "message": f"[{idx}/{len(pending)}] {target.name} ({speed / 1024**2:.1f} MiB/s)",
                                })

                            modelpacks.download(asset, target, progress_cb=on_prog, resume=True)
                            done_prev += asset.size
                        return {"pack": pack_name, "verified_files": [p.name for _, p in targets]}

                    job = jobs.start("pack_install", f"Pack: {pack_name}", run_pack)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                if path == "/api/tools/pdf-merge":
                    output = Path(str(body.get("output") or "").strip())
                    raw_inputs = body.get("inputs") or []
                    if not output.name or not isinstance(raw_inputs, list) or len(raw_inputs) < 2:
                        raise ValueError("Provide an output PDF path and at least two input PDF paths.")
                    inputs = [Path(str(p).strip()) for p in raw_inputs if str(p).strip()]
                    community.merge_pdf(output, inputs)
                    self._send_json(HTTPStatus.OK, {"ok": True, "output": str(output)})
                    return
                if path == "/api/image/generate":
                    ckpt = str(body.get("checkpoint") or "").strip()
                    raw_prompts = body.get("prompts")
                    if isinstance(raw_prompts, list):
                        prompts = [str(p).strip() for p in raw_prompts if str(p).strip()]
                    else:
                        text = str(body.get("prompt") or "")
                        prompts = [line.strip() for line in text.splitlines() if line.strip()]
                    if not prompts:
                        raise ValueError("Enter at least one prompt.")
                    count = int(body.get("count") or 1)
                    chain = bool(body.get("chain", False))
                    make_video = bool(body.get("make_video", False))
                    fps = int(body.get("fps") or 8)

                    def run_img(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        def on_frame(entry: dict[str, Any]) -> None:
                            pct = round((entry["index"] / max(1, count)) * (85.0 if make_video else 100.0), 1)
                            update({
                                "percent": pct,
                                "message": f"Frame {entry['index']}/{count} ready ({entry.get('seconds', 0)}s)",
                                "event": entry,
                            })

                        resolved_ckpt = community.resolve_checkpoint(ckpt)
                        items = community.generate_images(
                            resolved_ckpt,
                            prompts,
                            count=count,
                            seed=int(body.get("seed", 42)),
                            seed_step=int(body.get("seed_step", 1)),
                            width=int(body.get("width") or 512),
                            height=int(body.get("height") or 512),
                            negative=str(body.get("negative") or ""),
                            steps=int(body.get("steps") or 20),
                            cfg=float(body.get("cfg") or 6.0),
                            sampler=str(body.get("sampler") or "euler"),
                            scheduler=str(body.get("scheduler") or "normal"),
                            batch_size=int(body.get("batch_size") or 1),
                            tiled_vae=bool(body.get("tiled_vae", False)),
                            init_image=(str(body.get("init_image") or "").strip() or None),
                            denoise=float(body.get("denoise") or 0.55),
                            chain=chain,
                            allow_low_memory=bool(body.get("allow_low_memory", False)),
                            free_vram_between=bool(body.get("free_vram", True)),
                            wait_queue=True,
                            wait_result=True,
                            run_preflight=True,
                            progress_cb=on_frame,
                        )
                        video_out = None
                        if make_video and len(items) >= 2:
                            update({"percent": 90.0, "message": "Assembling MP4 from continuous frames..."})
                            uploaded_frames: list[str] = []
                            for idx, it in enumerate(items):
                                f = it["files"][0]
                                blob = community.fetch_comfyui_file(f["filename"], f["subfolder"], f["type"])
                                uploaded_frames.append(
                                    community.upload_image_to_comfyui(blob, filename=f"seq_ui_{idx + 1:03d}.png")
                                )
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

                    def run_vid(update: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                        if backend == "sequence":
                            ckpt = community.resolve_checkpoint(str(body.get("checkpoint") or "v1-5-pruned-emaonly-fp16.safetensors"))
                            frames = max(2, int(body.get("frames") or 12))
                            update({"percent": 5.0, "message": f"Generating {frames} chained frames..."})

                            def on_frame(entry: dict[str, Any]) -> None:
                                update({
                                    "percent": round((entry["index"] / frames) * 85.0, 1),
                                    "message": f"Frame {entry['index']}/{frames} ready",
                                })

                            seq = community.generate_images(
                                ckpt,
                                [str(body.get("prompt") or "")],
                                count=frames,
                                seed=int(body.get("seed", 42)),
                                width=int(body.get("width") or 512),
                                height=int(body.get("height") or 320),
                                negative=str(body.get("negative") or ""),
                                steps=int(body.get("steps") or 15),
                                cfg=float(body.get("cfg") or 6.0),
                                tiled_vae=bool(body.get("tiled_vae", True)),
                                init_image=(str(body.get("reference") or "").strip() or None),
                                denoise=float(body.get("denoise") or 0.45),
                                chain=True,
                                allow_low_memory=allow_low,
                                free_vram_between=True,
                                wait_queue=True,
                                wait_result=True,
                                run_preflight=True,
                                progress_cb=on_frame,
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
                            return {"backend": "sequence", "frames": frames, "files": done["files"], "seconds": done["seconds"]}

                        graph, min_vram, meta = _build_video_graph_from_payload(body)
                        update({"percent": 5.0, "message": "Running ComfyUI preflight check..."})
                        check = community.preflight_comfyui_graph(graph)
                        if not check["ok"]:
                            raise ValueError(f"Preflight failed: {json.dumps(check, ensure_ascii=False)}")
                        update({"percent": 15.0, "message": f"Queued {backend} video in ComfyUI..."})
                        jid = community.submit(
                            graph,
                            min_vram,
                            allow_low_memory=allow_low,
                            wait_queue=True,
                            free_vram_before=True,
                        )
                        update({"percent": 35.0, "message": f"Rendering {backend} (job {jid[:8]})..."})
                        done = community.wait_for_job(jid)
                        if done["error"]:
                            raise ValueError(done["error"])
                        if not done["success"]:
                            raise ValueError(f"Video failed in ComfyUI (status={done['status']}).")
                        return {**meta, "prompt_id": jid, "files": done["files"], "seconds": done["seconds"]}

                    job = jobs.start("video", f"Video ({backend})", run_vid)
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "job": job})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

    return StudioHandler


def create_server(host: str = "127.0.0.1", port: int = 8765) -> tuple[ThreadingHTTPServer, str, JobStore]:
    if host not in ALLOWED_BIND_HOSTS:
        raise ValueError("Web Studio must bind strictly to a loopback host (127.0.0.1, localhost, or ::1).")
    token = secrets.token_urlsafe(24)
    jobs = JobStore()
    server = ThreadingHTTPServer((host, port), make_handler(token, jobs))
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
  nav button { background: transparent; color: var(--muted); border: 1px solid transparent; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; }
  nav button.active { background: var(--surface2); color: var(--text); border-color: var(--accent); }
  main { max-width: 1240px; margin: 0 auto; padding: 20px; }
  .tab { display: none; }
  .tab.active { display: block; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
  .grid2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }
  h2 { margin: 0 0 12px; font-size: 17px; }
  h3 { margin: 0 0 8px; font-size: 14px; color: var(--accent2); }
  label { display: block; font-size: 12px; color: var(--muted); margin: 8px 0 4px; }
  input, select, textarea { width: 100%; background: #0b1122; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font: inherit; }
  textarea { min-height: 76px; resize: vertical; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .row > * { flex: 1; min-width: 110px; }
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
  .prog-wrap { background: #090e1c; border: 1px solid var(--border); border-radius: 999px; height: 10px; overflow: hidden; margin: 6px 0; }
  .prog-bar { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width .25s; }
  .check { display: flex; align-items: center; gap: 8px; margin: 8px 0; font-size: 13px; color: var(--text); }
  .check input { width: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  .muted { color: var(--muted); font-size: 12px; }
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
  <button data-tab="models" data-i18n="tab_models" onclick="openTab('models', this)">2. Modelos (API)</button>
  <button data-tab="images" data-i18n="tab_images" onclick="openTab('images', this)">3. Imagens &amp; Contínuo</button>
  <button data-tab="video" data-i18n="tab_video" onclick="openTab('video', this)">4. Vídeo</button>
  <button data-tab="tools" data-i18n="tab_tools" onclick="openTab('tools', this)">5. Ferramentas</button>
  <button data-tab="jobs" data-i18n="tab_jobs" onclick="openTab('jobs', this)">6. Fila &amp; Logs</button>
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
        <h2 data-i18n="svc_title">Serviços Locais (Loopback)</h2>
        <div id="svcList">Verificando...</div>
        <div class="row" style="margin-top:12px">
          <button class="btn sec" data-i18n="btn_free_cache" onclick="freeVram(false)">Limpar cache VRAM ComfyUI</button>
          <button class="btn sec" data-i18n="btn_unload" onclick="freeVram(true)">Descarregar modelos VRAM</button>
        </div>
        <p class="muted" style="margin-top:10px" data-i18n="vram_tip">Dica: liberar cache VRAM entre gerações evita o erro de VRAM insuficiente na 2ª imagem em placas de 4–8 GB.</p>
      </div>
    </div>
  </section>

  <!-- TAB 2: MODELS (OLLAMA API + HUGGING FACE API + PACKS) -->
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
          <input id="hfQuery" placeholder="Buscar: sd15, sdxl, wan 2.1, ltx, qwen3 gguf...">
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
      <p class="muted" data-i18n="packs_sub">Preencha a pasta externa do ComfyUI acima e aceite a licença para instalar com retomada automática (resumable download) ou verificar integridade.</p>
      <label class="check"><input type="checkbox" id="packAcceptExp"> <span data-i18n="chk_pack_exp">Autorizo pacotes experimentais (Wan 2.1, LTX-Video, MiniMax H3).</span></label>
      <div id="packsList" class="grid"></div>
    </div>
  </section>

  <!-- TAB 3: IMAGES & CONTINUOUS GENERATION -->
  <section id="tab-images" class="tab">
    <div class="grid2">
      <div class="card">
        <h2 data-i18n="img_title">Estúdio de Imagens &amp; Geração Contínua</h2>
        <label>Checkpoint (.safetensors)</label>
        <div class="row">
          <select id="imgCkpt"></select>
          <button class="btn sec sm" style="flex:0 0 auto" onclick="loadComfyModels()">↻</button>
        </div>
        <label data-i18n="lbl_img_prompt">Prompt (para storyboard contínuo, coloque 1 prompt por linha)</label>
        <textarea id="imgPrompt" placeholder="A red origami boat floating in a puddle, watercolour illustration"></textarea>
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
          <div><label>Init image</label><input id="imgInit" placeholder="ComfyUI input/ file"></div>
        </div>
        <label data-i18n="lbl_upload_init">Ou enviar imagem local para Img2Img</label>
        <input type="file" id="imgUpload" accept="image/png,image/jpeg,image/webp" onchange="uploadLocalRef(this, 'imgInit')">
        <label class="check"><input type="checkbox" id="imgChain" checked> <span data-i18n="chk_chain">Encadeamento contínuo Img2Img (--chain: frame N alimenta frame N+1)</span></label>
        <label class="check"><input type="checkbox" id="imgTiled"> <span data-i18n="chk_tiled">Usar VAEDecodeTiled (recomendado em GPUs de 4–8 GB ou &gt;512 px)</span></label>
        <label class="check"><input type="checkbox" id="imgFree" checked> <span data-i18n="chk_free">Liberar cache VRAM entre frames (evita erro na 2ª imagem)</span></label>
        <label class="check"><input type="checkbox" id="imgVideo"> <span data-i18n="chk_mkvid">Montar vídeo MP4 com os frames gerados (8 FPS)</span></label>
        <label class="check"><input type="checkbox" id="imgLowMem"> <span data-i18n="chk_lowmem">Permitir tentativa com pouca VRAM (--allow-low-memory)</span></label>
        <div class="row" style="margin-top:8px">
          <button class="btn" data-i18n="btn_gen_img" onclick="generateImages()">Gerar Imagens</button>
          <button class="btn sec" data-i18n="btn_copy_cli" onclick="copyImageCli()">Copiar CLI</button>
        </div>
      </div>

      <div class="card">
        <h2 data-i18n="gallery_title">Galeria &amp; Resultado</h2>
        <div id="imgStatus" class="muted">Nenhuma geração iniciada nesta sessão.</div>
        <div id="imgGallery" class="gallery"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4: VIDEO STUDIO -->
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
        <textarea id="vidPrompt" placeholder="A red paper boat drifting smoothly across a puddle in soft morning rain, cinematic lighting"></textarea>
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
        <label data-i18n="lbl_upload_ref">Ou enviar imagem local como referência / primeiro frame</label>
        <input type="file" id="vidUpload" accept="image/png,image/jpeg,image/webp" onchange="uploadLocalRef(this, 'vidRef')">
        <label class="check"><input type="checkbox" id="vidTiled" checked> <span data-i18n="chk_vtiled">Usar VAEDecodeTiled (reduz picos de VRAM)</span></label>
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
        <div id="vidPreflight" class="muted">Clique em "Verificar Nós &amp; Pesos" antes de renderizar para ver exatamente o que está instalado ou faltando no ComfyUI.</div>
        <div id="vidStatus" class="muted" style="margin-top:10px"></div>
        <div id="vidPlayer" style="margin-top:12px"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: TOOLS -->
  <section id="tab-tools" class="tab">
    <div class="grid">
      <div class="card">
        <h2 data-i18n="tool_code_title">Programação Local (OpenCode + Ollama)</h2>
        <label>Modelo Ollama</label>
        <input id="codeModel" value="qwen3:1.7b">
        <label>Pasta do projeto</label>
        <input id="codeDir" value="./meu-projeto">
        <button class="btn sec sm" style="margin-top:8px" onclick="copyText(`python community.py code ${document.getElementById('codeDir').value} --model ${document.getElementById('codeModel').value}`)">Copiar comando OpenCode</button>
      </div>
      <div class="card">
        <h2 data-i18n="tool_pdf_title">Mesclar PDFs Offline (pypdf)</h2>
        <label>Arquivo PDF de saída (novo)</label>
        <input id="pdfOut" placeholder="combinado.pdf">
        <label>PDFs de entrada (1 caminho por linha)</label>
        <textarea id="pdfIns" placeholder="parte1.pdf&#10;parte2.pdf"></textarea>
        <button class="btn sm" style="margin-top:8px" onclick="mergePdfUi()">Mesclar PDFs</button>
        <div id="pdfMsg" class="muted" style="margin-top:6px"></div>
      </div>
      <div class="card">
        <h2 data-i18n="tool_stt_title">Transcrição Local (Faster-Whisper)</h2>
        <label>Arquivo de áudio/vídeo</label>
        <input id="sttFile" value="audio.wav">
        <div class="row">
          <div><label>Modelo</label><select id="sttModel"><option>tiny</option><option selected>small</option><option>medium</option><option>large-v3</option></select></div>
          <div><label>Device</label><select id="sttDev"><option selected>auto</option><option>cpu</option><option>cuda</option></select></div>
          <div><label>Idioma</label><input id="sttLang" value="pt"></div>
        </div>
        <button class="btn sec sm" style="margin-top:8px" onclick="copyText(`python community.py transcribe ${document.getElementById('sttFile').value} --model ${document.getElementById('sttModel').value} --device ${document.getElementById('sttDev').value} --language ${document.getElementById('sttLang').value}`)">Copiar comando Transcribe</button>
      </div>
    </div>
  </section>

  <!-- TAB 6: JOBS -->
  <section id="tab-jobs" class="tab">
    <div class="card">
      <h2 data-i18n="jobs_title">Tarefas em Segundo Plano (Downloads, Imagens e Vídeos)</h2>
      <div id="jobsList" class="muted">Nenhuma tarefa registrada ainda.</div>
    </div>
  </section>
</main>

<script>
const TOKEN = "__COMMUNITY_TOKEN__";
let lang = "pt";
let lastHardware = null;

const I18N = {
  pt: {
    btn_stop: "■ Parar ComfyUI", btn_refresh: "↻ Atualizar",
    tab_dash: "1. Painel & GPU", tab_models: "2. Modelos (API)", tab_images: "3. Imagens & Contínuo",
    tab_video: "4. Vídeo", tab_tools: "5. Ferramentas", tab_jobs: "6. Fila & Logs",
    hw_title: "Hardware & Otimização Multi-GPU", lbl_comfy_flags: "Flags recomendadas para iniciar o ComfyUI",
    lbl_ollama_env: "Variáveis recomendadas para o Ollama", btn_apply_hw: "Aplicar perfil da minha GPU nas abas",
    svc_title: "Serviços Locais (Loopback)", btn_free_cache: "Limpar cache VRAM ComfyUI", btn_unload: "Descarregar modelos VRAM",
    vram_tip: "Dica: liberar cache VRAM entre gerações evita o erro de VRAM insuficiente na 2ª imagem em placas de 4–8 GB.",
    ollama_title: "Ollama — Modelos Locais & Pull via API", btn_pull: "Baixar via API",
    ollama_cat: "Catálogo recomendado para sua GPU", ollama_inst: "Instalados no Ollama",
    hf_title: "Hugging Face Hub API — Buscar & Baixar Pesos", lbl_store: "Pasta de modelos externa do ComfyUI (--store)",
    btn_search_hf: "Buscar HF", chk_lic: "Confirmo que revisei e aceito a licença do modelo antes de baixar.",
    packs_title: "Pacotes Curados Verificados (SHA-256 + Revisão Fixada)",
    packs_sub: "Preencha a pasta externa do ComfyUI acima e aceite a licença para instalar com retomada automática ou verificar integridade.",
    chk_pack_exp: "Autorizo pacotes experimentais (Wan 2.1, LTX-Video, MiniMax H3).",
    img_title: "Estúdio de Imagens & Geração Contínua", lbl_img_prompt: "Prompt (para storyboard contínuo, coloque 1 prompt por linha)",
    lbl_neg: "Prompt negativo", lbl_upload_init: "Ou enviar imagem local para Img2Img",
    chk_chain: "Encadeamento contínuo Img2Img (--chain: frame N alimenta frame N+1)",
    chk_tiled: "Usar VAEDecodeTiled (recomendado em GPUs de 4–8 GB ou >512 px)",
    chk_free: "Liberar cache VRAM entre frames (evita erro na 2ª imagem)",
    chk_mkvid: "Montar vídeo MP4 com os frames gerados (8 FPS)",
    chk_lowmem: "Permitir tentativa com pouca VRAM (--allow-low-memory)",
    btn_gen_img: "Gerar Imagens", btn_copy_cli: "Copiar CLI", gallery_title: "Galeria & Resultado",
    vid_title: "Estúdio de Vídeo Local (Multi-Backend)", lbl_upload_ref: "Ou enviar imagem local como referência / primeiro frame",
    chk_vtiled: "Usar VAEDecodeTiled (reduz picos de VRAM)", chk_vexp: "Autorizo backend experimental (--allow-experimental)",
    btn_preflight: "1. Verificar Nós & Pesos", btn_gen_vid: "2. Gerar Vídeo", vid_diag_title: "Diagnóstico Preflight & Player",
    tool_code_title: "Programação Local (OpenCode + Ollama)", tool_pdf_title: "Mesclar PDFs Offline (pypdf)",
    tool_stt_title: "Transcrição Local (Faster-Whisper)", jobs_title: "Tarefas em Segundo Plano (Downloads, Imagens e Vídeos)",
  },
  en: {
    btn_stop: "■ Stop ComfyUI", btn_refresh: "↻ Refresh",
    tab_dash: "1. Dashboard & GPU", tab_models: "2. Models (API)", tab_images: "3. Images & Continuous",
    tab_video: "4. Video", tab_tools: "5. Tools", tab_jobs: "6. Queue & Logs",
    hw_title: "Hardware & Multi-GPU Optimization", lbl_comfy_flags: "Recommended ComfyUI launch flags",
    lbl_ollama_env: "Recommended Ollama environment variables", btn_apply_hw: "Apply my GPU profile to forms",
    svc_title: "Local Services (Loopback)", btn_free_cache: "Clear ComfyUI VRAM Cache", btn_unload: "Unload VRAM Models",
    vram_tip: "Tip: clearing VRAM cache between generations prevents false VRAM errors on image #2 on 4–8 GB GPUs.",
    ollama_title: "Ollama — Local Models & API Pull", btn_pull: "Pull via API",
    ollama_cat: "Recommended catalog for your GPU", ollama_inst: "Installed in Ollama",
    hf_title: "Hugging Face Hub API — Search & Verified Download", lbl_store: "External ComfyUI models directory (--store)",
    btn_search_hf: "Search HF", chk_lic: "I confirm I reviewed and accept the model license before downloading.",
    packs_title: "Curated Verified Model Packs (SHA-256 + Pinned Revision)",
    packs_sub: "Enter your external ComfyUI models directory above and accept the license to install with resume support or verify checksums.",
    chk_pack_exp: "Allow experimental packs (Wan 2.1, LTX-Video, MiniMax H3).",
    img_title: "Image & Continuous Generation Studio", lbl_img_prompt: "Prompt (for storyboard continuity, put 1 prompt per line)",
    lbl_neg: "Negative prompt", lbl_upload_init: "Or upload a local image for Img2Img",
    chk_chain: "Continuous Img2Img chaining (--chain: frame N feeds frame N+1)",
    chk_tiled: "Use VAEDecodeTiled (recommended for 4–8 GB GPUs or >512 px)",
    chk_free: "Clear VRAM cache between frames (prevents image #2 error)",
    chk_mkvid: "Assemble continuous frames into MP4 video (8 FPS)",
    chk_lowmem: "Allow low-VRAM attempt (--allow-low-memory)",
    btn_gen_img: "Generate Images", btn_copy_cli: "Copy CLI", gallery_title: "Gallery & Output",
    vid_title: "Local Video Studio (Multi-Backend)", lbl_upload_ref: "Or upload a local reference / start frame",
    chk_vtiled: "Use VAEDecodeTiled (reduces VRAM peaks)", chk_vexp: "Allow experimental backend (--allow-experimental)",
    btn_preflight: "1. Preflight Check", btn_gen_vid: "2. Generate Video", vid_diag_title: "Preflight Diagnostics & Player",
    tool_code_title: "Local Coding (OpenCode + Ollama)", tool_pdf_title: "Offline PDF Merge (pypdf)",
    tool_stt_title: "Local Transcription (Faster-Whisper)", jobs_title: "Background Jobs (Downloads, Images, Video)",
  }
};

function applyI18n() {
  const dict = I18N[lang] || I18N.pt;
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  });
}

function openTab(id, btn) {
  document.querySelectorAll(".tab").forEach(el => el.classList.remove("active"));
  document.querySelectorAll("nav button").forEach(el => el.classList.remove("active"));
  document.getElementById("tab-" + id).classList.add("active");
  if (btn) btn.classList.add("active");
  else document.querySelector(`nav button[data-tab="${id}"]`)?.classList.add("active");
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
  navigator.clipboard?.writeText(text).then(() => alert("Copied:\n" + text)).catch(() => prompt("CLI command:", text));
}

async function apiGet(path) {
  const res = await fetch(path);
  return await res.json();
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Community-Token": TOKEN},
    body: JSON.stringify(body || {})
  });
  return await res.json();
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[m]));
}

function applyHardwarePreset() {
  if (!lastHardware) return;
  const img = lastHardware.image_defaults || {};
  const vid = lastHardware.video_defaults || {};
  document.getElementById("imgW").value = img.width || 512;
  document.getElementById("imgH").value = img.height || 512;
  document.getElementById("imgSteps").value = img.steps || 20;
  document.getElementById("imgTiled").checked = Boolean(img.tiled_vae);
  if (vid.backend) {
    document.getElementById("vidBackend").value = vid.backend;
    applyVideoDefaults();
  }
  document.getElementById("vidW").value = vid.width || 640;
  document.getElementById("vidH").value = vid.height || 384;
  document.getElementById("vidFrames").value = vid.frames || 33;
  document.getElementById("vidSteps").value = vid.steps || 20;
  document.getElementById("vidClipDev").value = vid.clip_device || "cpu";
  document.getElementById("vidTiled").checked = Boolean(vid.tiled_vae);
  alert(lang === "pt" ? "Perfil da GPU aplicado nas abas de Imagem e Vídeo." : "GPU profile applied to Image and Video forms.");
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
    document.getElementById("hwSummary").innerHTML =
      `<p><span class="badge b-info">${esc(hw.tier)}</span> ${esc(lang === "pt" ? hw.label_pt : hw.label_en)}</p>` +
      `<p>${gpuLine} · RAM: ${(hw.ram_total_mib/1024).toFixed(1)} GiB</p>`;
    document.getElementById("comfyFlags").textContent = "python main.py " + (hw.comfyui_args || []).join(" ");
    document.getElementById("ollamaEnv").textContent = Object.entries(hw.ollama_env || {}).map(([k,v]) => `${k}=${v}`).join("\\n");
    document.getElementById("hwWarnings").innerHTML = (hw.warnings || []).map(w => `<p class="badge b-warn" style="display:block;margin:6px 0;white-space:normal">${esc(w)}</p>`).join("");
    document.getElementById("imgTiled").checked = Boolean(hw.image_defaults?.tiled_vae);

    const q = h.queue || {running:0, pending:0};
    const imgOn = Boolean(h.services?.images?.reachable);
    document.getElementById("queuePill").textContent = imgOn ? `ComfyUI: ${q.running} run / ${q.pending} queue` : "ComfyUI: offline";

    const svcs = Object.entries(h.services || {}).map(([name, info]) =>
      `<tr><td><b>${esc(name)}</b></td><td>${esc(info.url)}</td><td><span class="badge ${info.reachable ? 'b-ok' : 'b-err'}">${info.reachable ? 'ONLINE' : 'offline'}</span></td></tr>`
    ).join("");
    document.getElementById("svcList").innerHTML = `<table><tr><th>Service</th><th>Loopback</th><th>Status</th></tr>${svcs}</table>`;
  }
  loadComfyModels();
  loadOllama();
  loadPacks();
  refreshJobs();
}

async function interruptComfy() {
  const res = await apiPost("/api/comfyui/interrupt", {clear_queue: true});
  alert(res.ok ? "ComfyUI interrupted and queue cleared." : res.error);
  refreshAll();
}

async function loadComfyModels() {
  const res = await apiGet("/api/comfyui/models");
  const sel = document.getElementById("imgCkpt");
  const ckpts = res.models?.checkpoints || [];
  if (ckpts.length) {
    sel.innerHTML = ckpts.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  } else {
    sel.innerHTML = `<option value="v1-5-pruned-emaonly-fp16.safetensors">v1-5-pruned-emaonly-fp16.safetensors (ComfyUI offline / no weights)</option>`;
  }
}

async function loadOllama() {
  const res = await apiGet("/api/ollama/models");
  const fitClass = {fits_gpu:"b-ok", tight_gpu:"b-warn", cpu_or_offload:"b-info", heavy:"b-err"};
  const rows = (res.catalog || []).map(m =>
    `<tr><td><b>${esc(m.tag)}</b><br><span class="muted">${esc(lang==="pt"?m.note_pt:m.note_en)}</span></td><td>${m.size_gib} GiB</td><td><span class="badge ${fitClass[m.fit]||'b-info'}">${esc(m.fit)}</span></td><td><button class="btn sm" onclick="pullOllama('${esc(m.tag)}')">Pull</button></td></tr>`
  ).join("");
  document.getElementById("ollamaCatalog").innerHTML = `<table><tr><th>Model</th><th>Size</th><th>GPU</th><th></th></tr>${rows}</table>`;
  if (!res.online) {
    document.getElementById("ollamaInstalled").innerHTML = `<span class="badge b-err">Ollama offline (127.0.0.1:11434)</span>`;
    return;
  }
  const inst = (res.installed || []).map(m =>
    `<tr><td>${esc(m.name)}</td><td>${((m.size||0)/1073741824).toFixed(2)} GiB</td><td><button class="btn danger sm" onclick="delOllama('${esc(m.name)}')">Del</button></td></tr>`
  ).join("");
  document.getElementById("ollamaInstalled").innerHTML = inst ? `<table>${inst}</table>` : `<span class="muted">No models installed.</span>`;
}

async function pullOllama(tag) {
  const model = tag || document.getElementById("ollamaPullInput").value.trim();
  if (!model) return alert("Enter a model tag (e.g. qwen3:4b).");
  const res = await apiPost("/api/ollama/pull", {model});
  if (!res.ok) return alert(res.error);
  watchJob(res.job.id, () => loadOllama());
}

async function delOllama(model) {
  if (!confirm("Delete " + model + " from local Ollama?")) return;
  const res = await apiPost("/api/ollama/delete", {model});
  if (!res.ok) return alert(res.error);
  loadOllama();
}

async function searchHF() {
  const q = document.getElementById("hfQuery").value.trim();
  const kind = document.getElementById("hfKind").value;
  if (!q) return;
  document.getElementById("hfResults").textContent = "Querying Hugging Face Hub API...";
  const res = await apiGet(`/api/hf/search?q=${encodeURIComponent(q)}&kind=${encodeURIComponent(kind)}&limit=10`);
  if (!res.ok) {
    document.getElementById("hfResults").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`;
    return;
  }
  const rows = (res.items || []).map(i =>
    `<tr><td><b>${esc(i.repo_id)}</b><br><span class="muted">lic: ${esc(i.license)} · dl: ${i.downloads.toLocaleString()}</span></td><td><button class="btn sec sm" onclick="inspectHF('${esc(i.repo_id)}')">Files</button></td></tr>`
  ).join("");
  document.getElementById("hfResults").innerHTML = rows ? `<table>${rows}</table>` : "No results.";
}

async function inspectHF(repo) {
  document.getElementById("hfInspect").textContent = "Reading pinned commit SHA & SHA-256 digests...";
  const res = await apiGet(`/api/hf/inspect?repo=${encodeURIComponent(repo)}`);
  if (!res.ok) {
    document.getElementById("hfInspect").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`;
    return;
  }
  const info = res.repo;
  const rows = (info.files || []).map(f => {
    const actions = [];
    if (f.sha256) actions.push(`<button class="btn sm" onclick="downloadHF('${esc(info.repo_id)}','${esc(f.rfilename)}','${esc(f.category)}')">Download (${esc(f.category)})</button>`);
    if (f.ollama_pull_hint) actions.push(`<button class="btn sec sm" onclick="pullOllama('${esc(f.ollama_pull_hint)}')">Ollama Pull</button>`);
    return `<tr><td><code>${esc(f.rfilename)}</code><br><span class="muted">${f.size_gib} GiB · ${f.sha256 ? 'SHA-256 OK' : 'no LFS SHA'}</span></td><td>${actions.join(" ")}</td></tr>`;
  }).join("");
  document.getElementById("hfInspect").innerHTML =
    `<h3>${esc(info.repo_id)} · <span class="muted">${esc(info.license)}</span></h3>` +
    (rows ? `<table>${rows}</table>` : `<span class="muted">No .safetensors or .gguf files found.</span>`);
}

async function downloadHF(repo, file, category) {
  const store = document.getElementById("storeDir").value.trim();
  const accept = document.getElementById("hfAcceptLic").checked;
  if (!store) return alert("Provide external ComfyUI models directory (--store).");
  if (!accept) return alert("Accept the license checkbox first.");
  const res = await apiPost("/api/hf/download", {repo, file, store, category, accept_license: true});
  if (!res.ok) return alert(res.error);
  watchJob(res.job.id, () => loadComfyModels());
}

async function loadPacks() {
  const res = await apiGet("/api/packs");
  const cards = Object.entries(res.packs || {}).map(([name, p]) =>
    `<div class="card" style="margin:0"><h3>${esc(name)} ${p.experimental ? '<span class="badge b-warn">experimental</span>' : '<span class="badge b-ok">stable</span>'}</h3>
    <p class="muted">${p.total_gib} GiB · VRAM ≥ ${(p.recommended_vram_mib/1024).toFixed(0)} GiB · ${esc(p.license)}</p>
    <div class="row" style="gap:6px">
      <button class="btn sm" onclick="installPack('${esc(name)}')">Install</button>
      <button class="btn sec sm" onclick="verifyPack('${esc(name)}')">Verify SHA-256</button>
    </div></div>`
  ).join("");
  document.getElementById("packsList").innerHTML = cards;
}

async function installPack(pack) {
  const store = document.getElementById("storeDir").value.trim();
  const accept = document.getElementById("hfAcceptLic").checked;
  const exp = document.getElementById("packAcceptExp").checked;
  if (!store) return alert("Provide external ComfyUI models directory (--store).");
  const res = await apiPost("/api/packs/install", {pack, store, accept_license: accept, allow_experimental: exp});
  if (!res.ok) return alert(res.error);
  watchJob(res.job.id, () => loadComfyModels());
}

async function verifyPack(pack) {
  const store = document.getElementById("storeDir").value.trim();
  if (!store) return alert("Provide external ComfyUI models directory (--store).");
  const res = await apiPost("/api/packs/verify", {pack, store});
  if (!res.ok) return alert(res.error);
  alert(res.complete ? `OK! Verified: ${res.verified.join(", ")}` : `Missing: ${res.missing.join(", ")}`);
}

async function freeVram(unload) {
  const res = await apiPost("/api/comfyui/free", {unload_models: unload});
  alert(res.ok ? "ComfyUI VRAM cleared." : res.error);
  refreshAll();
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
  if (target === "img2img") {
    document.getElementById("imgInit").value = res.name;
    document.getElementById("imgChain").checked = true;
  } else {
    document.getElementById("vidRef").value = res.name;
    openTab("video");
  }
}

function copyImageCli() {
  const p = (document.getElementById("imgPrompt").value.split("\\n")[0] || "").replace(/"/g, '\\"');
  const flags = [
    `python community.py image`,
    `--checkpoint "${document.getElementById("imgCkpt").value}"`,
    `--prompt "${p}"`,
    `--width ${document.getElementById("imgW").value} --height ${document.getElementById("imgH").value}`,
    `--steps ${document.getElementById("imgSteps").value} --cfg ${document.getElementById("imgCfg").value}`,
    `--count ${document.getElementById("imgCount").value} --seed ${document.getElementById("imgSeed").value}`,
  ];
  if (document.getElementById("imgChain").checked) flags.push(`--chain --denoise ${document.getElementById("imgDenoise").value}`);
  if (document.getElementById("imgTiled").checked) flags.push("--tiled-vae");
  if (document.getElementById("imgFree").checked) flags.push("--free-vram");
  if (document.getElementById("imgVideo").checked) flags.push("--make-video");
  flags.push("--wait");
  copyText(flags.join(" "));
}

function copyVideoCli() {
  const v = videoPayload();
  const p = (v.prompt || "").replace(/"/g, '\\"');
  const flags = [
    `python community.py video --backend ${v.backend}`,
    `--prompt "${p}"`,
    `--width ${v.width} --height ${v.height} --frames ${v.frames} --steps ${v.steps} --fps ${v.fps}`,
    `--clip-device ${v.clip_device}`,
  ];
  if (v.tiled_vae) flags.push("--tiled-vae");
  if (v.backend !== "sequence") flags.push("--allow-experimental");
  if (v.reference) flags.push(`--reference "${v.reference}"`);
  flags.push("--measure");
  copyText(flags.join(" "));
}

async function generateImages() {
  const payload = {
    checkpoint: document.getElementById("imgCkpt").value,
    prompt: document.getElementById("imgPrompt").value,
    negative: document.getElementById("imgNeg").value,
    width: Number(document.getElementById("imgW").value),
    height: Number(document.getElementById("imgH").value),
    steps: Number(document.getElementById("imgSteps").value),
    cfg: Number(document.getElementById("imgCfg").value),
    count: Number(document.getElementById("imgCount").value),
    seed: Number(document.getElementById("imgSeed").value),
    seed_step: Number(document.getElementById("imgSeedStep").value),
    denoise: Number(document.getElementById("imgDenoise").value),
    sampler: document.getElementById("imgSampler").value,
    scheduler: document.getElementById("imgSched").value,
    init_image: document.getElementById("imgInit").value.trim() || null,
    chain: document.getElementById("imgChain").checked,
    tiled_vae: document.getElementById("imgTiled").checked,
    free_vram: document.getElementById("imgFree").checked,
    make_video: document.getElementById("imgVideo").checked,
    allow_low_memory: document.getElementById("imgLowMem").checked,
  };
  const res = await apiPost("/api/image/generate", payload);
  if (!res.ok) return alert(res.error);
  document.getElementById("imgStatus").textContent = "Running continuous generation...";
  watchJob(res.job.id, job => renderImageResult(job));
}

function renderImageResult(job) {
  document.getElementById("imgStatus").innerHTML = job.status === "completed"
    ? `<span class="badge b-ok">Completed</span>`
    : `<span class="badge b-err">${esc(job.error || job.message)}</span>`;
  const items = job.result?.images || job.events || [];
  let html = "";
  for (const it of items) {
    for (const f of (it.files || [])) {
      const src = `/api/comfyui/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder||"")}&type=${encodeURIComponent(f.type||"output")}`;
      html += `<div class="thumb"><img src="${src}" loading="lazy"><div class="meta">
        <span>#${it.index} · seed ${it.seed}</span>
        <div class="row" style="gap:4px">
          <button class="btn sec sm" onclick="promoteImage('${esc(f.filename)}','${esc(f.subfolder||"")}','${esc(f.type||"output")}','img2img')">→ Img2Img</button>
          <button class="btn sec sm" onclick="promoteImage('${esc(f.filename)}','${esc(f.subfolder||"")}','${esc(f.type||"output")}','video')">→ Video</button>
        </div></div></div>`;
    }
  }
  if (job.result?.video?.files?.length) {
    const vf = job.result.video.files[0];
    const vsrc = `/api/comfyui/view?filename=${encodeURIComponent(vf.filename)}&subfolder=${encodeURIComponent(vf.subfolder||"")}&type=${encodeURIComponent(vf.type||"output")}`;
    html += `<div class="thumb" style="grid-column:1/-1"><video src="${vsrc}" controls autoplay loop></video></div>`;
  }
  document.getElementById("imgGallery").innerHTML = html;
}

function applyVideoDefaults() {
  const b = document.getElementById("vidBackend").value;
  const presets = {
    wan: {w:640, h:384, f:33, s:20, fps:16, m:"wan2.1_t2v_1.3B_fp16.safetensors", c:"umt5_xxl_fp8_e4m3fn_scaled.safetensors", v:"wan_2.1_vae.safetensors", l:"unet"},
    ltxv: {w:512, h:320, f:25, s:8, fps:24, m:"ltxv-2b-0.9.8-distilled-fp8.safetensors", c:"t5xxl_fp8_e4m3fn_scaled.safetensors", v:"(bundled)", l:"unet"},
    sequence: {w:512, h:320, f:12, s:15, fps:8, m:"v1-5-pruned-emaonly-fp16.safetensors", c:"(bundled)", v:"(bundled)", l:"unet"},
    "minimax-h3": {w:320, h:192, f:22, s:4, fps:24, m:"Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf", c:"qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", v:"minimax_h3_video_vae_fp16.safetensors", l:"gguf"},
  }[b];
  document.getElementById("vidW").value = presets.w;
  document.getElementById("vidH").value = presets.h;
  document.getElementById("vidFrames").value = presets.f;
  document.getElementById("vidSteps").value = presets.s;
  document.getElementById("vidFps").value = presets.fps;
  document.getElementById("vidModel").value = presets.m;
  document.getElementById("vidClip").value = presets.c;
  document.getElementById("vidVae").value = presets.v;
  document.getElementById("vidLoader").value = presets.l;
}

function videoPayload() {
  const b = document.getElementById("vidBackend").value;
  const m = document.getElementById("vidModel").value.trim();
  return {
    backend: b,
    prompt: document.getElementById("vidPrompt").value,
    negative: document.getElementById("vidNeg").value,
    width: Number(document.getElementById("vidW").value),
    height: Number(document.getElementById("vidH").value),
    frames: Number(document.getElementById("vidFrames").value),
    steps: Number(document.getElementById("vidSteps").value),
    fps: Number(document.getElementById("vidFps").value),
    unet: m,
    checkpoint: m,
    clip: document.getElementById("vidClip").value.trim(),
    vae: document.getElementById("vidVae").value.trim(),
    loader: document.getElementById("vidLoader").value,
    clip_device: document.getElementById("vidClipDev").value,
    reference: document.getElementById("vidRef").value.trim() || null,
    tiled_vae: document.getElementById("vidTiled").checked,
    allow_experimental: document.getElementById("vidExp").checked,
    allow_low_memory: document.getElementById("vidLowMem").checked,
  };
}

async function videoPreflight() {
  document.getElementById("vidPreflight").textContent = "Querying ComfyUI /object_info...";
  const res = await apiPost("/api/video/preflight", videoPayload());
  if (!res.ok) {
    document.getElementById("vidPreflight").innerHTML = `<span class="badge b-err">${esc(res.error)}</span>`;
    return;
  }
  const pf = res.preflight;
  let html = pf.ok
    ? `<span class="badge b-ok">PREFLIGHT OK — all nodes and weights found!</span>`
    : `<span class="badge b-err">Missing ComfyUI nodes or weights</span>`;
  if (pf.missing_nodes?.length) html += `<p><b>Missing nodes:</b> ${esc(pf.missing_nodes.join(", "))}</p>`;
  if (pf.missing_models?.length) {
    html += `<p><b>Missing weights:</b></p><ul>` + pf.missing_models.map(m =>
      `<li><code>${esc(m.requested)}</code> (${esc(m.class_type)}) — installed: ${m.available_count}</li>`
    ).join("") + `</ul>`;
  }
  if (pf.warnings?.length) html += pf.warnings.map(w => `<p class="badge b-warn" style="display:block;white-space:normal">${esc(w)}</p>`).join("");
  document.getElementById("vidPreflight").innerHTML = html;
}

async function generateVideo() {
  const res = await apiPost("/api/video/generate", videoPayload());
  if (!res.ok) return alert(res.error);
  document.getElementById("vidStatus").textContent = "Rendering video...";
  watchJob(res.job.id, job => {
    document.getElementById("vidStatus").innerHTML = job.status === "completed"
      ? `<span class="badge b-ok">Video ready in ${job.result?.seconds || 0}s</span>`
      : `<span class="badge b-err">${esc(job.error || job.message)}</span>`;
    const files = job.result?.files || [];
    if (files.length) {
      const f = files[0];
      const vsrc = `/api/comfyui/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder||"")}&type=${encodeURIComponent(f.type||"output")}`;
      document.getElementById("vidPlayer").innerHTML = `<video src="${vsrc}" controls autoplay loop style="width:100%;border-radius:8px"></video>`;
    }
  });
}

async function mergePdfUi() {
  const output = document.getElementById("pdfOut").value.trim();
  const inputs = document.getElementById("pdfIns").value.split("\\n").map(s => s.trim()).filter(Boolean);
  const res = await apiPost("/api/tools/pdf-merge", {output, inputs});
  document.getElementById("pdfMsg").innerHTML = res.ok
    ? `<span class="badge b-ok">Saved: ${esc(res.output)}</span>`
    : `<span class="badge b-err">${esc(res.error)}</span>`;
}

async function refreshJobs() {
  const res = await apiGet("/api/jobs");
  const list = res.jobs || [];
  if (!list.length) {
    document.getElementById("jobsList").innerHTML = `<span class="muted">No background jobs yet.</span>`;
    return;
  }
  document.getElementById("jobsList").innerHTML = list.map(j => {
    const cls = j.status === "completed" ? "b-ok" : (j.status === "failed" ? "b-err" : "b-info");
    return `<div class="card" style="margin-bottom:10px">
      <div class="row" style="justify-content:space-between"><b>${esc(j.title)}</b><span class="badge ${cls}">${esc(j.status)} · ${j.percent}%</span></div>
      <div class="prog-wrap"><div class="prog-bar" style="width:${j.percent}%"></div></div>
      <div class="muted">${esc(j.message)}</div>
    </div>`;
  }).join("");
}

function watchJob(jobId, onDone) {
  refreshJobs();
  const check = async () => {
    const res = await apiGet("/api/jobs/" + jobId);
    refreshJobs();
    if (!res.ok) return;
    const job = res.job;
    if (job.kind === "image" && job.events?.length) renderImageResult(job);
    if (job.status === "running") {
      setTimeout(check, 1200);
    } else if (onDone) {
      onDone(job);
    }
  };
  setTimeout(check, 800);
}

applyI18n();
refreshAll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
