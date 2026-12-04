"""Local entry point for independent services, multi-GPU optimization, continuous images, video, LLM, TTS, and pipelines."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import uuid

import cloud_client
import comfy_ws
import config_store
import hardware
import history_store
import llm_client
import model_registry
import modelpacks
import presets
import tts_local
import workflows

ROOT = Path(__file__).resolve().parent
VERSION = "1.1.0"
ENDPOINTS = {
    "ollama": ("IA_OLLAMA_URL", "http://127.0.0.1:11434", "/api/version"),
    "openai-llm": ("IA_OPENAI_URL", "http://127.0.0.1:8081", "/v1/models"),
    "images": ("IA_COMFYUI_URL", "http://127.0.0.1:8188", "/system_stats"),
    "automation": ("IA_N8N_URL", "http://127.0.0.1:5678", "/healthz"),
    "pdf": ("IA_PDF_URL", "http://127.0.0.1:8080", "/"),
    "voice-conversion": ("IA_VOICE_URL", "http://127.0.0.1:18888", "/"),
}
ENDPOINT_CONFIG_KEYS = {
    "ollama": "ollama_url",
    "openai-llm": "openai_url",
    "images": "comfyui_url",
    "automation": "n8n_url",
    "pdf": "stirling_pdf_url",
    "voice-conversion": "voice_conversion_url",
}
SAFE_UPSCALE_METHODS = {"lanczos", "bicubic", "bilinear", "area", "nearest-exact"}
SAFE_MASK_CHANNELS = {"red", "alpha", "green", "blue"}
MODEL_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*\Z")
IMAGE_FILENAME_RE = re.compile(r"[\w.-]+\.(?:png|jpe?g|webp)\Z", re.IGNORECASE)
SAFE_SAMPLERS = {
    "euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral",
    "lms", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_2m", "dpmpp_2m_sde",
    "dpmpp_3m_sde", "ddim", "uni_pc", "uni_pc_bh2", "res_multistep",
}
SAFE_SCHEDULERS = {"normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform", "beta"}
OFFLOAD_ARGV_FLAGS = {"--lowvram", "--novram", "--cpu", "--directml", "--medvram"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def endpoint(service: str) -> str:
    key, default, _ = ENDPOINTS[service]
    raw_env = os.environ.get(key, "").strip()
    if raw_env:
        url = raw_env.rstrip("/")
    else:
        cfg_key = ENDPOINT_CONFIG_KEYS.get(service)
        url = str(config_store.get_setting(cfg_key, default=default) if cfg_key else default).rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{key}: expected a loopback HTTP URL with no path or credentials.")
    _ = parsed.port
    return url


def _format_http_error(service: str, path: str, exc: HTTPError) -> str:
    raw = b""
    try:
        raw = exc.read(65_536)
    except OSError:
        pass
    detail = ""
    if raw:
        text = raw.decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                parts: list[str] = []
                err = parsed.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or ""
                    extra = err.get("details") or ""
                    if msg or extra:
                        parts.append(f"{msg} ({extra})".strip(" ()"))
                elif isinstance(err, str) and err:
                    parts.append(err)
                node_errors = parsed.get("node_errors")
                if isinstance(node_errors, dict) and node_errors:
                    for node_id, nerr in list(node_errors.items())[:4]:
                        ctype = nerr.get("class_type", "?")
                        errs = nerr.get("errors") or []
                        emsgs = "; ".join(
                            f"{e.get('message', '')} {e.get('details', '')}".strip()
                            for e in errs[:3]
                            if isinstance(e, dict)
                        )
                        parts.append(f"node {node_id} ({ctype}): {emsgs}")
                detail = " | ".join(p for p in parts if p) or text[:500]
            else:
                detail = text[:500]
        except ValueError:
            detail = text[:500]
    if detail:
        return f"{service} {path} HTTP {exc.code}: {detail}"
    return f"{service} {path} HTTP {exc.code}: {exc.reason}"


def request(service: str, path: str, payload: Any = None, timeout: int = 15, max_bytes: int = 1_000_001) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(endpoint(service) + path, data, {"Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
            return response.read(max_bytes)
    except HTTPError as exc:
        raise ValueError(_format_http_error(service, path, exc)) from exc


def read_json(service: str, path: str, payload: Any = None, timeout: int = 15) -> Any:
    raw = request(service, path, payload, timeout=timeout)
    if len(raw) > 1_000_000:
        raise ValueError("Service response exceeds the local API limit.")
    return json.loads(raw)


def _validate_weight_name(name: str, extensions: tuple[str, ...], label: str) -> str:
    if (
        not name
        or name.startswith(("/", "\\"))
        or any(c in name for c in "\\:\x00")
        or ".." in PurePosixPath(name).parts
        or not name.lower().endswith(extensions)
    ):
        ext_list = " or ".join(extensions)
        raise ValueError(f"Select a valid {ext_list} {label} filename.")
    return name


def _validate_reference_filename(name: str) -> str:
    if not IMAGE_FILENAME_RE.fullmatch(name):
        raise ValueError("Use an image filename (.png/.jpg/.webp) already in the ComfyUI input directory.")
    return name


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def align_multiple(value: int, step: int, minimum: int, maximum: int) -> int:
    clamped = max(minimum, min(maximum, int(value)))
    aligned = (clamped // step) * step
    return max(minimum, aligned)


def align_frame_grid(frames: int, modulus: int, remainder: int, minimum: int, maximum: int = 1000) -> int:
    value = max(minimum, min(maximum, int(frames)))
    while value % modulus != remainder:
        value += 1
    return value


def parse_lora_spec(spec: str) -> dict[str, Any]:
    """Parse 'name.safetensors[:strength_model[:strength_clip]]' into a validated LoRA dict."""
    parts = spec.split(":")
    if len(parts) > 3 or not parts[0].strip():
        raise ValueError(f"Invalid LoRA specification: {spec}. Expected name.safetensors[:strength[:clip_strength]].")
    name = _validate_weight_name(parts[0].strip(), (".safetensors",), "LoRA")
    sm = float(parts[1]) if len(parts) >= 2 and parts[1].strip() else 0.8
    sc = float(parts[2]) if len(parts) == 3 and parts[2].strip() else sm
    if not (-5.0 <= sm <= 5.0 and -5.0 <= sc <= 5.0):
        raise ValueError("LoRA strengths must be between -5.0 and 5.0.")
    return {"name": name, "strength_model": sm, "strength_clip": sc}


def _normalize_loras(loras: list[dict[str, Any] | str] | None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in loras or []:
        if isinstance(item, str):
            result.append(parse_lora_spec(item))
        elif isinstance(item, dict):
            name = _validate_weight_name(str(item.get("name") or "").strip(), (".safetensors",), "LoRA")
            sm = float(item.get("strength_model", 0.8))
            sc = float(item.get("strength_clip", sm))
            if not (-5.0 <= sm <= 5.0 and -5.0 <= sc <= 5.0):
                raise ValueError("LoRA strengths must be between -5.0 and 5.0.")
            result.append({"name": name, "strength_model": sm, "strength_clip": sc})
        else:
            raise ValueError("Each LoRA must be a string or dict.")
    if len(result) > 6:
        raise ValueError("At most 6 chained LoRAs are supported per graph.")
    return result


def image_graph(
    checkpoint: str,
    prompt: str,
    seed: int,
    size: int = 512,
    *,
    width: int | None = None,
    height: int | None = None,
    negative: str = "",
    steps: int = 20,
    cfg: float = 6,
    sampler: str = "euler",
    scheduler: str = "normal",
    batch_size: int = 1,
    tiled_vae: bool = False,
    tile_size: int = 512,
    init_image: str | None = None,
    denoise: float = 1,
    loras: list[dict[str, Any] | str] | None = None,
    controlnet: str | None = None,
    control_image: str | None = None,
    control_strength: float = 0.8,
    control_start: float = 0.0,
    control_end: float = 1.0,
    mask_image: str | None = None,
    mask_channel: str = "red",
    grow_mask_by: int = 6,
    filename_prefix: str = "community",
) -> dict[str, Any]:
    if not checkpoint or any(c in checkpoint for c in "\\:\x00") or checkpoint.startswith("/") or ".." in PurePosixPath(checkpoint).parts or not checkpoint.endswith(".safetensors"):
        raise ValueError("Select a .safetensors checkpoint by filename.")
    if not prompt.strip():
        raise ValueError("Enter an image prompt.")
    if not 0 <= seed < 2**64:
        raise ValueError("Unsupported seed or image size.")

    if width is None and height is None:
        if size not in (512, 768, 1024):
            raise ValueError("Unsupported seed or image size.")
        w = h = size
    else:
        w = width if width is not None else size
        h = height if height is not None else size
        if not (256 <= w <= 2048 and 256 <= h <= 2048 and w % 8 == 0 and h % 8 == 0):
            raise ValueError("Width and height must be multiples of 8 between 256 and 2048.")

    if not 1 <= steps <= 150:
        raise ValueError("Steps must be between 1 and 150.")
    if not 0.5 <= float(cfg) <= 30.0:
        raise ValueError("CFG must be between 0.5 and 30.0.")
    if sampler not in SAFE_SAMPLERS:
        raise ValueError(f"Unsupported sampler: {sampler}")
    if scheduler not in SAFE_SCHEDULERS:
        raise ValueError(f"Unsupported scheduler: {scheduler}")
    if not 1 <= batch_size <= 8:
        raise ValueError("Batch size must be between 1 and 8.")
    if not 0.05 <= float(denoise) <= 1.0:
        raise ValueError("Denoise must be between 0.05 and 1.0.")
    if not re.fullmatch(r"[A-Za-z0-9_./-]{1,80}", filename_prefix) or ".." in filename_prefix:
        raise ValueError("Invalid filename prefix.")
    if (controlnet is None) != (control_image is None):
        raise ValueError("ControlNet requires both controlnet model filename and control_image.")
    if controlnet is not None:
        if any(c in controlnet for c in "\\:\x00") or controlnet.startswith("/") or ".." in PurePosixPath(controlnet).parts or not controlnet.endswith(".safetensors"):
            raise ValueError("Select a .safetensors ControlNet model by filename.")
        _validate_reference_filename(control_image or "")
        if not 0.0 <= float(control_strength) <= 2.0:
            raise ValueError("ControlNet strength must be between 0.0 and 2.0.")
        if not (0.0 <= float(control_start) < float(control_end) <= 1.0):
            raise ValueError("ControlNet start/end percent must satisfy 0.0 <= start < end <= 1.0.")
    if mask_image is not None:
        if init_image is None:
            raise ValueError("Inpainting with mask_image requires an init_image.")
        _validate_reference_filename(mask_image)
        if mask_channel not in SAFE_MASK_CHANNELS:
            raise ValueError(f"Unsupported mask channel: {mask_channel}")
        if not 0 <= int(grow_mask_by) <= 64:
            raise ValueError("grow_mask_by must be between 0 and 64.")

    parsed_loras = _normalize_loras(loras)
    graph: dict[str, Any] = {
        "1": _node("CheckpointLoaderSimple", ckpt_name=checkpoint),
    }
    model_ref: list[Any] = ["1", 0]
    clip_ref: list[Any] = ["1", 1]
    for idx, lora in enumerate(parsed_loras, start=1):
        lid = f"lora_{idx}"
        graph[lid] = _node(
            "LoraLoader",
            model=model_ref,
            clip=clip_ref,
            lora_name=lora["name"],
            strength_model=lora["strength_model"],
            strength_clip=lora["strength_clip"],
        )
        model_ref = [lid, 0]
        clip_ref = [lid, 1]

    graph["2"] = _node("CLIPTextEncode", clip=clip_ref, text=prompt)
    graph["3"] = _node("CLIPTextEncode", clip=clip_ref, text=negative)

    pos_ref: list[Any] = ["2", 0]
    neg_ref: list[Any] = ["3", 0]
    if controlnet is not None and control_image is not None:
        graph["cn_loader"] = _node("ControlNetLoader", control_net_name=controlnet)
        graph["cn_image"] = _node("LoadImage", image=control_image)
        graph["cn_apply"] = _node(
            "ControlNetApplyAdvanced",
            positive=pos_ref,
            negative=neg_ref,
            control_net=["cn_loader", 0],
            image=["cn_image", 0],
            strength=float(control_strength),
            start_percent=float(control_start),
            end_percent=float(control_end),
            vae=["1", 2],
        )
        pos_ref = ["cn_apply", 0]
        neg_ref = ["cn_apply", 1]

    if init_image is not None:
        _validate_reference_filename(init_image)
        graph["8"] = _node("LoadImage", image=init_image)
        graph["9"] = _node("ImageScale", image=["8", 0], upscale_method="lanczos", width=w, height=h, crop="center")
        if mask_image is not None:
            graph["mask_load"] = _node("LoadImageMask", image=mask_image, channel=mask_channel)
            graph["4"] = _node(
                "VAEEncodeForInpaint",
                pixels=["9", 0],
                vae=["1", 2],
                mask=["mask_load", 0],
                grow_mask_by=int(grow_mask_by),
            )
        else:
            graph["4"] = _node("VAEEncode", pixels=["9", 0], vae=["1", 2])
    else:
        graph["4"] = _node("EmptyLatentImage", width=w, height=h, batch_size=batch_size)

    graph["5"] = _node(
        "KSampler",
        model=model_ref,
        positive=pos_ref,
        negative=neg_ref,
        latent_image=["4", 0],
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler,
        scheduler=scheduler,
        denoise=denoise,
    )

    if tiled_vae:
        clamped_tile = align_multiple(tile_size, 64, 256, 1024)
        graph["6"] = _node(
            "VAEDecodeTiled",
            samples=["5", 0],
            vae=["1", 2],
            tile_size=clamped_tile,
            overlap=64,
            temporal_size=64,
            temporal_overlap=8,
        )
    else:
        graph["6"] = _node("VAEDecode", samples=["5", 0], vae=["1", 2])

    graph["7"] = _node("SaveImage", images=["6", 0], filename_prefix=filename_prefix)
    return graph


def upscale_graph(
    image_name: str,
    *,
    upscale_model: str | None = None,
    scale_by: float = 2.0,
    post_scale: float = 1.0,
    method: str = "lanczos",
    filename_prefix: str = "community_upscale",
) -> dict[str, Any]:
    """Native ComfyUI upscale graph: UpscaleModelLoader+ImageUpscaleWithModel or fallback ImageScaleBy."""
    _validate_reference_filename(image_name)
    if method not in SAFE_UPSCALE_METHODS:
        raise ValueError(f"Unsupported upscale method '{method}'. Choose: {', '.join(sorted(SAFE_UPSCALE_METHODS))}")
    if not 0.25 <= float(scale_by) <= 8.0:
        raise ValueError("scale_by must be between 0.25 and 8.0.")
    if not 0.25 <= float(post_scale) <= 4.0:
        raise ValueError("post_scale must be between 0.25 and 4.0.")
    if not re.fullmatch(r"[A-Za-z0-9_./-]{1,80}", filename_prefix) or ".." in filename_prefix:
        raise ValueError("Invalid filename prefix.")

    graph: dict[str, Any] = {"1": _node("LoadImage", image=image_name)}
    if upscale_model:
        if any(c in upscale_model for c in "\\:\x00") or upscale_model.startswith("/") or ".." in PurePosixPath(upscale_model).parts or not upscale_model.lower().endswith((".safetensors", ".pth")):
            raise ValueError("Select a valid upscale model filename (.safetensors or user-installed .pth).")
        graph["2"] = _node("UpscaleModelLoader", model_name=upscale_model)
        graph["3"] = _node("ImageUpscaleWithModel", upscale_model=["2", 0], image=["1", 0])
        if abs(float(post_scale) - 1.0) > 1e-4:
            graph["4"] = _node("ImageScaleBy", image=["3", 0], upscale_method=method, scale_by=float(post_scale))
            graph["5"] = _node("SaveImage", images=["4", 0], filename_prefix=filename_prefix)
        else:
            graph["4"] = _node("SaveImage", images=["3", 0], filename_prefix=filename_prefix)
    else:
        graph["2"] = _node("ImageScaleBy", image=["1", 0], upscale_method=method, scale_by=float(scale_by))
        graph["3"] = _node("SaveImage", images=["2", 0], filename_prefix=filename_prefix)
    return graph


def flux_image_graph(
    unet_name: str,
    prompt: str,
    seed: int,
    *,
    clip_name1: str = "clip_l.safetensors",
    clip_name2: str = "t5xxl_fp8_e4m3fn_scaled.safetensors",
    vae_name: str = "ae.safetensors",
    loader: str = "unet",
    clip_type: str = "flux",
    clip_device: str = "cpu",
    width: int = 1024,
    height: int = 1024,
    steps: int = 20,
    guidance: float = 3.5,
    sampler: str = "euler",
    scheduler: str = "simple",
    batch_size: int = 1,
    tiled_vae: bool = True,
    loras: list[dict[str, Any] | str] | None = None,
    filename_prefix: str = "community-flux",
) -> dict[str, Any]:
    """Native ComfyUI Flux / SD3.5 GGUF or FP8 image workflow (fits 6-12 GB with GGUF + CPU CLIP offload)."""
    if not prompt.strip() or not 0 <= seed < 2**64:
        raise ValueError("Invalid Flux prompt or seed.")
    if loader not in {"unet", "gguf"}:
        raise ValueError("Loader must be 'unet' or 'gguf'.")
    if clip_type not in {"flux", "sd3"}:
        raise ValueError("clip_type must be 'flux' or 'sd3'.")
    if clip_device not in {"default", "cpu"}:
        raise ValueError("clip_device must be 'default' or 'cpu'.")
    if sampler not in SAFE_SAMPLERS or scheduler not in SAFE_SCHEDULERS:
        raise ValueError("Unsupported sampler or scheduler.")
    if not 1 <= steps <= 100:
        raise ValueError("Steps must be between 1 and 100.")
    if not 0.0 <= float(guidance) <= 30.0:
        raise ValueError("Guidance must be between 0.0 and 30.0.")

    _validate_weight_name(unet_name, (".gguf",) if loader == "gguf" else (".safetensors",), "Flux diffusion model")
    _validate_weight_name(clip_name1, (".safetensors", ".gguf"), "CLIP 1")
    _validate_weight_name(clip_name2, (".safetensors", ".gguf"), "CLIP 2")
    _validate_weight_name(vae_name, (".safetensors",), "Flux VAE")

    w = align_multiple(width, 16, 256, 2048)
    h = align_multiple(height, 16, 256, 2048)
    parsed_loras = _normalize_loras(loras)

    model_loader = (
        _node("UnetLoaderGGUF", unet_name=unet_name)
        if loader == "gguf"
        else _node("UNETLoader", unet_name=unet_name, weight_dtype="default")
    )
    graph: dict[str, Any] = {
        "1": model_loader,
        "2": _node("DualCLIPLoader", clip_name1=clip_name1, clip_name2=clip_name2, type=clip_type, device=clip_device),
        "3": _node("VAELoader", vae_name=vae_name),
    }
    model_ref: list[Any] = ["1", 0]
    for idx, lora in enumerate(parsed_loras, start=1):
        lid = f"lora_{idx}"
        graph[lid] = _node("LoraLoaderModelOnly", model=model_ref, lora_name=lora["name"], strength_model=lora["strength_model"])
        model_ref = [lid, 0]

    graph["4"] = _node("CLIPTextEncode", clip=["2", 0], text=prompt.strip())
    graph["5"] = _node("FluxGuidance", conditioning=["4", 0], guidance=float(guidance))
    graph["6"] = _node("CLIPTextEncode", clip=["2", 0], text="")
    graph["7"] = _node("EmptySD3LatentImage", width=w, height=h, batch_size=max(1, min(int(batch_size), 4)))
    graph["8"] = _node(
        "KSampler",
        model=model_ref,
        positive=["5", 0],
        negative=["6", 0],
        latent_image=["7", 0],
        seed=seed,
        steps=steps,
        cfg=1.0,
        sampler_name=sampler,
        scheduler=scheduler,
        denoise=1.0,
    )
    graph["9"] = (
        _node("VAEDecodeTiled", samples=["8", 0], vae=["3", 0], tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)
        if tiled_vae
        else _node("VAEDecode", samples=["8", 0], vae=["3", 0])
    )
    graph["10"] = _node("SaveImage", images=["9", 0], filename_prefix=filename_prefix)
    return graph


def video_graph(
    prompt: str,
    seed: int,
    reference: str | None = None,
    *,
    width: int = 320,
    height: int = 192,
    length: int = 22,
    steps: int = 2,
    sampler: str = "euler",
    scheduler: str = "beta",
    loader: str = "gguf",
    unet_name: str = "Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf",
    clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors",
    audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors",
    clip_device: str = "default",
    tiled_vae: bool = False,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    fps: int = 24,
    filename_prefix: str = "community-video",
) -> dict[str, Any]:
    """Fixed MiniMax H3 AV graph: uses MiniMaxH3SigmaShift and Autogrow ref_images.ref_image_0."""
    if not prompt.strip() or not 0 <= seed < 2**64:
        raise ValueError("Invalid video prompt or seed.")
    if loader not in {"gguf", "unet"}:
        raise ValueError("Loader must be 'gguf' or 'unet'.")
    if clip_device not in {"default", "cpu"}:
        raise ValueError("clip_device must be 'default' or 'cpu'.")
    if sampler not in SAFE_SAMPLERS or scheduler not in SAFE_SCHEDULERS:
        raise ValueError("Unsupported video sampler or scheduler.")
    if not 1 <= steps <= 80:
        raise ValueError("Video steps must be between 1 and 80.")

    _validate_weight_name(unet_name, (".gguf",) if loader == "gguf" else (".safetensors",), "diffusion model")
    _validate_weight_name(clip_name, (".safetensors", ".gguf"), "text encoder")
    _validate_weight_name(video_vae_name, (".safetensors",), "video VAE")
    _validate_weight_name(audio_vae_name, (".safetensors",), "audio VAE")

    w = align_multiple(width, 32, 192, 1344)
    h = align_multiple(height, 32, 192, 1344)
    aligned_length = align_frame_grid(length, 17, 5, minimum=5, maximum=362)

    effective_prompt = prompt.strip()
    if reference is not None and "<Picture 1>" not in effective_prompt:
        effective_prompt = f"<Picture 1> {effective_prompt}"

    if loader == "gguf":
        model_loader = _node("UnetLoaderGGUF", unet_name=unet_name)
    else:
        model_loader = _node("UNETLoader", unet_name=unet_name, weight_dtype="default")

    decode_node = (
        _node("VAEDecodeTiled", samples=["10", 0], vae=["3", 0], tile_size=512, overlap=64, temporal_size=32, temporal_overlap=8)
        if tiled_vae
        else _node("VAEDecode", samples=["10", 0], vae=["3", 0])
    )

    graph: dict[str, Any] = {
        "1": model_loader,
        "16": _node("MiniMaxH3SigmaShift", model=["1", 0], shift_video=shift_video, shift_audio=shift_audio),
        "2": _node("CLIPLoader", clip_name=clip_name, type="minimax", device=clip_device),
        "3": _node("VAELoader", vae_name=video_vae_name),
        "4": _node("VAELoader", vae_name=audio_vae_name),
        "5": _node(
            "MiniMaxH3ReferenceToVideo",
            clip=["2", 0],
            vae=["3", 0],
            audio_vae=["4", 0],
            prompt=effective_prompt,
            width=w,
            height=h,
            length=aligned_length,
            ref_image_size="match",
        ),
        "6": _node("BasicGuider", model=["16", 0], conditioning=["5", 0]),
        "7": _node("BasicScheduler", model=["16", 0], scheduler=scheduler, steps=steps, denoise=1),
        "8": _node("KSamplerSelect", sampler_name=sampler),
        "9": _node("RandomNoise", noise_seed=seed),
        "10": _node(
            "SamplerCustomAdvanced",
            noise=["9", 0],
            guider=["6", 0],
            sampler=["8", 0],
            sigmas=["7", 0],
            latent_image=["5", 1],
        ),
        "11": decode_node,
        "12": _node("VAEDecodeAudio", samples=["10", 0], vae=["4", 0]),
        "13": _node("CreateVideo", images=["11", 0], audio=["12", 0], fps=fps),
        "14": _node("SaveVideo", video=["13", 0], filename_prefix=filename_prefix, format="mp4", codec="auto"),
    }
    if reference is not None:
        _validate_reference_filename(reference)
        graph["15"] = _node("LoadImage", image=reference)
        graph["5"]["inputs"]["ref_images.ref_image_0"] = ["15", 0]
    return graph


def wan_video_graph(
    prompt: str,
    seed: int,
    *,
    negative: str = "blurry, low quality, distorted, static, watermark",
    reference: str | None = None,
    width: int = 640,
    height: int = 384,
    length: int = 33,
    steps: int = 20,
    cfg: float = 6.0,
    sampler: str = "uni_pc",
    scheduler: str = "simple",
    shift: float = 8.0,
    fps: int = 16,
    loader: str = "unet",
    unet_name: str = "wan2.1_t2v_1.3B_fp16.safetensors",
    clip_name: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    vae_name: str = "wan_2.1_vae.safetensors",
    clip_device: str = "cpu",
    tiled_vae: bool = True,
    filename_prefix: str = "community-wan",
) -> dict[str, Any]:
    """Lightweight native ComfyUI Wan 2.1/2.2 video workflow (T2V or I2V, fits 6-12 GB GPUs)."""
    if not prompt.strip() or not 0 <= seed < 2**64:
        raise ValueError("Invalid video prompt or seed.")
    if loader not in {"unet", "gguf"}:
        raise ValueError("Loader must be 'unet' or 'gguf'.")
    if clip_device not in {"default", "cpu"}:
        raise ValueError("clip_device must be 'default' or 'cpu'.")
    if sampler not in SAFE_SAMPLERS or scheduler not in SAFE_SCHEDULERS:
        raise ValueError("Unsupported video sampler or scheduler.")
    if not 1 <= steps <= 80:
        raise ValueError("Video steps must be between 1 and 80.")

    _validate_weight_name(unet_name, (".gguf",) if loader == "gguf" else (".safetensors",), "Wan diffusion model")
    _validate_weight_name(clip_name, (".safetensors", ".gguf"), "Wan text encoder")
    _validate_weight_name(vae_name, (".safetensors",), "Wan VAE")

    w = align_multiple(width, 16, 256, 1280)
    h = align_multiple(height, 16, 256, 1280)
    aligned_length = align_frame_grid(length, 4, 1, minimum=5, maximum=161)

    model_loader = (
        _node("UnetLoaderGGUF", unet_name=unet_name)
        if loader == "gguf"
        else _node("UNETLoader", unet_name=unet_name, weight_dtype="default")
    )

    graph: dict[str, Any] = {
        "1": model_loader,
        "2": _node("ModelSamplingSD3", model=["1", 0], shift=shift),
        "3": _node("CLIPLoader", clip_name=clip_name, type="wan", device=clip_device),
        "4": _node("VAELoader", vae_name=vae_name),
        "5": _node("CLIPTextEncode", clip=["3", 0], text=prompt.strip()),
        "6": _node("CLIPTextEncode", clip=["3", 0], text=negative),
    }

    if reference is not None:
        _validate_reference_filename(reference)
        graph["15"] = _node("LoadImage", image=reference)
        graph["7"] = _node(
            "WanImageToVideo",
            positive=["5", 0],
            negative=["6", 0],
            vae=["4", 0],
            width=w,
            height=h,
            length=aligned_length,
            batch_size=1,
            start_image=["15", 0],
        )
        pos_ref, neg_ref, lat_ref = ["7", 0], ["7", 1], ["7", 2]
    else:
        graph["7"] = _node("EmptyHunyuanLatentVideo", width=w, height=h, length=aligned_length, batch_size=1)
        pos_ref, neg_ref, lat_ref = ["5", 0], ["6", 0], ["7", 0]

    graph["8"] = _node(
        "KSampler",
        model=["2", 0],
        positive=pos_ref,
        negative=neg_ref,
        latent_image=lat_ref,
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler,
        scheduler=scheduler,
        denoise=1.0,
    )
    graph["9"] = (
        _node("VAEDecodeTiled", samples=["8", 0], vae=["4", 0], tile_size=256, overlap=64, temporal_size=32, temporal_overlap=8)
        if tiled_vae
        else _node("VAEDecode", samples=["8", 0], vae=["4", 0])
    )
    graph["13"] = _node("CreateVideo", images=["9", 0], fps=fps)
    graph["14"] = _node("SaveVideo", video=["13", 0], filename_prefix=filename_prefix, format="mp4", codec="auto")
    return graph


def ltxv_video_graph(
    prompt: str,
    seed: int,
    *,
    negative: str = "low quality, worst quality, deformed, jittery",
    reference: str | None = None,
    width: int = 512,
    height: int = 320,
    length: int = 25,
    steps: int = 8,
    cfg: float = 1.0,
    sampler: str = "euler",
    fps: int = 24,
    checkpoint: str = "ltxv-2b-0.9.8-distilled-fp8.safetensors",
    clip_name: str = "t5xxl_fp8_e4m3fn_scaled.safetensors",
    clip_device: str = "cpu",
    tiled_vae: bool = True,
    filename_prefix: str = "community-ltxv",
) -> dict[str, Any]:
    """Fast native ComfyUI LTX-Video 2B workflow (T2V or I2V, 8-step distilled, fits 6-8 GB GPUs)."""
    if not prompt.strip() or not 0 <= seed < 2**64:
        raise ValueError("Invalid video prompt or seed.")
    if clip_device not in {"default", "cpu"}:
        raise ValueError("clip_device must be 'default' or 'cpu'.")
    if sampler not in SAFE_SAMPLERS:
        raise ValueError("Unsupported video sampler.")
    if not 1 <= steps <= 80:
        raise ValueError("Video steps must be between 1 and 80.")

    _validate_weight_name(checkpoint, (".safetensors",), "LTX-Video checkpoint")
    _validate_weight_name(clip_name, (".safetensors", ".gguf"), "T5 text encoder")

    w = align_multiple(width, 32, 256, 1280)
    h = align_multiple(height, 32, 256, 1280)
    aligned_length = align_frame_grid(length, 8, 1, minimum=9, maximum=257)

    graph: dict[str, Any] = {
        "1": _node("CheckpointLoaderSimple", ckpt_name=checkpoint),
        "2": _node("CLIPLoader", clip_name=clip_name, type="ltxv", device=clip_device),
        "3": _node("CLIPTextEncode", clip=["2", 0], text=prompt.strip()),
        "4": _node("CLIPTextEncode", clip=["2", 0], text=negative),
        "5": _node("LTXVConditioning", positive=["3", 0], negative=["4", 0], frame_rate=float(fps)),
    }

    if reference is not None:
        _validate_reference_filename(reference)
        graph["15"] = _node("LoadImage", image=reference)
        graph["6"] = _node(
            "LTXVImgToVideo",
            positive=["5", 0],
            negative=["5", 1],
            vae=["1", 2],
            image=["15", 0],
            width=w,
            height=h,
            length=aligned_length,
            batch_size=1,
            strength=0.9,
        )
        pos_ref, neg_ref, lat_ref = ["6", 0], ["6", 1], ["6", 2]
    else:
        graph["6"] = _node("EmptyLTXVLatentVideo", width=w, height=h, length=aligned_length, batch_size=1)
        pos_ref, neg_ref, lat_ref = ["5", 0], ["5", 1], ["6", 0]

    graph["7"] = _node("LTXVScheduler", steps=steps, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1)
    graph["8"] = _node("CFGGuider", model=["1", 0], positive=pos_ref, negative=neg_ref, cfg=cfg)
    graph["9"] = _node("KSamplerSelect", sampler_name=sampler)
    graph["10"] = _node("RandomNoise", noise_seed=seed)
    graph["11"] = _node(
        "SamplerCustomAdvanced",
        noise=["10", 0],
        guider=["8", 0],
        sampler=["9", 0],
        sigmas=["7", 0],
        latent_image=lat_ref,
    )
    graph["12"] = (
        _node("VAEDecodeTiled", samples=["11", 0], vae=["1", 2], tile_size=512, overlap=64, temporal_size=32, temporal_overlap=8)
        if tiled_vae
        else _node("VAEDecode", samples=["11", 0], vae=["1", 2])
    )
    graph["13"] = _node("CreateVideo", images=["12", 0], fps=fps)
    graph["14"] = _node("SaveVideo", video=["13", 0], filename_prefix=filename_prefix, format="mp4", codec="auto")
    return graph


def stitch_frames_video_graph(
    frame_filenames: list[str],
    fps: int = 8,
    filename_prefix: str = "community-sequence",
) -> dict[str, Any]:
    """Assemble uploaded ComfyUI images into an MP4 via native ImageBatch + CreateVideo + SaveVideo."""
    if len(frame_filenames) < 2:
        raise ValueError("Provide at least 2 frames to build a sequence video.")
    if not 1 <= fps <= 60:
        raise ValueError("FPS must be between 1 and 60.")
    graph: dict[str, Any] = {}
    prev_ref: list[Any] | None = None
    nid = 1
    for fname in frame_filenames:
        _validate_reference_filename(fname)
        load_id = str(nid)
        nid += 1
        graph[load_id] = _node("LoadImage", image=fname)
        if prev_ref is None:
            prev_ref = [load_id, 0]
        else:
            batch_id = str(nid)
            nid += 1
            graph[batch_id] = _node("ImageBatch", image1=prev_ref, image2=[load_id, 0])
            prev_ref = [batch_id, 0]
    graph["create_video"] = _node("CreateVideo", images=prev_ref, fps=float(fps))
    graph["14"] = _node("SaveVideo", video=["create_video", 0], filename_prefix=filename_prefix, format="mp4", codec="auto")
    return graph


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@contextmanager
def submission_lock():
    with tempfile.TemporaryDirectory(prefix="ia-local-community-owner-") as temporary:
        key = hashlib.sha256(endpoint("images").encode()).hexdigest()[:16]
        lock = Path(temporary).parent / f"ia-local-community-{key}.lock"
        for _ in range(2):
            try:
                with lock.open("x", encoding="utf-8") as handle:
                    handle.write(str(os.getpid()))
                break
            except FileExistsError:
                try:
                    raw_pid = lock.read_text(encoding="utf-8").strip()
                    owner_pid = int(raw_pid) if raw_pid.isdigit() else -1
                except OSError:
                    owner_pid = -1
                if owner_pid > 0 and _pid_alive(owner_pid):
                    raise ValueError(f"Another IA-Local-Community submission is active (PID {owner_pid}).")
                lock.unlink(missing_ok=True)
        else:
            raise ValueError("Could not acquire local submission lock.")
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)


def free_comfyui_memory(unload_models: bool = False) -> None:
    """Ask ComfyUI to release PyTorch cached allocations (and optionally unload cached weights)."""
    request("images", "/free", {"unload_models": bool(unload_models), "free_memory": True})


def interrupt_comfyui() -> None:
    """Ask loopback ComfyUI to interrupt the currently executing job."""
    request("images", "/interrupt", {})


def clear_comfyui_queue() -> None:
    """Clear pending items in the loopback ComfyUI queue."""
    request("images", "/queue", {"clear": True})


def comfyui_queue_summary() -> dict[str, int]:
    """Return counts of running and pending jobs in loopback ComfyUI."""
    queue = read_json("images", "/queue", timeout=5)
    return {
        "running": len(queue.get("queue_running") or []),
        "pending": len(queue.get("queue_pending") or []),
    }


def promote_output_to_input(filename: str, subfolder: str = "", folder_type: str = "output") -> str:
    """Copy a generated ComfyUI output image into its input directory for Img2Img or Video reuse."""
    blob = fetch_comfyui_file(filename, subfolder, folder_type)
    safe = f"promoted_{Path(filename).name}"
    return upload_image_to_comfyui(blob, filename=safe, overwrite=True)


def resolve_checkpoint(checkpoint: str, profile: hardware.HardwareProfile | None = None) -> str:
    """Resolve 'auto' to an installed ComfyUI .safetensors checkpoint matching the user's GPU."""
    if checkpoint != "auto":
        return checkpoint
    available = [c.replace("\\", "/") for c in list_comfyui_models().get("checkpoints", []) if c.lower().endswith(".safetensors")]
    if not available:
        raise ValueError(
            "No .safetensors checkpoints found in ComfyUI. Install one with: "
            "python modelpacks.py install sd15-base --store MODELS_DIR --accept-license"
        )
    prof = profile or hardware.build_profile()
    prefer_sdxl = prof.tier in {"vram_12gb", "vram_16gb_plus"}
    for candidate in available:
        low = candidate.casefold()
        if prefer_sdxl and ("xl" in low or "sdxl" in low):
            return candidate
        if not prefer_sdxl and ("1-5" in low or "1.5" in low or "sd15" in low):
            return candidate
    return available[0]


def upload_image_to_comfyui(
    source: Path | bytes,
    filename: str | None = None,
    *,
    overwrite: bool = True,
) -> str:
    """Upload a local image into ComfyUI's input directory via loopback POST /upload/image."""
    if isinstance(source, Path):
        if not source.is_file():
            raise ValueError(f"Image file not found: {source}")
        raw = source.read_bytes()
        name = filename or source.name
    else:
        raw = source
        name = filename or f"community_frame_{uuid.uuid4().hex[:8]}.png"
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    if not IMAGE_FILENAME_RE.fullmatch(safe_name):
        raise ValueError("Upload requires a .png, .jpg, or .webp image.")

    ext = Path(safe_name).suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}[ext]
    boundary = f"----CommunityBoundary{uuid.uuid4().hex}"
    body = b"".join([
        f"--{boundary}\r\n".encode("ascii"),
        f'Content-Disposition: form-data; name="image"; filename="{safe_name}"\r\n'.encode("utf-8"),
        f"Content-Type: {mime}\r\n\r\n".encode("ascii"),
        raw,
        b"\r\n",
        f"--{boundary}\r\n".encode("ascii"),
        b'Content-Disposition: form-data; name="type"\r\n\r\ninput\r\n',
        f"--{boundary}\r\n".encode("ascii"),
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\n{"true" if overwrite else "false"}\r\n'.encode("ascii"),
        f"--{boundary}--\r\n".encode("ascii"),
    ])
    req = Request(
        endpoint("images") + "/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=30) as response:
            reply = json.loads(response.read(1_000_000))
    except HTTPError as exc:
        raise ValueError(_format_http_error("images", "/upload/image", exc)) from exc
    return str(reply["name"])


def fetch_comfyui_file(filename: str, subfolder: str = "", folder_type: str = "output") -> bytes:
    """Download an output image/video from loopback ComfyUI /view."""
    if not filename or any(c in filename for c in "\\/:\x00") or ".." in filename:
        raise ValueError("Invalid ComfyUI output filename.")
    if ".." in subfolder or "\\" in subfolder:
        raise ValueError("Invalid ComfyUI subfolder.")
    if folder_type not in {"output", "input", "temp"}:
        raise ValueError("Invalid ComfyUI folder type.")
    query = urlencode({"filename": filename, "subfolder": subfolder, "type": folder_type})
    return request("images", f"/view?{query}", timeout=60, max_bytes=100_000_000)


def _extract_combo_options(info: dict[str, Any], field: str) -> list[str] | None:
    inp = info.get("input", {})
    for group in ("required", "optional"):
        spec = inp.get(group, {}).get(field)
        if isinstance(spec, list) and spec:
            first = spec[0]
            if isinstance(first, list):
                return [str(x) for x in first]
            if isinstance(first, str) and first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                opts = spec[1].get("options")
                if isinstance(opts, list):
                    return [str(x) for x in opts]
    return None


def list_comfyui_models() -> dict[str, list[str]]:
    """Query ComfyUI /object_info to list installed checkpoints, diffusion models, LoRAs, text encoders, and VAEs."""
    mapping = {
        "checkpoints": ("CheckpointLoaderSimple", "ckpt_name"),
        "diffusion_models": ("UNETLoader", "unet_name"),
        "gguf_models": ("UnetLoaderGGUF", "unet_name"),
        "loras": ("LoraLoader", "lora_name"),
        "controlnet": ("ControlNetLoader", "control_net_name"),
        "upscale_models": ("UpscaleModelLoader", "model_name"),
        "text_encoders": ("CLIPLoader", "clip_name"),
        "vae": ("VAELoader", "vae_name"),
    }
    catalog: dict[str, list[str]] = {}
    for bucket, (node_name, field) in mapping.items():
        try:
            info = read_json("images", f"/object_info/{node_name}", timeout=10)
            node_spec = info.get(node_name) if isinstance(info, dict) else None
            catalog[bucket] = _extract_combo_options(node_spec or {}, field) or []
        except (OSError, ValueError):
            catalog[bucket] = []
    return catalog


def preflight_comfyui_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Validate that required ComfyUI nodes and referenced weights exist before submitting."""
    missing_nodes: list[str] = []
    missing_models: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_classes: dict[str, dict[str, Any] | None] = {}

    weight_fields: dict[str, tuple[str, ...]] = {
        "CheckpointLoaderSimple": ("ckpt_name",),
        "UNETLoader": ("unet_name",),
        "UnetLoaderGGUF": ("unet_name",),
        "LoraLoader": ("lora_name",),
        "LoraLoaderModelOnly": ("lora_name",),
        "ControlNetLoader": ("control_net_name",),
        "UpscaleModelLoader": ("model_name",),
        "CLIPLoader": ("clip_name",),
        "DualCLIPLoader": ("clip_name1", "clip_name2"),
        "VAELoader": ("vae_name",),
        "LoadImage": ("image",),
        "LoadImageMask": ("image",),
    }

    for node_id, spec in graph.items():
        ctype = spec["class_type"]
        if ctype not in seen_classes:
            try:
                resp = read_json("images", f"/object_info/{ctype}", timeout=10)
                seen_classes[ctype] = resp.get(ctype) if isinstance(resp, dict) else None
            except (OSError, ValueError):
                seen_classes[ctype] = None
        node_info = seen_classes[ctype]
        if not node_info:
            if ctype not in missing_nodes:
                missing_nodes.append(ctype)
            continue

        for field in weight_fields.get(ctype, ()):
            if field in spec.get("inputs", {}):
                wanted = spec["inputs"][field]
                if isinstance(wanted, str):
                    options = _extract_combo_options(node_info, field)
                    if options is not None and wanted not in options:
                        normalized = {opt.replace("\\", "/") for opt in options}
                        if wanted.replace("\\", "/") not in normalized:
                            missing_models.append({
                                "node": node_id,
                                "class_type": ctype,
                                "field": field,
                                "requested": wanted,
                                "available_count": len(options),
                                "sample_available": options[:5],
                            })

        if ctype == "UnetLoaderGGUF":
            uname = str(spec.get("inputs", {}).get("unet_name", ""))
            if "minimax" in uname.casefold():
                warnings.append(
                    "Standard ComfyUI-GGUF may reject 'minimax' GGUF architecture. If loading fails, use a MiniMax-capable GGUF fork, switch to --loader unet with safetensors, or use --backend wan / ltxv."
                )

    has_wan_i2v = any(s["class_type"] == "WanImageToVideo" for s in graph.values())
    if has_wan_i2v:
        unet_val = str(graph.get("1", {}).get("inputs", {}).get("unet_name", "")).casefold()
        if "t2v" in unet_val and "i2v" not in unet_val:
            warnings.append(
                "WanImageToVideo with a reference image requires a Wan I2V diffusion model (e.g. wan2.1_i2v_*). Using a T2V-only weight with start_image may fail or ignore the reference."
            )

    return {
        "ok": not missing_nodes and not missing_models,
        "missing_nodes": missing_nodes,
        "missing_models": missing_models,
        "warnings": warnings,
    }


def _wait_for_idle_queue(timeout: int = 600, poll: float = 1.5) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        queue = read_json("images", "/queue")
        if not queue["queue_running"] and not queue["queue_pending"]:
            return queue
        if time.monotonic() >= deadline:
            raise ValueError("Timed out waiting for ComfyUI queue to become idle.")
        time.sleep(poll)


def _effective_gpu_free_bytes(stats: dict[str, Any]) -> tuple[int, bool]:
    """Return (effective_free_bytes, offload_configured)."""
    argv = [str(a).lower() for a in stats.get("system", {}).get("argv", [])]
    offload_configured = any(flag in argv for flag in OFFLOAD_ARGV_FLAGS)
    devices = stats.get("devices", [])
    best_free = 0
    for item in devices:
        if item.get("type") == "cpu":
            continue
        vram_free = int(item.get("vram_free", 0) or 0)
        torch_free = int(item.get("torch_vram_free", 0) or 0)
        vram_total = int(item.get("vram_total", 0) or 0)
        effective = vram_free + torch_free
        if vram_total > 0:
            effective = min(vram_total, effective)
        best_free = max(best_free, effective)
    return best_free, offload_configured


def submit(
    graph: dict[str, Any],
    minimum_free_mib: int,
    allow_low_memory: bool = False,
    *,
    wait_queue: bool = False,
    free_vram_before: bool = False,
    unload_models_before: bool = False,
    relay_vram: bool = False,
    client_id: str | None = None,
    queue_timeout: int = 600,
) -> str:
    with submission_lock():
        if wait_queue:
            queue = _wait_for_idle_queue(timeout=queue_timeout)
        else:
            queue = read_json("images", "/queue")
            if queue["queue_running"] or queue["queue_pending"]:
                raise ValueError("ComfyUI is busy. Run one generation at a time (or pass --wait-queue).")

        if relay_vram:
            llm_client.unload_ollama_models()

        if free_vram_before or unload_models_before:
            try:
                free_comfyui_memory(unload_models=unload_models_before)
                time.sleep(0.25)
            except (OSError, ValueError):
                pass

        stats = read_json("images", "/system_stats")
        gpu_free, offload_configured = _effective_gpu_free_bytes(stats)
        required_bytes = minimum_free_mib * 1024**2
        if gpu_free < required_bytes and not allow_low_memory and not offload_configured:
            free_mib = gpu_free // 1024**2
            raise ValueError(
                f"VRAM below the preflight target ({free_mib} MiB free < {minimum_free_mib} MiB target). "
                "Try --relay-vram, --free-vram, --tiled-vae, ComfyUI --lowvram, or --allow-low-memory. See docs/HARDWARE-GUIDE.md."
            )
        payload: dict[str, Any] = {"prompt": graph}
        if client_id:
            payload["client_id"] = client_id
        return read_json("images", "/prompt", payload)["prompt_id"]


def wait_for_job(
    prompt_id: str,
    timeout: int = 1800,
    poll_interval: float = 1.5,
    *,
    client_id: str | None = None,
    step_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Wait via optional ComfyUI WebSocket step stream + /history/{prompt_id} and extract outputs or exact error."""
    if not re.fullmatch(r"[a-zA-Z0-9-]+", prompt_id):
        raise ValueError("Invalid ComfyUI job ID.")
    started = time.monotonic()

    if client_id and step_cb is not None:
        try:
            comfy_ws.watch_prompt_ws(endpoint("images"), client_id, prompt_id, progress_cb=step_cb, timeout=timeout)
        except (OSError, EOFError, ValueError):
            # Fall back transparently to /history polling when WebSocket is unavailable
            pass

    while time.monotonic() - started < timeout:
        history = read_json("images", f"/history/{prompt_id}").get(prompt_id)
        if history is not None:
            status = history.get("status") or {}
            status_str = status.get("status_str", "unknown")
            error_detail = None
            for msg in status.get("messages") or []:
                if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error" and isinstance(msg[1], dict):
                    info = msg[1]
                    error_detail = (
                        f"ComfyUI execution error in node {info.get('node_id')} ({info.get('node_type')}): "
                        f"{info.get('exception_type')}: {info.get('exception_message')}"
                    )
                    break
            files: list[dict[str, str]] = []
            for node_id, out in (history.get("outputs") or {}).items():
                if not isinstance(out, dict):
                    continue
                for media_key in ("images", "gifs", "videos"):
                    for item in out.get(media_key) or []:
                        if isinstance(item, dict) and item.get("filename"):
                            files.append({
                                "node_id": str(node_id),
                                "kind": media_key,
                                "filename": str(item["filename"]),
                                "subfolder": str(item.get("subfolder") or ""),
                                "type": str(item.get("type") or "output"),
                            })
            return {
                "prompt_id": prompt_id,
                "status": status_str,
                "success": status_str == "success" and bool(files),
                "seconds": round(time.monotonic() - started, 3),
                "files": files,
                "error": error_detail,
                "raw_outputs": history.get("outputs") or {},
            }
        time.sleep(poll_interval)
    raise ValueError("Timed out waiting for ComfyUI. Check its queue before retrying.")


def generate_images(
    checkpoint: str,
    prompts: list[str],
    *,
    count: int = 1,
    seed: int = 42,
    seed_step: int = 1,
    width: int = 512,
    height: int = 512,
    negative: str = "",
    steps: int = 20,
    cfg: float = 6.0,
    sampler: str = "euler",
    scheduler: str = "normal",
    batch_size: int = 1,
    tiled_vae: bool = False,
    init_image: str | None = None,
    denoise: float = 0.55,
    chain: bool = False,
    anchor_image: str | None = None,
    anchor_first: bool = False,
    anchor_interval: int = 3,
    loras: list[dict[str, Any] | str] | None = None,
    controlnet: str | None = None,
    control_image: str | None = None,
    control_strength: float = 0.8,
    control_start: float = 0.0,
    control_end: float = 1.0,
    mask_image: str | None = None,
    mask_channel: str = "red",
    grow_mask_by: int = 6,
    allow_low_memory: bool = False,
    free_vram_between: bool = True,
    relay_vram: bool = False,
    wait_queue: bool = True,
    wait_result: bool = True,
    save_dir: Path | None = None,
    filename_prefix: str = "community",
    run_preflight: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    step_cb: Callable[[dict[str, Any]], None] | None = None,
    history: history_store.HistoryStore | None = None,
) -> list[dict[str, Any]]:
    """Run single, continuous batch, or anchored chained img2img generation cleanly without VRAM/queue traps."""
    if not prompts or not any(p.strip() for p in prompts):
        raise ValueError("Provide at least one non-empty prompt.")
    if not 1 <= count <= 100:
        raise ValueError("Image count must be between 1 and 100.")
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    pixels = width * height
    min_vram = 2500 if pixels <= 512 * 512 else (3800 if pixels <= 768 * 768 else 5000)
    if tiled_vae:
        min_vram = max(1800, int(min_vram * 0.75))

    results: list[dict[str, Any]] = []
    current_init = init_image
    active_anchor = anchor_image
    interval = max(2, int(anchor_interval))

    for idx in range(count):
        prompt_text = prompts[idx] if idx < len(prompts) else prompts[-1]
        frame_seed = (seed + idx * seed_step) % (2**64)
        # Re-anchor periodically in long chains to prevent identity/style drift
        if chain and idx > 0 and active_anchor and (idx % interval == 0):
            frame_init = active_anchor
            source_tag = "anchor"
        else:
            frame_init = current_init
            source_tag = init_image if idx == 0 else ("previous" if chain else None)

        use_denoise = denoise if frame_init is not None else 1.0
        graph = image_graph(
            checkpoint,
            prompt_text,
            frame_seed,
            size=width if width == height and width in (512, 768, 1024) else 512,
            width=width,
            height=height,
            negative=negative,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            scheduler=scheduler,
            batch_size=1 if chain else batch_size,
            tiled_vae=tiled_vae,
            init_image=frame_init,
            denoise=use_denoise,
            loras=loras,
            controlnet=controlnet,
            control_image=control_image,
            control_strength=control_strength,
            control_start=control_start,
            control_end=control_end,
            mask_image=mask_image if idx == 0 else None,
            mask_channel=mask_channel,
            grow_mask_by=grow_mask_by,
            filename_prefix=f"{filename_prefix}_{idx + 1:03d}" if count > 1 else filename_prefix,
        )
        if run_preflight and idx == 0:
            check = preflight_comfyui_graph(graph)
            if not check["ok"]:
                raise ValueError(f"ComfyUI preflight failed: {json.dumps(check, ensure_ascii=False)}")

        cid = f"community-{uuid.uuid4().hex[:10]}" if step_cb is not None else None
        submit_kwargs: dict[str, Any] = {
            "wait_queue": wait_queue or count > 1,
            "free_vram_before": free_vram_between and (idx > 0 or count > 1),
        }
        if relay_vram and idx == 0:
            submit_kwargs["relay_vram"] = True
        if cid:
            submit_kwargs["client_id"] = cid

        job_id = submit(graph, min_vram, allow_low_memory, **submit_kwargs)
        if not wait_result and count == 1 and not chain and save_dir is None:
            entry = {"index": idx + 1, "prompt_id": job_id, "seed": frame_seed, "status": "queued", "files": []}
            results.append(entry)
            if progress_cb:
                progress_cb(entry)
            return results

        wait_kwargs: dict[str, Any] = {}
        if cid and step_cb is not None:
            wait_kwargs["client_id"] = cid
            wait_kwargs["step_cb"] = step_cb
        done = wait_for_job(job_id, **wait_kwargs)
        if done["error"]:
            raise ValueError(done["error"])
        if not done["success"]:
            raise ValueError(f"Frame {idx + 1}/{count} failed in ComfyUI (status={done['status']}).")

        saved_local: list[str] = []
        last_output_bytes: bytes | None = None
        last_output_name: str | None = None
        need_blob = save_dir is not None or (chain and idx + 1 < count)
        for file_info in done["files"]:
            if need_blob and (save_dir is not None or last_output_bytes is None):
                blob = fetch_comfyui_file(file_info["filename"], file_info["subfolder"], file_info["type"])
                if last_output_bytes is None:
                    last_output_bytes = blob
                    last_output_name = file_info["filename"]
                if save_dir is not None:
                    dest = save_dir / f"frame_{idx + 1:03d}_{Path(file_info['filename']).name}"
                    dest.write_bytes(blob)
                    saved_local.append(str(dest))

        if chain and idx + 1 < count:
            if last_output_bytes is None:
                raise ValueError("Cannot continue img2img chain: previous frame returned no image.")
            uploaded_name = upload_image_to_comfyui(
                last_output_bytes,
                filename=f"chain_{idx + 1:03d}_{Path(last_output_name or 'frame.png').name}",
                overwrite=True,
            )
            current_init = uploaded_name
            if idx == 0 and anchor_first and not active_anchor:
                active_anchor = uploaded_name

        entry = {
            "index": idx + 1,
            "total": count,
            "prompt_id": job_id,
            "seed": frame_seed,
            "prompt": prompt_text,
            "seconds": done["seconds"],
            "files": done["files"],
            "saved_local": saved_local,
            "chained_from": source_tag,
        }
        results.append(entry)
        if history is not None:
            try:
                history.record(
                    "image",
                    prompt_text,
                    negative=negative,
                    model=checkpoint,
                    backend="comfyui-chain" if chain else "comfyui",
                    seed=frame_seed,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=cfg,
                    seconds=done["seconds"],
                    files=done["files"],
                    params={"sampler": sampler, "scheduler": scheduler, "denoise": use_denoise, "loras": loras or [], "tiled_vae": tiled_vae},
                )
            except Exception:
                pass
        if progress_cb:
            progress_cb(entry)
    return results


def run_upscale(
    image: Path | str,
    *,
    upscale_model: str | None = None,
    scale_by: float = 2.0,
    post_scale: float = 1.0,
    method: str = "lanczos",
    output_path: Path | None = None,
    preflight_only: bool = False,
    relay_vram: bool = False,
    allow_low_memory: bool = False,
    history: history_store.HistoryStore | None = None,
) -> dict[str, Any]:
    """Upscale an image locally via ComfyUI UpscaleModelLoader or ImageScaleBy."""
    if isinstance(image, Path) or (isinstance(image, str) and Path(image).is_file()):
        comfy_name = upload_image_to_comfyui(Path(image))
    else:
        comfy_name = str(image)
    graph = upscale_graph(
        comfy_name,
        upscale_model=upscale_model,
        scale_by=scale_by,
        post_scale=post_scale,
        method=method,
    )
    if preflight_only:
        return preflight_comfyui_graph(graph)
    jid = submit(graph, 1500 if upscale_model else 0, allow_low_memory, wait_queue=True, free_vram_before=True, relay_vram=relay_vram)
    done = wait_for_job(jid)
    if done["error"] or not done["success"]:
        raise ValueError(done["error"] or f"Upscale failed (status={done['status']}).")
    saved = None
    if output_path is not None and done["files"]:
        target = output_path.expanduser().resolve()
        if target.exists():
            raise FileExistsError(f"Output file already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        finfo = done["files"][0]
        blob = fetch_comfyui_file(finfo["filename"], finfo.get("subfolder", ""), finfo.get("type", "output"))
        target.write_bytes(blob)
        saved = str(target)
    if history is not None:
        try:
            history.record(
                "upscale",
                f"Upscale {comfy_name}",
                model=upscale_model or f"ImageScaleBy:{method}",
                backend="comfyui-upscale",
                seconds=done["seconds"],
                files=done["files"],
                params={"scale_by": scale_by, "post_scale": post_scale, "method": method},
            )
        except Exception:
            pass
    return {
        "prompt_id": jid,
        "input_image": comfy_name,
        "upscale_model": upscale_model,
        "scale_by": scale_by,
        "seconds": done["seconds"],
        "files": done["files"],
        "saved_local": saved,
    }


def coding_config(model: str) -> dict[str, Any]:
    return {
        "model": f"community/{model}",
        "provider": {"community": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Local Ollama",
            "options": {"baseURL": endpoint("ollama") + "/v1"},
            "models": {model: {"name": model}},
        }},
        "permission": {"*": "ask", "external_directory": "deny"},
        "share": "disabled",
    }


def coding(project: Path, model: str) -> int:
    if not project.is_dir():
        raise ValueError("Project must be an existing directory.")
    if not MODEL_LABEL.fullmatch(model):
        raise ValueError("Provide an installed Ollama model tag.")
    installed = read_json("ollama", "/api/tags")["models"]
    if model not in {item["name"] for item in installed}:
        raise ValueError("That model is unavailable locally. Install it first with: python community.py models ollama-pull " + model)
    executable = shutil.which("opencode.exe" if os.name == "nt" else "opencode")
    if not executable:
        raise ValueError("Install the native OpenCode executable on PATH.")
    env = os.environ.copy()
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(coding_config(model))
    return subprocess.call([executable], cwd=project.resolve(), env=env)


def measure(prompt_id: str, started: float, seed: int, meta: dict[str, Any] | None = None) -> int:
    done = wait_for_job(prompt_id, timeout=1800)
    passed = bool(done["success"] and done["raw_outputs"].get("14"))
    payload = {
        "pack": "minimax-h3-singularity-v2-q3",
        "seed": seed,
        "width": 320,
        "height": 192,
        "frames": 22,
        "steps": 2,
        "seconds": round(time.monotonic() - started, 3),
        "success": passed,
        "files": done["files"],
    }
    if meta:
        payload.update(meta)
    if done["error"]:
        payload["error"] = done["error"]
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if passed else 1


def merge_pdf(output: Path, inputs: list[Path]) -> None:
    from pypdf import PdfWriter

    writer = PdfWriter()
    for source in inputs:
        if not source.is_file() or source.suffix.lower() != ".pdf":
            raise ValueError("Each source must be an existing PDF.")
        writer.append(source)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "merged.pdf"
        writer.write(staged)
        if os.name == "nt":
            staged.rename(output)
        else:
            os.link(staged, output)


def service_statuses() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for service, (_, _, path) in ENDPOINTS.items():
        url = endpoint(service)
        try:
            request(service, path, timeout=3)
            result[service] = {"url": url, "reachable": True}
        except (OSError, ValueError):
            result[service] = {"url": url, "reachable": False}
    return result


def build_doctor_report() -> dict[str, Any]:
    """Build a complete machine-readable diagnostics and readiness report for v1.0."""
    profile = hardware.build_profile()
    executables = {
        name: bool(shutil.which(name))
        for name in ("opencode", "ollama", "ffmpeg", "piper", "espeak-ng")
    }
    optional_packages = {
        "pypdf": importlib.util.find_spec("pypdf") is not None,
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
    }
    services = service_statuses()
    models_dir = str(config_store.get_setting("models_dir", env_var="IA_COMFYUI_MODELS", default="") or "")
    disk = model_registry.check_disk_space(models_dir or None, needed_bytes=0)

    score = 20  # Python 3.11+ core ready
    if profile.primary_gpu is not None:
        score += 20
    if services["ollama"]["reachable"] or services["openai-llm"]["reachable"]:
        score += 25
    if services["images"]["reachable"]:
        score += 25
    if executables["ffmpeg"] or optional_packages["pypdf"]:
        score += 10

    next_steps: list[str] = []
    if not services["ollama"]["reachable"] and not services["openai-llm"]["reachable"]:
        next_steps.append("Start Ollama (or a loopback OpenAI-compatible server on IA_OPENAI_URL) and pull a model: python community.py models ollama-pull qwen3:4b")
    if not services["images"]["reachable"]:
        next_steps.append("Start ComfyUI with optimized GPU flags: python main.py " + " ".join(profile.comfyui_args))
    if not disk["fits_disk"]:
        next_steps.append(f"Low free disk space on {disk['probe_path']} ({disk['free_gib']} GiB free).")
    next_steps.append("Open the local Web Studio: python community.py ui --open")

    return {
        "version": VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": {
            "tier": profile.tier,
            "gpu": profile.primary_gpu.name if profile.primary_gpu else "CPU-only",
            "vendor": profile.primary_gpu.vendor if profile.primary_gpu else "cpu",
            "vram_mib": profile.primary_gpu.vram_total_mib if profile.primary_gpu else 0,
            "ram_gib": round(profile.ram_total_mib / 1024, 1),
            "comfyui_args": list(profile.comfyui_args),
        },
        "executables": executables,
        "optional_packages": optional_packages,
        "services": services,
        "cloud_providers": cloud_client.list_providers(),
        "disk": disk,
        "config_path": str(config_store.default_config_path()),
        "history_db": str(history_store.default_history_db()),
        "readiness_score": min(100, score),
        "next_steps": next_steps,
    }


def run_setup_wizard() -> int:
    print(f"=== IA-Local-Community v{VERSION} — Diagnóstico e Guia Rápido / Setup Check ===\n")
    profile = hardware.build_profile()
    print(hardware.format_report(profile))
    print("\n--- Ferramentas e Serviços Locais / Local Tools & Services ---")
    for executable in ("ollama", "opencode", "ffmpeg", "piper"):
        print(f"  {executable:12}: {'OK' if shutil.which(executable) else 'ausente / optional'}")
    statuses = service_statuses()
    for service, info in statuses.items():
        state = "ONLINE" if info["reachable"] else "offline"
        print(f"  {service:16}: {state:7} ({info['url']})")

    print("\n--- Próximos Passos Recomendados / Recommended Next Steps ---")
    if not statuses["ollama"]["reachable"]:
        print("  1. Instale/inicie o Ollama (https://ollama.com) e baixe um modelo adequado à sua GPU:")
        fitting = [m["tag"] for m in model_registry.catalog_for_hardware(profile) if m["fit"] == "fits_gpu"]
        rec = fitting[-1] if fitting else "qwen3:1.7b"
        print(f"     python community.py models ollama-pull {rec}")
    else:
        print("  1. Ollama online! Liste ou baixe modelos:")
        print("     python community.py models ollama-catalog")
    if not statuses["images"]["reachable"]:
        print("  2. Inicie o ComfyUI com flags otimizadas para sua GPU:")
        print("     python main.py " + " ".join(profile.comfyui_args))
    else:
        print("  2. ComfyUI online! Gere imagens ou séries contínuas:")
        print("     python community.py image --checkpoint auto --auto-gpu --prompt \"Sua cena\" --count 4 --chain --relay-vram --wait")
    print("  3. Abra a interface gráfica Web Studio (100% local em 127.0.0.1):")
    print("     python community.py ui --open")
    print("  4. Leia a documentação completa: docs/GUIA-COMPLETO.md (PT-BR) ou docs/USER-GUIDE.md (EN)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IA-Local-Community")
    parser.add_argument("--version", action="version", version=f"IA-Local-Community {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    doc_cmd = sub.add_parser("doctor", help="Check optional executables, GPU profile, disk space, and loopback services.")
    doc_cmd.add_argument("--json", action="store_true", help="Emit structured JSON diagnostic report.")
    sub.add_parser("setup", help="Run guided setup check with GPU flags and next steps.")

    cfg_cmd = sub.add_parser("config", help="Manage persistent external user settings (loopback URLs, defaults, language).")
    cfg_sub = cfg_cmd.add_subparsers(dest="cfg_action", required=True)
    cfg_sub.add_parser("show", help="Show active settings merged with defaults.")
    cfg_sub.add_parser("path", help="Print the external config.json path.")
    cfg_set = cfg_sub.add_parser("set", help="Persist one configuration key=value outside the repo.")
    cfg_set.add_argument("key")
    cfg_set.add_argument("value")
    cfg_unset = cfg_sub.add_parser("unset", help="Reset a single key back to its default.")
    cfg_unset.add_argument("key")
    cfg_sub.add_parser("reset", help="Remove saved overrides and restore defaults.")
    cfg_exp = cfg_sub.add_parser("export", help="Export active configuration to a new external JSON file.")
    cfg_exp.add_argument("output", type=Path)
    cfg_imp = cfg_sub.add_parser("import", help="Import and validate configuration from a JSON file.")
    cfg_imp.add_argument("source", type=Path)

    pre_cmd = sub.add_parser("presets", help="List curated style and quality presets for image generation.")
    pre_cmd.add_argument("--json", action="store_true")

    hw = sub.add_parser("hardware", help="Inspect GPU/VRAM/RAM and recommend multi-vendor optimization flags.")
    hw.add_argument("--json", action="store_true")
    hw.add_argument("--gpu-index", type=int, default=0, help="Select GPU index on multi-GPU systems.")

    ui = sub.add_parser("ui", help="Start the local loopback Web Studio (zero external dependencies).")
    ui.add_argument("--port", type=int, default=None)
    ui.add_argument("--open", action="store_true", help="Open the local Web Studio in your default browser.")

    sub.add_parser("gui", help="Launch the lightweight desktop Tk helper window.")

    link = sub.add_parser("url", help="Show the URL of a separately installed service.")
    link.add_argument("service", choices=ENDPOINTS)

    models_cmd = sub.add_parser("models", help="Search and download models via Hugging Face Hub API and Ollama API.")
    models_cmd.add_argument("args", nargs=argparse.REMAINDER)

    chat_cmd = sub.add_parser("chat", help="Chat with a local loopback LLM or opt-in BYOK cloud provider.")
    chat_cmd.add_argument("prompt")
    chat_cmd.add_argument("--model")
    chat_cmd.add_argument("--backend", choices=["auto", "ollama", "openai"], default="auto")
    chat_cmd.add_argument("--system", default="")
    chat_cmd.add_argument("--temperature", type=float, default=0.7)
    chat_cmd.add_argument("--stream", action="store_true", help="Stream tokens live to stdout.")
    chat_cmd.add_argument("--relay-vram", action="store_true", help="Free ComfyUI VRAM before LLM inference.")
    chat_cmd.add_argument("--cloud-provider", choices=sorted(cloud_client.CLOUD_PROVIDERS), help="Optional opt-in BYOK cloud provider.")
    chat_cmd.add_argument("--routing-mode", choices=["local-only", "local-first", "cloud"], help="Override hybrid routing mode.")
    chat_cmd.add_argument("--allow-cloud", action="store_true", help="Explicit opt-in to send requests to a BYOK cloud API.")
    chat_cmd.add_argument("--json", action="store_true")

    enh_cmd = sub.add_parser("enhance-prompt", help="Expand a short idea into an optimized English image/video prompt.")
    enh_cmd.add_argument("idea")
    enh_cmd.add_argument("--mode", choices=["image", "video"], default="image")
    enh_cmd.add_argument("--style", default="cinematic")
    enh_cmd.add_argument("--model")
    enh_cmd.add_argument("--backend", choices=["auto", "ollama", "openai"], default="auto")
    enh_cmd.add_argument("--relay-vram", action="store_true")
    enh_cmd.add_argument("--cloud-provider", choices=sorted(cloud_client.CLOUD_PROVIDERS))
    enh_cmd.add_argument("--allow-cloud", action="store_true")

    vis_cmd = sub.add_parser("vision", help="Analyze an image: reverse-prompt, scene description, or OCR (local or opt-in cloud).")
    vis_cmd.add_argument("image", type=Path, help="Path to local image (.png/.jpg/.webp).")
    vis_cmd.add_argument("--task", choices=["reverse-prompt", "describe", "ocr"], default="reverse-prompt")
    vis_cmd.add_argument("--prompt", help="Optional custom instruction for vision analysis.")
    vis_cmd.add_argument("--model", help="Vision model (e.g. qwen2.5vl, llama3.2-vision, gemini-2.5-flash).")
    vis_cmd.add_argument("--backend", choices=["auto", "ollama", "openai"], default="auto")
    vis_cmd.add_argument("--cloud-provider", choices=sorted(cloud_client.CLOUD_PROVIDERS))
    vis_cmd.add_argument("--allow-cloud", action="store_true")
    vis_cmd.add_argument("--relay-vram", action="store_true")
    vis_cmd.add_argument("--json", action="store_true")

    cld_cmd = sub.add_parser("cloud", help="Inspect opt-in BYOK cloud providers, token/cost telemetry, or run cloud image generation.")
    cld_sub = cld_cmd.add_subparsers(dest="cloud_action", required=True)
    cld_sub.add_parser("providers", help="List supported BYOK cloud providers and env-var status (keys are never printed).")
    cld_sub.add_parser("usage", help="Show local SQLite summary of estimated cloud API tokens and USD spend.")
    cld_img = cld_sub.add_parser("image", help="Generate an image via opt-in Hugging Face Inference or OpenAI Images API.")
    cld_img.add_argument("--prompt", required=True)
    cld_img.add_argument("--negative", default="")
    cld_img.add_argument("--provider", choices=["huggingface", "openai"], default="huggingface")
    cld_img.add_argument("--model")
    cld_img.add_argument("--width", type=int, default=1024)
    cld_img.add_argument("--height", type=int, default=1024)
    cld_img.add_argument("--out", type=Path, required=True, help="New local output image path.")
    cld_img.add_argument("--allow-cloud", action="store_true", help="Required explicit opt-in for cloud API call.")

    bench_cmd = sub.add_parser("benchmark", help="Run an anonymous multi-GPU LLM/image benchmark and emit Markdown for docs/VALIDATION.md.")
    bench_cmd.add_argument("--mode", choices=["all", "llm", "image"], default="all")
    bench_cmd.add_argument("--llm-model")
    bench_cmd.add_argument("--llm-backend", choices=["auto", "ollama", "openai"], default="auto")
    bench_cmd.add_argument("--checkpoint", default="auto")
    bench_cmd.add_argument("--size", type=int, choices=[512, 768, 1024], default=512)
    bench_cmd.add_argument("--steps", type=int, default=20)
    bench_cmd.add_argument("--dry-run", action="store_true", help="Inspect hardware and print planned benchmark without running models.")
    bench_cmd.add_argument("--save-report", type=Path, help="Save anonymous Markdown report to a new external file.")
    bench_cmd.add_argument("--json", action="store_true")

    code = sub.add_parser("code", help="Start OpenCode in the selected project.")
    code.add_argument("project", type=Path)
    code.add_argument("--model", required=True)

    image = sub.add_parser("image", help="Generate single, continuous batch, ControlNet, inpainted, or chained ComfyUI images.")
    image.add_argument("--checkpoint", default="auto", help="Installed .safetensors filename in ComfyUI (or 'auto').")
    image.add_argument("--prompt", help="Primary image prompt.")
    image.add_argument("--prompts-file", type=Path, help="Optional UTF-8 text file with one prompt per line for continuous generation.")
    image.add_argument("--negative", default="", help="Optional negative prompt.")
    image.add_argument("--preset", choices=sorted(presets.STYLE_PRESETS), help="Curated creative style preset.")
    image.add_argument("--quality", choices=sorted(presets.QUALITY_PRESETS), help="Speed/quality preset (fast-draft, balanced, high-detail).")
    image.add_argument("--seed", type=int, default=42)
    image.add_argument("--seed-step", type=int, default=1, help="Seed increment between continuous images.")
    image.add_argument("--size", type=int, choices=[512, 768, 1024], default=512)
    image.add_argument("--width", type=int, help="Custom width (multiple of 8, 256-2048).")
    image.add_argument("--height", type=int, help="Custom height (multiple of 8, 256-2048).")
    image.add_argument("--steps", type=int, default=None)
    image.add_argument("--cfg", type=float, default=None)
    image.add_argument("--sampler", default=None, choices=sorted(SAFE_SAMPLERS))
    image.add_argument("--scheduler", default=None, choices=sorted(SAFE_SCHEDULERS))
    image.add_argument("--batch-size", type=int, default=1)
    image.add_argument("--lora", action="append", default=[], help="LoRA spec name.safetensors[:strength[:clip_strength]] (repeatable).")
    image.add_argument("--controlnet", help="Installed ControlNet .safetensors filename in ComfyUI.")
    image.add_argument("--control-image", help="ComfyUI input image filename guiding ControlNet.")
    image.add_argument("--upload-control", type=Path, help="Upload a local guide image to ComfyUI for ControlNet.")
    image.add_argument("--control-strength", type=float, default=0.8)
    image.add_argument("--mask-image", help="ComfyUI input mask filename for inpainting (requires --init-image/--upload-init).")
    image.add_argument("--upload-mask", type=Path, help="Upload a local mask image for inpainting.")
    image.add_argument("--mask-channel", choices=sorted(SAFE_MASK_CHANNELS), default="red")
    image.add_argument("--grow-mask-by", type=int, default=6)
    image.add_argument("--count", type=int, default=1, help="Generate N images continuously without queue/VRAM collisions.")
    image.add_argument("--chain", action="store_true", help="Img2Img continuity: feed each generated frame into the next frame.")
    image.add_argument("--init-image", help="Existing image filename in ComfyUI input directory for Img2Img.")
    image.add_argument("--upload-init", type=Path, help="Upload a local image file to ComfyUI as starting Img2Img frame.")
    image.add_argument("--anchor-image", help="Optional ComfyUI input image re-injected periodically during long chains.")
    image.add_argument("--anchor-first", action="store_true", help="Lock frame 1 as periodic identity anchor during --chain.")
    image.add_argument("--anchor-interval", type=int, default=3, help="Re-anchor every N frames during --chain.")
    image.add_argument("--denoise", type=float, default=0.55, help="Denoise strength for Img2Img / --chain (0.05-1.0).")
    image.add_argument("--tiled-vae", action="store_true", help="Use VAEDecodeTiled to prevent OOM on 4-8 GB GPUs.")
    image.add_argument("--free-vram", action="store_true", help="Clear ComfyUI PyTorch cache before/between runs.")
    image.add_argument("--relay-vram", action="store_true", help="Unload Ollama models from VRAM before ComfyUI starts.")
    image.add_argument("--auto-gpu", action="store_true", help="Apply detected GPU profile defaults.")
    image.add_argument("--wait", action="store_true", help="Wait for completion and print generated output metadata.")
    image.add_argument("--wait-queue", action="store_true", help="Wait if ComfyUI is busy instead of aborting.")
    image.add_argument("--save-dir", type=Path, help="Download generated images into this local directory.")
    image.add_argument("--make-video", action="store_true", help="Assemble continuous frames (--count >= 2) into an MP4 via ComfyUI.")
    image.add_argument("--fps", type=int, default=8, help="FPS when --make-video is enabled.")
    image.add_argument("--preflight", action="store_true", help="Validate ComfyUI nodes and weights before submitting.")
    image.add_argument("--allow-low-memory", action="store_true")

    up_cmd = sub.add_parser("upscale", help="Upscale an image via ComfyUI UpscaleModelLoader or Lanczos ImageScaleBy.")
    up_cmd.add_argument("image", help="Local image path or ComfyUI input filename.")
    up_cmd.add_argument("--model", help="Optional installed upscaler in ComfyUI upscale_models/ (.safetensors or .pth).")
    up_cmd.add_argument("--scale", type=float, default=2.0, help="Scale multiplier when no model is specified (0.25-8.0).")
    up_cmd.add_argument("--post-scale", type=float, default=1.0, help="Optional final resize factor after model upscale (0.25-4.0).")
    up_cmd.add_argument("--method", choices=sorted(SAFE_UPSCALE_METHODS), default="lanczos")
    up_cmd.add_argument("--out", type=Path, help="Save upscaled PNG to a new local path.")
    up_cmd.add_argument("--preflight-only", action="store_true")
    up_cmd.add_argument("--relay-vram", action="store_true")
    up_cmd.add_argument("--allow-low-memory", action="store_true")

    flux = sub.add_parser("flux-image", help="Generate images with Flux / SD3.5 GGUF or FP8 via DualCLIPLoader.")
    flux.add_argument("--unet", required=True, help="Flux/SD3.5 diffusion model (.safetensors or .gguf).")
    flux.add_argument("--prompt", required=True)
    flux.add_argument("--loader", choices=["unet", "gguf"], default="unet")
    flux.add_argument("--clip1", default="clip_l.safetensors")
    flux.add_argument("--clip2", default="t5xxl_fp8_e4m3fn_scaled.safetensors")
    flux.add_argument("--vae", default="ae.safetensors")
    flux.add_argument("--clip-type", choices=["flux", "sd3"], default="flux")
    flux.add_argument("--clip-device", choices=["default", "cpu"], default="cpu")
    flux.add_argument("--width", type=int, default=1024)
    flux.add_argument("--height", type=int, default=1024)
    flux.add_argument("--steps", type=int, default=20)
    flux.add_argument("--guidance", type=float, default=3.5)
    flux.add_argument("--seed", type=int, default=42)
    flux.add_argument("--sampler", default="euler", choices=sorted(SAFE_SAMPLERS))
    flux.add_argument("--scheduler", default="simple", choices=sorted(SAFE_SCHEDULERS))
    flux.add_argument("--lora", action="append", default=[])
    flux.add_argument("--tiled-vae", action="store_true", default=True)
    flux.add_argument("--no-tiled-vae", dest="tiled_vae", action="store_false")
    flux.add_argument("--relay-vram", action="store_true")
    flux.add_argument("--preflight-only", action="store_true")
    flux.add_argument("--allow-low-memory", action="store_true")
    flux.add_argument("--wait", action="store_true")

    wf = sub.add_parser("workflow", help="Inspect, preflight, or run any imported ComfyUI API-format JSON workflow.")
    wf.add_argument("file", type=Path, help="Path to a ComfyUI API-format .json workflow.")
    wf.add_argument("--inspect", action="store_true", help="Print editable parameters detected in the workflow.")
    wf.add_argument("--preflight-only", action="store_true", help="Validate required ComfyUI nodes and models.")
    wf.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE", help="Override an editable workflow input.")
    wf.add_argument("--relay-vram", action="store_true")
    wf.add_argument("--allow-low-memory", action="store_true")
    wf.add_argument("--wait", action="store_true")

    video = sub.add_parser("video", help="Generate local video with Wan 2.1, LTX-Video, MiniMax H3, or SD frame sequence.")
    video.add_argument("--backend", choices=["wan", "ltxv", "minimax-h3", "sequence"], default="wan")
    video.add_argument("--auto-gpu", action="store_true", help="Apply detected GPU profile defaults for video width/height/frames/clip-device.")
    video.add_argument("--prompt", required=True)
    video.add_argument("--negative", default="blurry, low quality, distorted, watermark")
    video.add_argument("--seed", type=int, default=42)
    video.add_argument("--width", type=int)
    video.add_argument("--height", type=int)
    video.add_argument("--frames", type=int)
    video.add_argument("--steps", type=int)
    video.add_argument("--cfg", type=float)
    video.add_argument("--fps", type=int)
    video.add_argument("--sampler", choices=sorted(SAFE_SAMPLERS))
    video.add_argument("--scheduler", choices=sorted(SAFE_SCHEDULERS))
    video.add_argument("--loader", choices=["unet", "gguf"])
    video.add_argument("--unet")
    video.add_argument("--checkpoint")
    video.add_argument("--clip")
    video.add_argument("--vae")
    video.add_argument("--clip-device", choices=["default", "cpu"], default="cpu")
    video.add_argument("--reference")
    video.add_argument("--upload-reference", type=Path)
    video.add_argument("--denoise", type=float, default=0.45)
    video.add_argument("--tiled-vae", action="store_true", default=True)
    video.add_argument("--no-tiled-vae", dest="tiled_vae", action="store_false")
    video.add_argument("--preflight-only", action="store_true")
    video.add_argument("--allow-experimental", action="store_true")
    video.add_argument("--allow-low-memory", action="store_true")
    video.add_argument("--wait-queue", action="store_true")
    video.add_argument("--free-vram", action="store_true")
    video.add_argument("--relay-vram", action="store_true", help="Unload Ollama VRAM before rendering video.")
    video.add_argument("--measure", action="store_true")

    video_smoke = sub.add_parser("video-smoke", help="Queue a tiny experimental MiniMax H3 audio/video diagnostic clip.")
    video_smoke.add_argument("--prompt", required=True)
    video_smoke.add_argument("--seed", type=int, default=42)
    video_smoke.add_argument("--reference")
    video_smoke.add_argument("--upload-reference", type=Path)
    video_smoke.add_argument("--loader", choices=["gguf", "unet"], default="gguf")
    video_smoke.add_argument("--unet", default="Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf")
    video_smoke.add_argument("--clip-device", choices=["default", "cpu"], default="default")
    video_smoke.add_argument("--tiled-vae", action="store_true")
    video_smoke.add_argument("--allow-experimental", action="store_true", required=True)
    video_smoke.add_argument("--allow-low-memory", action="store_true")
    video_smoke.add_argument("--measure", action="store_true")

    docs_qa = sub.add_parser("docs-qa", help="Ask grounded questions over local .txt/.md/.pdf files (BM25 or hybrid Ollama embeddings).")
    docs_qa.add_argument("question")
    docs_qa.add_argument("sources", nargs="+", type=Path)
    docs_qa.add_argument("--model")
    docs_qa.add_argument("--backend", choices=["auto", "ollama", "openai"], default="auto")
    docs_qa.add_argument("--top-k", type=int, default=4)
    docs_qa.add_argument("--hybrid-embeddings", action="store_true", help="Combine BM25 with local Ollama embeddings (e.g. nomic-embed-text).")
    docs_qa.add_argument("--embed-model", help="Local Ollama embedding model (default: nomic-embed-text).")
    docs_qa.add_argument("--cloud-provider", choices=sorted(cloud_client.CLOUD_PROVIDERS))
    docs_qa.add_argument("--allow-cloud", action="store_true")
    docs_qa.add_argument("--allow-cloud-docs", action="store_true", help="Explicit confirmation to send local document excerpts to cloud.")
    docs_qa.add_argument("--relay-vram", action="store_true")
    docs_qa.add_argument("--json", action="store_true")

    speak = sub.add_parser("speak", help="Advisory-free lightweight local narration (Piper ONNX, espeak-ng, or Windows SAPI).")
    speak.add_argument("text")
    speak.add_argument("--output", type=Path, required=True, help="New output .wav path.")
    speak.add_argument("--engine", choices=["auto", "piper", "espeak", "sapi"], default="auto")
    speak.add_argument("--voice-model", type=Path, help="Path to external .onnx voice file (required for Piper).")
    speak.add_argument("--language", default="pt-br")
    speak.add_argument("--speed", type=float, default=1.0)
    speak.add_argument("--mux-video", type=Path, help="Optional input MP4 to combine with generated WAV.")
    speak.add_argument("--mux-output", type=Path, help="New output MP4 path when --mux-video is set.")

    pipe = sub.add_parser("pipeline", help="Run saved JSON recipes or built-in local AI pipelines.")
    pipe_sub = pipe.add_subparsers(dest="pipe_cmd", required=True)
    p_run = pipe_sub.add_parser("run", help="Run a saved JSON pipeline recipe.")
    p_run.add_argument("recipe", type=Path)
    p_sb = pipe_sub.add_parser("storyboard-to-video", help="Idea -> LLM storyboard -> Chained Img2Img -> MP4 (+ optional narration).")
    p_sb.add_argument("idea")
    p_sb.add_argument("--checkpoint", default="auto")
    p_sb.add_argument("--frames", type=int, default=4)
    p_sb.add_argument("--style", default="cinematic")
    p_sb.add_argument("--llm-model")
    p_sb.add_argument("--llm-backend", choices=["auto", "ollama", "openai"], default="auto")
    p_sb.add_argument("--narrate", help="Optional narration text synthesized locally and muxed if ffmpeg is available.")
    p_sb.add_argument("--narration-engine", choices=["auto", "piper", "espeak", "sapi"], default="auto")
    p_sb.add_argument("--voice-model", type=Path)
    p_sb.add_argument("--output-dir", type=Path)
    p_sb.add_argument("--allow-low-memory", action="store_true")
    p_as = pipe_sub.add_parser("audio-to-summary", help="Audio/Video -> Whisper transcript -> LLM summary + chapters.")
    p_as.add_argument("audio", type=Path)
    p_as.add_argument("--whisper-model", default="small")
    p_as.add_argument("--language")
    p_as.add_argument("--llm-model")
    p_as.add_argument("--llm-backend", choices=["auto", "ollama", "openai"], default="auto")
    p_up = pipe_sub.add_parser("upscale-batch", help="Upscale multiple local images via ComfyUI.")
    p_up.add_argument("images", nargs="+", type=Path)
    p_up.add_argument("--model")
    p_up.add_argument("--scale", type=float, default=2.0)
    p_up.add_argument("--method", choices=sorted(SAFE_UPSCALE_METHODS), default="lanczos")
    p_up.add_argument("--output-dir", type=Path)
    p_up.add_argument("--allow-low-memory", action="store_true")

    hist = sub.add_parser("history", help="Inspect, tag, favorite, export, or manage persistent local SQLite history.")
    hist.add_argument("action", choices=["list", "stats", "favorite", "unfavorite", "tag", "export", "delete"])
    hist.add_argument("--kind", choices=["image", "video", "flux", "workflow", "upscale"])
    hist.add_argument("--query")
    hist.add_argument("--tag", help="Filter entries by tag (for list).")
    hist.add_argument("--tags", help="Comma-separated tags to set (for tag action).")
    hist.add_argument("--notes", help="Optional note text (for tag action).")
    hist.add_argument("--favorites", action="store_true", help="Filter only favorite entries.")
    hist.add_argument("--id", type=int)
    hist.add_argument("--format", choices=["json", "csv"], default="json")
    hist.add_argument("--out", type=Path, help="Output file path for export (must be outside repo).")
    hist.add_argument("--limit", type=int, default=20)
    hist.add_argument("--json", action="store_true")

    pdf = sub.add_parser("pdf-merge", help="Merge PDFs offline using optional pypdf.")
    pdf.add_argument("output", type=Path)
    pdf.add_argument("inputs", nargs="+", type=Path)

    automation = sub.add_parser("automation", help="Invoke one explicitly selected n8n local webhook.")
    automation.add_argument("hook", help="Single webhook name")
    automation.add_argument("payload", type=Path, help="Local JSON object to send.")

    tool = sub.add_parser("transcribe", help="Run local speech-to-text.")
    tool.add_argument("args", nargs=argparse.REMAINDER)

    sub.add_parser("narrate", help="Legacy Chatterbox launcher (held for dependency review; use 'speak' for Piper/SAPI).")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            report = build_doctor_report()
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
                return 0
            print(f"IA-Local-Community v{report['version']} (Python {report['python']} / {report['platform']})")
            for exe, ok in report["executables"].items():
                print(f"{exe}: {'OK' if ok else 'optional / missing'}")
            hw_info = report["hardware"]
            print(f"hardware: {hw_info['tier']} ({hw_info['gpu']}, RAM {hw_info['ram_gib']} GiB)")
            print(f"disk: {report['disk']['free_gib']} GiB free / {report['disk']['total_gib']} GiB total ({report['disk']['probe_path']})")
            for service, info in report["services"].items():
                print(f"{service}: {'reachable' if info['reachable'] else 'unavailable'} ({info['url']})")
            print(f"readiness: {report['readiness_score']}/100")
        elif args.command == "config":
            if args.cfg_action == "path":
                print(config_store.default_config_path())
            elif args.cfg_action == "show":
                print(json.dumps({"path": str(config_store.default_config_path()), "settings": config_store.load_config()}, indent=2, ensure_ascii=False))
            elif args.cfg_action == "set":
                updated = config_store.set_setting(args.key, args.value)
                print(json.dumps({"key": args.key, "value": updated[args.key], "path": str(config_store.default_config_path())}, indent=2, ensure_ascii=False))
            elif args.cfg_action == "unset":
                updated = config_store.unset_setting(args.key)
                print(json.dumps({"key": args.key, "value": updated[args.key]}, indent=2, ensure_ascii=False))
            elif args.cfg_action == "reset":
                print(json.dumps({"reset": True, "settings": config_store.reset_config()}, indent=2, ensure_ascii=False))
            elif args.cfg_action == "export":
                saved = config_store.export_config(args.output)
                print(json.dumps({"exported": str(saved)}, indent=2, ensure_ascii=False))
            else:
                loaded = config_store.import_config(args.source)
                print(json.dumps({"imported": True, "settings": loaded}, indent=2, ensure_ascii=False))
        elif args.command == "presets":
            catalog = presets.list_presets()
            if args.json:
                print(json.dumps(catalog, indent=2, ensure_ascii=False))
            else:
                print("=== Style Presets ===")
                for item in catalog["styles"]:
                    print(f"  {item['id']:18} | {item['name_pt']} / {item['name_en']} (steps={item['steps']}, cfg={item['cfg']})")
                print("=== Quality Presets ===")
                for item in catalog["qualities"]:
                    print(f"  {item['id']:18} | {item['name_pt']} / {item['name_en']} (steps={item['steps']}, cfg={item['cfg']})")
        elif args.command == "setup":
            return run_setup_wizard()
        elif args.command == "hardware":
            hw_argv = ["--gpu-index", str(args.gpu_index)]
            if args.json:
                hw_argv.append("--json")
            return hardware.main(hw_argv)
        elif args.command == "ui":
            import web_ui
            port = args.port if args.port is not None else int(config_store.get_setting("web_port", default=8765))
            cli_args = ["--port", str(port)]
            if args.open:
                cli_args.append("--open")
            return web_ui.main(cli_args)
        elif args.command == "gui":
            import demo_gui
            demo_gui.main()
            return 0
        elif args.command == "url":
            print(endpoint(args.service))
        elif args.command == "models":
            return model_registry.main(args.args)
        elif args.command == "chat":
            msgs = ([{"role": "system", "content": args.system}] if args.system else []) + [
                {"role": "user", "content": args.prompt}
            ]
            if args.stream and not args.json:
                last_evt = None
                for chunk in llm_client.stream_chat(
                    msgs, model=args.model, backend=args.backend, temperature=args.temperature,
                    relay_vram=args.relay_vram, cloud_provider=args.cloud_provider,
                    allow_cloud=args.allow_cloud, routing_mode=args.routing_mode,
                ):
                    if chunk.get("delta"):
                        print(chunk["delta"], end="", flush=True)
                    if chunk.get("done"):
                        last_evt = chunk
                print()
                if last_evt and last_evt.get("used_cloud"):
                    try:
                        history_store.HistoryStore().record_cloud_usage(
                            str(last_evt.get("provider") or args.cloud_provider or "cloud"),
                            str(last_evt.get("model") or ""),
                            "chat",
                            prompt_tokens=int(last_evt.get("prompt_tokens") or 0),
                            completion_tokens=int(last_evt.get("eval_count") or 0),
                            estimated_usd=float(last_evt.get("estimated_usd") or 0.0),
                        )
                    except Exception:
                        pass
            else:
                out = llm_client.chat(
                    msgs, model=args.model, backend=args.backend, temperature=args.temperature,
                    relay_vram=args.relay_vram, cloud_provider=args.cloud_provider,
                    allow_cloud=args.allow_cloud, routing_mode=args.routing_mode,
                )
                if out.get("used_cloud"):
                    try:
                        history_store.HistoryStore().record_cloud_usage(
                            str(out.get("provider") or args.cloud_provider or "cloud"),
                            str(out.get("model") or ""),
                            "chat",
                            prompt_tokens=int(out.get("prompt_tokens") or 0),
                            completion_tokens=int(out.get("eval_count") or 0),
                            estimated_usd=float(out.get("estimated_usd") or 0.0),
                        )
                    except Exception:
                        pass
                print(json.dumps(out, indent=2, ensure_ascii=False) if args.json else out["content"])
        elif args.command == "enhance-prompt":
            out = llm_client.enhance_prompt(
                args.idea, mode=args.mode, style=args.style, model=args.model, backend=args.backend,
                relay_vram=args.relay_vram, cloud_provider=args.cloud_provider, allow_cloud=args.allow_cloud,
            )
            print(json.dumps(out, indent=2, ensure_ascii=False))
        elif args.command == "vision":
            out = llm_client.describe_image(
                args.image, task=args.task, custom_prompt=args.prompt, model=args.model,
                backend=args.backend, cloud_provider=args.cloud_provider, allow_cloud=args.allow_cloud,
                relay_vram=args.relay_vram,
            )
            print(json.dumps(out, indent=2, ensure_ascii=False) if args.json else out["content"])
        elif args.command == "cloud":
            if args.cloud_action == "providers":
                print(json.dumps({"providers": cloud_client.list_providers()}, indent=2, ensure_ascii=False))
            elif args.cloud_action == "usage":
                print(json.dumps(history_store.HistoryStore().cloud_usage_summary(), indent=2, ensure_ascii=False))
            else:
                res = cloud_client.generate_image_cloud(
                    args.prompt, provider=args.provider, model=args.model, allow_cloud=args.allow_cloud,
                    negative=args.negative, width=args.width, height=args.height, output_path=args.out,
                )
                try:
                    history_store.HistoryStore().record_cloud_usage(
                        res["provider"], res["model"], "image", estimated_usd=float(res.get("estimated_usd") or 0.0),
                    )
                except Exception:
                    pass
                printable = {k: v for k, v in res.items() if k != "data_base64"}
                print(json.dumps(printable, indent=2, ensure_ascii=False))
        elif args.command == "benchmark":
            import benchmark
            rep = benchmark.run_benchmark(
                mode=args.mode, llm_model=args.llm_model, llm_backend=args.llm_backend,
                checkpoint=args.checkpoint, image_size=args.size, image_steps=args.steps,
                dry_run=args.dry_run,
            )
            if args.save_report:
                rep["saved_report"] = str(benchmark.save_report(rep, args.save_report))
            print(json.dumps(rep, indent=2, ensure_ascii=False) if args.json else rep["markdown"])
        elif args.command == "code":
            return coding(args.project, args.model)
        elif args.command == "image":
            prompts: list[str] = []
            if args.prompts_file:
                if not args.prompts_file.is_file():
                    raise ValueError(f"Prompts file not found: {args.prompts_file}")
                prompts = [line.strip() for line in args.prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if args.prompt:
                prompts.insert(0, args.prompt)
            if not prompts:
                raise ValueError("Provide --prompt or --prompts-file.")
            profile = hardware.build_profile() if (args.auto_gpu or args.checkpoint == "auto") else None
            checkpoint = resolve_checkpoint(args.checkpoint, profile=profile)
            init_name = args.init_image
            if args.upload_init:
                init_name = upload_image_to_comfyui(args.upload_init)
            ctrl_name = args.control_image
            if args.upload_control:
                ctrl_name = upload_image_to_comfyui(args.upload_control)
            mask_name = args.mask_image
            if args.upload_mask:
                mask_name = upload_image_to_comfyui(args.upload_mask)

            if args.preset or args.quality:
                styled = [
                    presets.apply_preset(
                        p,
                        args.negative,
                        style=args.preset,
                        quality=args.quality,
                        steps=args.steps,
                        cfg=args.cfg,
                        sampler=args.sampler,
                        scheduler=args.scheduler,
                        tiled_vae=args.tiled_vae or None,
                    )
                    for p in prompts
                ]
                prompts = [s["prompt"] for s in styled]
                negative = styled[0]["negative"]
                steps = styled[0]["steps"]
                cfg = styled[0]["cfg"]
                sampler = styled[0]["sampler"]
                scheduler = styled[0]["scheduler"]
                preset_tiled = styled[0]["tiled_vae"]
            else:
                negative = args.negative
                steps = args.steps if args.steps is not None else 20
                cfg = args.cfg if args.cfg is not None else 6.0
                sampler = args.sampler or "euler"
                scheduler = args.scheduler or "normal"
                preset_tiled = False

            tiled_vae = args.tiled_vae or preset_tiled or (bool(profile.image_defaults["tiled_vae"]) if args.auto_gpu and profile else False)
            free_vram = args.free_vram or bool(args.auto_gpu)
            width = args.width or (profile.image_defaults["width"] if args.auto_gpu and profile else args.size)
            height = args.height or (profile.image_defaults["height"] if args.auto_gpu and profile else args.size)
            count = max(args.count, len(prompts)) if args.prompts_file and args.count == 1 else args.count

            if (
                count == 1
                and not args.chain
                and not args.wait
                and not args.save_dir
                and not args.make_video
                and not args.preflight
                and not args.auto_gpu
                and not args.lora
                and not args.preset
                and not args.quality
                and not args.controlnet
                and not mask_name
                and not args.relay_vram
                and init_name is None
                and args.width is None
                and args.height is None
                and not negative
                and steps == 20
                and cfg == 6.0
                and sampler == "euler"
                and scheduler == "normal"
                and args.batch_size == 1
                and not tiled_vae
            ):
                graph = image_graph(checkpoint, prompts[0], args.seed, args.size)
                print(
                    submit(
                        graph,
                        4096 if args.size == 512 else 6144,
                        args.allow_low_memory,
                        wait_queue=args.wait_queue,
                        free_vram_before=free_vram,
                    )
                )
                return 0

            results = generate_images(
                checkpoint,
                prompts,
                count=count,
                seed=args.seed,
                seed_step=args.seed_step,
                width=width,
                height=height,
                negative=negative,
                steps=steps,
                cfg=cfg,
                sampler=sampler,
                scheduler=scheduler,
                batch_size=args.batch_size,
                tiled_vae=tiled_vae,
                init_image=init_name,
                denoise=args.denoise,
                chain=args.chain,
                anchor_image=args.anchor_image,
                anchor_first=args.anchor_first,
                anchor_interval=args.anchor_interval,
                loras=args.lora,
                controlnet=args.controlnet,
                control_image=ctrl_name,
                control_strength=args.control_strength,
                mask_image=mask_name,
                mask_channel=args.mask_channel,
                grow_mask_by=args.grow_mask_by,
                allow_low_memory=args.allow_low_memory,
                free_vram_between=free_vram or count > 1,
                relay_vram=args.relay_vram,
                wait_queue=args.wait_queue or count > 1,
                wait_result=args.wait or count > 1 or args.chain or args.make_video or args.save_dir is not None,
                save_dir=args.save_dir,
                run_preflight=args.preflight,
            )
            video_info = None
            if args.make_video:
                if len(results) < 2:
                    raise ValueError("--make-video requires --count >= 2.")
                uploaded_frames: list[str] = []
                for idx, item in enumerate(results):
                    finfo = item["files"][0]
                    blob = fetch_comfyui_file(finfo["filename"], finfo["subfolder"], finfo["type"])
                    uploaded_frames.append(upload_image_to_comfyui(blob, filename=f"seq_frame_{idx + 1:03d}.png"))
                vgraph = stitch_frames_video_graph(uploaded_frames, fps=args.fps)
                vjob = submit(vgraph, 0, allow_low_memory=True, wait_queue=True, free_vram_before=True)
                video_info = wait_for_job(vjob)
            output = {"images": results}
            if video_info is not None:
                output["video"] = {"prompt_id": video_info["prompt_id"], "files": video_info["files"], "seconds": video_info["seconds"]}
            print(json.dumps(output, indent=2, ensure_ascii=False))
        elif args.command == "upscale":
            res = run_upscale(
                args.image,
                upscale_model=args.model,
                scale_by=args.scale,
                post_scale=args.post_scale,
                method=args.method,
                output_path=args.out,
                preflight_only=args.preflight_only,
                relay_vram=args.relay_vram,
                allow_low_memory=args.allow_low_memory,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            if args.preflight_only:
                return 0 if res.get("ok") else 1
        elif args.command == "flux-image":
            graph = flux_image_graph(
                args.unet,
                args.prompt,
                args.seed,
                clip_name1=args.clip1,
                clip_name2=args.clip2,
                vae_name=args.vae,
                loader=args.loader,
                clip_type=args.clip_type,
                clip_device=args.clip_device,
                width=args.width,
                height=args.height,
                steps=args.steps,
                guidance=args.guidance,
                sampler=args.sampler,
                scheduler=args.scheduler,
                tiled_vae=args.tiled_vae,
                loras=args.lora,
            )
            if args.preflight_only:
                check = preflight_comfyui_graph(graph)
                print(json.dumps(check, indent=2, ensure_ascii=False))
                return 0 if check["ok"] else 1
            jid = submit(graph, 4096, args.allow_low_memory, wait_queue=True, free_vram_before=True, relay_vram=args.relay_vram)
            if args.wait:
                done = wait_for_job(jid)
                print(json.dumps(done, indent=2, ensure_ascii=False))
                return 0 if done["success"] else 1
            print(jid)
        elif args.command == "workflow":
            graph = workflows.load_workflow_file(args.file)
            overrides: dict[str, Any] = {}
            for pair in args.set:
                if "=" not in pair:
                    raise ValueError(f"Invalid --set override '{pair}'. Use NODE.INPUT=VALUE.")
                k, v = pair.split("=", 1)
                overrides[k.strip()] = v
            if overrides:
                graph = workflows.apply_overrides(graph, overrides)
            if args.inspect:
                print(json.dumps(workflows.extract_editable_fields(graph), indent=2, ensure_ascii=False))
                return 0
            if args.preflight_only:
                check = preflight_comfyui_graph(graph)
                print(json.dumps(check, indent=2, ensure_ascii=False))
                return 0 if check["ok"] else 1
            jid = submit(graph, 2048, args.allow_low_memory, wait_queue=True, free_vram_before=True, relay_vram=args.relay_vram)
            if args.wait:
                done = wait_for_job(jid)
                print(json.dumps(done, indent=2, ensure_ascii=False))
                return 0 if done["success"] else 1
            print(jid)
        elif args.command == "video":
            if args.auto_gpu:
                prof = hardware.build_profile()
                vd = prof.video_defaults
                args.width = args.width or vd["width"]
                args.height = args.height or vd["height"]
                args.frames = args.frames or vd["frames"]
                args.steps = args.steps or vd["steps"]
                args.fps = args.fps or vd["fps"]
                args.clip_device = vd["clip_device"]
                args.tiled_vae = bool(vd["tiled_vae"])
                args.free_vram = True
            if args.backend != "sequence" and not args.allow_experimental and not args.preflight_only:
                raise ValueError(
                    f"Video backend '{args.backend}' is experimental. Pass --allow-experimental after checking hardware requirements (or use --preflight-only)."
                )
            ref_name = args.reference
            if args.upload_reference:
                ref_name = upload_image_to_comfyui(args.upload_reference)

            if args.backend == "sequence":
                ckpt = resolve_checkpoint(args.checkpoint or "v1-5-pruned-emaonly-fp16.safetensors")
                frames = max(2, args.frames or 12)
                w = args.width or 512
                h = args.height or 320
                if args.preflight_only:
                    g = image_graph(ckpt, args.prompt, args.seed, width=w, height=h, tiled_vae=args.tiled_vae)
                    check = preflight_comfyui_graph(g)
                    print(json.dumps(check, indent=2, ensure_ascii=False))
                    return 0 if check["ok"] else 1
                started = time.monotonic()
                seq_results = generate_images(
                    ckpt,
                    [args.prompt],
                    count=frames,
                    seed=args.seed,
                    width=w,
                    height=h,
                    negative=args.negative,
                    steps=args.steps or 15,
                    cfg=args.cfg or 6.0,
                    sampler=args.sampler or "euler",
                    scheduler=args.scheduler or "normal",
                    tiled_vae=args.tiled_vae,
                    init_image=ref_name,
                    denoise=args.denoise,
                    chain=True,
                    anchor_first=True,
                    allow_low_memory=args.allow_low_memory,
                    free_vram_between=True,
                    relay_vram=args.relay_vram,
                    wait_queue=True,
                    wait_result=True,
                )
                uploaded_frames = []
                for idx, item in enumerate(seq_results):
                    finfo = item["files"][0]
                    blob = fetch_comfyui_file(finfo["filename"], finfo["subfolder"], finfo["type"])
                    uploaded_frames.append(upload_image_to_comfyui(blob, filename=f"seq_frame_{idx + 1:03d}.png"))
                vgraph = stitch_frames_video_graph(uploaded_frames, fps=args.fps or 8)
                vjob = submit(vgraph, 0, allow_low_memory=True, wait_queue=True, free_vram_before=True)
                done = wait_for_job(vjob)
                print(json.dumps({
                    "backend": "sequence",
                    "frames": frames,
                    "seconds": round(time.monotonic() - started, 3),
                    "success": done["success"],
                    "files": done["files"],
                }, indent=2, ensure_ascii=False))
                return 0 if done["success"] else 1

            if args.backend == "wan":
                graph = wan_video_graph(
                    args.prompt,
                    args.seed,
                    negative=args.negative,
                    reference=ref_name,
                    width=args.width or 640,
                    height=args.height or 384,
                    length=args.frames or 33,
                    steps=args.steps or 20,
                    cfg=args.cfg or 6.0,
                    sampler=args.sampler or "uni_pc",
                    scheduler=args.scheduler or "simple",
                    fps=args.fps or 16,
                    loader=args.loader or "unet",
                    unet_name=args.unet or "wan2.1_t2v_1.3B_fp16.safetensors",
                    clip_name=args.clip or "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                    vae_name=args.vae or "wan_2.1_vae.safetensors",
                    clip_device=args.clip_device,
                    tiled_vae=args.tiled_vae,
                )
                min_vram = 3500
                meta = {"pack": "wan21-t2v-1.3b", "backend": "wan"}
            elif args.backend == "ltxv":
                graph = ltxv_video_graph(
                    args.prompt,
                    args.seed,
                    negative=args.negative,
                    reference=ref_name,
                    width=args.width or 512,
                    height=args.height or 320,
                    length=args.frames or 25,
                    steps=args.steps or 8,
                    cfg=args.cfg or 1.0,
                    sampler=args.sampler or "euler",
                    fps=args.fps or 24,
                    checkpoint=args.checkpoint or "ltxv-2b-0.9.8-distilled-fp8.safetensors",
                    clip_name=args.clip or "t5xxl_fp8_e4m3fn_scaled.safetensors",
                    clip_device=args.clip_device,
                    tiled_vae=args.tiled_vae,
                )
                min_vram = 3500
                meta = {"pack": "ltxv-2b-distilled-fp8", "backend": "ltxv"}
            else:
                graph = video_graph(
                    args.prompt,
                    args.seed,
                    ref_name,
                    width=args.width or 320,
                    height=args.height or 192,
                    length=args.frames or 22,
                    steps=args.steps or 4,
                    sampler=args.sampler or "res_multistep",
                    scheduler=args.scheduler or "beta",
                    loader=args.loader or "gguf",
                    unet_name=args.unet or "Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf",
                    clip_name=args.clip or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    clip_device=args.clip_device,
                    tiled_vae=args.tiled_vae,
                    fps=args.fps or 24,
                )
                min_vram = 10240
                meta = {"pack": "minimax-h3-singularity-v2-q3", "backend": "minimax-h3"}

            if args.preflight_only:
                check = preflight_comfyui_graph(graph)
                print(json.dumps(check, indent=2, ensure_ascii=False))
                return 0 if check["ok"] else 1

            started = time.monotonic()
            job = submit(
                graph,
                min_vram,
                args.allow_low_memory,
                wait_queue=args.wait_queue,
                free_vram_before=args.free_vram,
                relay_vram=args.relay_vram,
            )
            if args.measure:
                return measure(job, started, args.seed, meta=meta)
            print(job)
        elif args.command == "video-smoke":
            ref_name = args.reference
            if args.upload_reference:
                ref_name = upload_image_to_comfyui(args.upload_reference)
            started = time.monotonic()
            job = submit(
                video_graph(
                    args.prompt,
                    args.seed,
                    ref_name,
                    loader=args.loader,
                    unet_name=args.unet,
                    clip_device=args.clip_device,
                    tiled_vae=args.tiled_vae,
                ),
                10240,
                args.allow_low_memory,
            )
            if args.measure:
                return measure(job, started, args.seed)
            print(job)
        elif args.command == "docs-qa":
            res = history_store.answer_documents(
                args.question, args.sources, model=args.model, backend=args.backend, top_k=args.top_k,
                relay_vram=args.relay_vram, use_embeddings=args.hybrid_embeddings, embed_model=args.embed_model,
                cloud_provider=args.cloud_provider, allow_cloud=args.allow_cloud, allow_cloud_docs=args.allow_cloud_docs,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else res["answer"])
        elif args.command == "speak":
            res = tts_local.synthesize(
                args.text, args.output, engine=args.engine, voice_model=args.voice_model, language=args.language, speed=args.speed,
            )
            if args.mux_video:
                if not args.mux_output:
                    raise ValueError("Provide --mux-output when using --mux-video.")
                res["muxed_video"] = str(tts_local.mux_video_audio(args.mux_video, args.output, args.mux_output))
            print(json.dumps(res, indent=2, ensure_ascii=False))
        elif args.command == "pipeline":
            import pipelines
            if args.pipe_cmd == "run":
                out = pipelines.run_recipe_file(args.recipe)
            elif args.pipe_cmd == "storyboard-to-video":
                out = pipelines.run_storyboard_to_video(
                    args.idea,
                    checkpoint=args.checkpoint,
                    frames=args.frames,
                    style=args.style,
                    llm_model=args.llm_model,
                    llm_backend=args.llm_backend,
                    narration_text=args.narrate,
                    narration_engine=args.narration_engine,
                    voice_model=args.voice_model,
                    output_dir=args.output_dir,
                    allow_low_memory=args.allow_low_memory,
                )
            elif args.pipe_cmd == "upscale-batch":
                out = pipelines.run_upscale_batch(
                    args.images,
                    upscale_model=args.model,
                    scale_by=args.scale,
                    method=args.method,
                    output_dir=args.output_dir,
                    allow_low_memory=args.allow_low_memory,
                )
            else:
                out = pipelines.run_audio_to_summary(
                    args.audio,
                    whisper_model=args.whisper_model,
                    language=args.language,
                    llm_model=args.llm_model,
                    llm_backend=args.llm_backend,
                )
            print(json.dumps(out, indent=2, ensure_ascii=False))
        elif args.command == "history":
            store = history_store.HistoryStore()
            if args.action == "stats":
                print(json.dumps(store.stats(), indent=2, ensure_ascii=False))
            elif args.action in {"favorite", "unfavorite"}:
                if args.id is None:
                    raise ValueError("Provide --id to toggle favorite.")
                print(json.dumps({"updated": store.set_favorite(args.id, args.action == "favorite")}))
            elif args.action == "tag":
                if args.id is None:
                    raise ValueError("Provide --id to update tags.")
                print(json.dumps({"updated": store.update_tags(args.id, args.tags or "", notes=args.notes)}))
            elif args.action == "export":
                if args.out is None:
                    raise ValueError("Provide --out <path> for history export.")
                saved = (
                    store.export_csv(args.out, kind=args.kind, favorites_only=args.favorites)
                    if args.format == "csv"
                    else store.export_json(args.out, kind=args.kind, favorites_only=args.favorites)
                )
                print(json.dumps({"exported": str(saved), "format": args.format}, indent=2, ensure_ascii=False))
            elif args.action == "delete":
                if args.id is None:
                    raise ValueError("Provide --id to delete a history entry.")
                print(json.dumps({"deleted": store.delete_entry(args.id)}))
            else:
                entries = store.list_entries(kind=args.kind, query=args.query, favorites_only=args.favorites, tag=args.tag, limit=args.limit)
                if args.json:
                    print(json.dumps(entries, indent=2, ensure_ascii=False))
                else:
                    for item in entries:
                        star = "*" if item["favorite"] else " "
                        print(f"{star} #{item['id']} [{item['kind']}] seed={item['seed']} {item['model']} | {item['prompt'][:60]}")
        elif args.command == "pdf-merge":
            merge_pdf(args.output, args.inputs)
        elif args.command == "automation":
            if not re.fullmatch(r"[A-Za-z0-9_-]+", args.hook):
                raise ValueError("Invalid webhook name.")
            payload = json.loads(args.payload.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Webhook payload must be a JSON object.")
            request("automation", f"/webhook/{args.hook}", payload)
            print("Local webhook accepted.")
        elif args.command == "narrate":
            raise ValueError("Legacy Chatterbox narration is on hold (see SECURITY.md). Use 'python community.py speak' for Piper ONNX / native TTS.")
        else:
            app = ROOT / "apps" / "faster-whisper" / "transcribe.py"
            return subprocess.call([sys.executable, str(app), *args.args])
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
