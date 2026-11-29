"""Local entry point for independent services and tools."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
ENDPOINTS = {
    "ollama": ("IA_OLLAMA_URL", "http://127.0.0.1:11434", "/api/version"),
    "images": ("IA_COMFYUI_URL", "http://127.0.0.1:8188", "/system_stats"),
    "automation": ("IA_N8N_URL", "http://127.0.0.1:5678", "/healthz"),
    "pdf": ("IA_PDF_URL", "http://127.0.0.1:8080", "/"),
    "voice-conversion": ("IA_VOICE_URL", "http://127.0.0.1:18888", "/"),
}
MODEL_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*\Z")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def endpoint(service):
    key, default, _ = ENDPOINTS[service]
    url = os.environ.get(key, default).rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None or parsed.password is not None
        or parsed.path or parsed.query or parsed.fragment
    ):
        raise ValueError(f"{key}: expected a loopback HTTP URL with no path or credentials.")
    _ = parsed.port
    return url


def request(service, path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(endpoint(service) + path, data, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=10) as response:
        return response.read(1_000_001)


def read_json(service, path, payload=None):
    raw = request(service, path, payload)
    if len(raw) > 1_000_000:
        raise ValueError("Service response exceeds the local API limit.")
    return json.loads(raw)


def image_graph(checkpoint, prompt, seed, size):
    if Path(checkpoint).name != checkpoint or any(c in checkpoint for c in r"\/:") or not checkpoint.endswith(".safetensors"):
        raise ValueError("Select a .safetensors checkpoint by filename.")
    if not prompt.strip():
        raise ValueError("Enter an image prompt.")
    if not 0 <= seed < 2**64 or size not in (512, 768, 1024):
        raise ValueError("Unsupported seed or image size.")

    def node(class_type, **inputs):
        return {"class_type": class_type, "inputs": inputs}

    return {
        "1": node("CheckpointLoaderSimple", ckpt_name=checkpoint),
        "2": node("CLIPTextEncode", clip=["1", 1], text=prompt),
        "3": node("CLIPTextEncode", clip=["1", 1], text=""),
        "4": node("EmptyLatentImage", width=size, height=size, batch_size=1),
        "5": node("KSampler", model=["1", 0], positive=["2", 0], negative=["3", 0],
                  latent_image=["4", 0], seed=seed, steps=20, cfg=6,
                  sampler_name="euler", scheduler="normal", denoise=1),
        "6": node("VAEDecode", samples=["5", 0], vae=["1", 2]),
        "7": node("SaveImage", images=["6", 0], filename_prefix="community"),
    }


def video_graph(prompt, seed, reference=None):
    if not prompt.strip() or not 0 <= seed < 2**64:
        raise ValueError("Invalid video prompt or seed.")

    def node(class_type, **inputs):
        return {"class_type": class_type, "inputs": inputs}

    graph = {
        "1": node("UnetLoaderGGUF", unet_name="Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf"),
        "2": node("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                  type="minimax", device="default"),
        "3": node("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors"),
        "4": node("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors"),
        "5": node("MiniMaxH3ReferenceToVideo", clip=["2", 0], vae=["3", 0], audio_vae=["4", 0],
                  prompt=prompt, width=320, height=192, length=22, ref_image_size="match"),
        "6": node("BasicGuider", model=["1", 0], conditioning=["5", 0]),
        "7": node("BasicScheduler", model=["1", 0], scheduler="beta", steps=2, denoise=1),
        "8": node("KSamplerSelect", sampler_name="euler"),
        "9": node("RandomNoise", noise_seed=seed),
        "10": node("SamplerCustomAdvanced", noise=["9", 0], guider=["6", 0],
                   sampler=["8", 0], sigmas=["7", 0], latent_image=["5", 1]),
        "11": node("VAEDecode", samples=["10", 0], vae=["3", 0]),
        "12": node("VAEDecodeAudio", samples=["10", 0], vae=["4", 0]),
        "13": node("CreateVideo", images=["11", 0], audio=["12", 0], fps=24),
        "14": node("SaveVideo", video=["13", 0], filename_prefix="community-video",
                   format="mp4", codec="auto"),
    }
    if reference is not None:
        if not re.fullmatch(r"[\w.-]+\.(?:png|jpe?g|webp)", reference, re.IGNORECASE):
            raise ValueError("Use an image filename already in the ComfyUI input directory.")
        graph["15"] = node("LoadImage", image=reference)
        graph["5"]["inputs"]["ref_image_0"] = ["15", 0]
    return graph


@contextmanager
def submission_lock():
    with tempfile.TemporaryDirectory(prefix="ia-local-community-owner-") as temporary:
        import hashlib
        key = hashlib.sha256(endpoint("images").encode()).hexdigest()[:16]
        lock = Path(temporary).parent / f"ia-local-community-{key}.lock"
        with lock.open("x", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        try:
            yield
        finally:
            lock.unlink()


def submit(graph, minimum_free_mib, allow_low_memory=False):
    with submission_lock():
        queue = read_json("images", "/queue")
        if queue["queue_running"] or queue["queue_pending"]:
            raise ValueError("ComfyUI is busy. Run one generation at a time.")
        devices = read_json("images", "/system_stats")["devices"]
        gpu_free = max((item.get("vram_free", 0) for item in devices if item["type"] != "cpu"), default=0)
        if gpu_free < minimum_free_mib * 1024**2 and not allow_low_memory:
            raise ValueError("VRAM below the preflight target. See hardware guide before using the override.")
        return read_json("images", "/prompt", {"prompt": graph})["prompt_id"]


def coding_config(model):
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


def coding(project, model):
    if not project.is_dir():
        raise ValueError("Project must be an existing directory.")
    if not MODEL_LABEL.fullmatch(model):
        raise ValueError("Provide an installed Ollama model tag.")
    installed = read_json("ollama", "/api/tags")["models"]
    if model not in {item["name"] for item in installed}:
        raise ValueError("That model is unavailable locally. Install it separately first.")
    executable = shutil.which("opencode.exe" if os.name == "nt" else "opencode")
    if not executable:
        raise ValueError("Install the native OpenCode executable on PATH.")
    env = os.environ.copy()
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(coding_config(model))
    return subprocess.call([executable], cwd=project.resolve(), env=env)


def measure(prompt_id, started, seed):
    if not re.fullmatch(r"[a-zA-Z0-9-]+", prompt_id):
        raise ValueError("Invalid ComfyUI job ID.")
    while time.monotonic() - started < 1800:
        history = read_json("images", f"/history/{prompt_id}").get(prompt_id)
        if history is not None:
            passed = history["status"]["status_str"] == "success" and bool(history["outputs"].get("14"))
            print(json.dumps({
                "pack": "minimax-h3-singularity-v2-q3",
                "seed": seed, "width": 320, "height": 192, "frames": 22, "steps": 2,
                "seconds": round(time.monotonic() - started, 3), "success": passed,
            }))
            return 0 if passed else 1
        time.sleep(2)
    raise ValueError("Timed out waiting for ComfyUI. Check its queue before retrying.")


def merge_pdf(output, inputs):
    from pypdf import PdfWriter
    import os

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="IA-Local-Community")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check optional executables and loopback services.")
    link = sub.add_parser("url", help="Show the URL of a separately installed service.")
    link.add_argument("service", choices=ENDPOINTS)
    code = sub.add_parser("code", help="Start OpenCode in the selected project.")
    code.add_argument("project", type=Path)
    code.add_argument("--model", required=True)
    image = sub.add_parser("image", help="Queue an SD/SDXL-style ComfyUI image.")
    image.add_argument("--checkpoint", required=True)
    image.add_argument("--prompt", required=True)
    image.add_argument("--seed", type=int, default=42)
    image.add_argument("--size", type=int, choices=[512, 768, 1024], default=512)
    image.add_argument("--allow-low-memory", action="store_true")
    video = sub.add_parser("video-smoke", help="Queue a tiny experimental MiniMax H3 audio/video clip.")
    video.add_argument("--prompt", required=True)
    video.add_argument("--seed", type=int, default=42)
    video.add_argument("--reference", help="Existing image filename in ComfyUI input directory.")
    video.add_argument("--allow-experimental", action="store_true", required=True)
    video.add_argument("--allow-low-memory", action="store_true")
    video.add_argument("--measure", action="store_true", help="Wait for output and report elapsed time.")
    pdf = sub.add_parser("pdf-merge", help="Merge PDFs offline using optional pypdf.")
    pdf.add_argument("output", type=Path)
    pdf.add_argument("inputs", nargs="+", type=Path)
    automation = sub.add_parser("automation", help="Invoke one explicitly selected n8n local webhook.")
    automation.add_argument("hook", help="Single webhook name")
    automation.add_argument("payload", type=Path, help="Local JSON object to send.")
    tool = sub.add_parser("transcribe", help="Run local speech-to-text.")
    tool.add_argument("args", nargs=argparse.REMAINDER)
    sub.add_parser("narrate", help="Experimental module held for dependency review.")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            for executable in ("opencode", "ollama"):
                print(f"{executable}: {'OK' if shutil.which(executable) else 'optional / missing'}")
            for service, (_, _, path) in ENDPOINTS.items():
                try:
                    request(service, path)
                    print(f"{service}: reachable")
                except (OSError, ValueError):
                    print(f"{service}: unavailable")
        elif args.command == "url":
            print(endpoint(args.service))
        elif args.command == "code":
            return coding(args.project, args.model)
        elif args.command == "image":
            graph = image_graph(args.checkpoint, args.prompt, args.seed, args.size)
            print(submit(graph, 4096 if args.size == 512 else 6144, args.allow_low_memory))
        elif args.command == "video-smoke":
            started = time.monotonic()
            job = submit(video_graph(args.prompt, args.seed, args.reference), 10240, args.allow_low_memory)
            if args.measure:
                return measure(job, started, args.seed)
            print(job)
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
            raise ValueError("Narration is on hold in v0.1.0. See SECURITY.md.")
        else:
            app = ROOT / "apps" / "faster-whisper" / "transcribe.py"
            return subprocess.call([sys.executable, str(app), *args.args])
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
