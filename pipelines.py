"""Composable local AI pipelines (Storyboard->Video, Audio->Summary, Offline Docs Q&A, JSON recipes)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

import community
import history_store
import llm_client
import tts_local

ROOT = Path(__file__).resolve().parent
RECIPE_TYPES = {"storyboard-to-video", "audio-to-summary", "docs-qa", "upscale-batch"}


def run_storyboard_to_video(
    idea: str,
    *,
    checkpoint: str = "auto",
    frames: int = 4,
    style: str = "cinematic",
    width: int = 512,
    height: int = 320,
    steps: int = 18,
    denoise: float = 0.50,
    fps: int = 8,
    seed: int = 42,
    llm_model: str | None = None,
    llm_backend: str = "ollama",
    loras: list[dict[str, Any]] | None = None,
    anchor_first: bool = True,
    anchor_interval: int = 3,
    tiled_vae: bool = True,
    relay_vram: bool = True,
    allow_low_memory: bool = False,
    narration_text: str | None = None,
    narration_engine: str = "auto",
    voice_model: Path | None = None,
    output_dir: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Pipeline: Idea -> Local LLM Storyboard -> VRAM Relay -> Chained Img2Img -> ComfyUI MP4 (+ optional TTS)."""
    if progress_cb:
        progress_cb({"percent": 5.0, "message": "Expanding storyboard prompts via local LLM..."})
    story = llm_client.expand_storyboard(
        idea,
        frames=frames,
        style=style,
        model=llm_model,
        backend=llm_backend,
        relay_vram=relay_vram,
    )
    prompts = story["prompts"]

    unloaded: list[str] = []
    if relay_vram and llm_backend == "ollama":
        if progress_cb:
            progress_cb({"percent": 15.0, "message": "VRAM Relay: unloading Ollama before ComfyUI..."})
        unloaded = llm_client.unload_ollama_models()

    resolved_ckpt = community.resolve_checkpoint(checkpoint)

    def on_frame(entry: dict[str, Any]) -> None:
        if progress_cb:
            pct = 20.0 + (entry["index"] / max(1, len(prompts))) * 60.0
            progress_cb({"percent": round(pct, 1), "message": f"Frame {entry['index']}/{len(prompts)} rendered", "event": entry})

    images = community.generate_images(
        resolved_ckpt,
        prompts,
        count=len(prompts),
        seed=seed,
        width=width,
        height=height,
        steps=steps,
        tiled_vae=tiled_vae,
        denoise=denoise,
        chain=True,
        anchor_first=anchor_first,
        anchor_interval=anchor_interval,
        loras=loras,
        allow_low_memory=allow_low_memory,
        free_vram_between=True,
        relay_vram=False,  # already relayed once above
        wait_queue=True,
        wait_result=True,
        progress_cb=on_frame,
    )

    if progress_cb:
        progress_cb({"percent": 85.0, "message": "Stitching continuous frames into MP4 via ComfyUI..."})
    uploaded: list[str] = []
    for idx, item in enumerate(images):
        finfo = item["files"][0]
        blob = community.fetch_comfyui_file(finfo["filename"], finfo["subfolder"], finfo["type"])
        uploaded.append(community.upload_image_to_comfyui(blob, filename=f"pipe_sb_{idx + 1:03d}.png"))

    vgraph = community.stitch_frames_video_graph(uploaded, fps=fps, filename_prefix="community-storyboard")
    vjob = community.submit(vgraph, 0, allow_low_memory=True, wait_queue=True, free_vram_before=True)
    video_done = community.wait_for_job(vjob)
    if video_done["error"]:
        raise ValueError(video_done["error"])

    narration_result = None
    muxed_video = None
    if narration_text and narration_text.strip() and output_dir is not None:
        if progress_cb:
            progress_cb({"percent": 92.0, "message": "Synthesizing optional local narration..."})
        output_dir.mkdir(parents=True, exist_ok=True)
        wav_path = output_dir / "storyboard_narration.wav"
        narration_result = tts_local.synthesize(
            narration_text, wav_path, engine=narration_engine, voice_model=voice_model,
        )
        video_files = video_done.get("files") or []
        if video_files and shutil.which("ffmpeg"):
            if progress_cb:
                progress_cb({"percent": 97.0, "message": "Muxing video + narration via ffmpeg..."})
            vf = video_files[0]
            vid_bytes = community.fetch_comfyui_file(vf["filename"], vf.get("subfolder", ""), vf.get("type", "output"))
            silent_mp4 = output_dir / "storyboard_silent.mp4"
            if not silent_mp4.exists():
                silent_mp4.write_bytes(vid_bytes)
            mux_target = output_dir / "storyboard_narrated.mp4"
            if not mux_target.exists():
                muxed_video = str(tts_local.mux_video_audio(silent_mp4, wav_path, mux_target))

    return {
        "pipeline": "storyboard-to-video",
        "prompts": prompts,
        "checkpoint": resolved_ckpt,
        "unloaded_ollama": unloaded,
        "images": images,
        "video": video_done,
        "narration": narration_result,
        "muxed_video": muxed_video,
    }


def run_upscale_batch(
    images: list[Path | str],
    *,
    upscale_model: str | None = None,
    scale_by: float = 2.0,
    method: str = "lanczos",
    output_dir: Path | None = None,
    relay_vram: bool = False,
    allow_low_memory: bool = False,
) -> dict[str, Any]:
    """Batch upscale local images through ComfyUI UpscaleModelLoader or ImageScaleBy."""
    if not images:
        raise ValueError("Provide at least one image to upscale.")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for idx, src in enumerate(images, start=1):
        src_path = Path(src)
        out_file = (output_dir / f"upscaled_{idx:03d}_{src_path.stem}.png") if output_dir is not None else None
        res = community.run_upscale(
            src_path,
            upscale_model=upscale_model,
            scale_by=scale_by,
            method=method,
            output_path=out_file,
            relay_vram=relay_vram and idx == 1,
            allow_low_memory=allow_low_memory,
        )
        items.append(res)
    return {"pipeline": "upscale-batch", "count": len(items), "items": items}


def run_audio_to_summary(
    audio_path: Path,
    *,
    whisper_model: str = "small",
    device: str = "auto",
    language: str | None = None,
    llm_model: str | None = None,
    llm_backend: str = "ollama",
    relay_vram: bool = False,
) -> dict[str, Any]:
    """Pipeline: Audio/Video -> Faster-Whisper local transcript -> Ollama structured summary & chapters."""
    source = audio_path.expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"Audio/video source not found: {source}")
    transcriber = ROOT / "apps" / "faster-whisper" / "transcribe.py"
    with tempfile.TemporaryDirectory(prefix="community-stt-pipe-") as tmp:
        out_dir = Path(tmp)
        cmd = [sys.executable, str(transcriber), str(source), "--model", whisper_model, "--device", device, "--output-dir", str(out_dir)]
        if language:
            cmd.extend(["--language", language])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError(f"Transcription step failed: {(proc.stderr or proc.stdout).strip()[:400]}")
        json_file = out_dir / f"{source.stem}.json"
        if not json_file.is_file():
            raise ValueError("Transcriber did not produce JSON output.")
        transcript_data = json.loads(json_file.read_text(encoding="utf-8"))

    segments = transcript_data.get("segments") or []
    formatted = "\n".join(
        f"[{seg.get('start', 0):.1f}s] {seg.get('text', '')}" for seg in segments
    )[:12_000]
    reply = llm_client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Summarize this local audio transcript concisely with: (1) 3-5 key bullet points, "
                    "and (2) timestamped chapter markers. Reply in the same language as the transcript."
                ),
            },
            {"role": "user", "content": formatted or "(empty transcript)"},
        ],
        model=llm_model,
        backend=llm_backend,
        temperature=0.3,
        relay_vram=relay_vram,
    )
    return {
        "pipeline": "audio-to-summary",
        "source": source.name,
        "language": transcript_data.get("language"),
        "duration": transcript_data.get("duration"),
        "segment_count": len(segments),
        "summary": reply["content"],
        "llm_model": reply["model"],
        "llm_backend": reply["backend"],
    }


def validate_recipe(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Pipeline recipe must be a JSON object.")
    kind = str(data.get("pipeline") or "")
    if kind not in RECIPE_TYPES:
        raise ValueError(f"Unsupported pipeline recipe '{kind}'. Choose one of: {', '.join(sorted(RECIPE_TYPES))}")
    return data


def run_recipe_file(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Recipe file not found: {resolved}")
    recipe = validate_recipe(json.loads(resolved.read_text(encoding="utf-8")))
    kind = recipe["pipeline"]
    if kind == "storyboard-to-video":
        return run_storyboard_to_video(
            str(recipe.get("idea") or ""),
            checkpoint=str(recipe.get("checkpoint") or "auto"),
            frames=int(recipe.get("frames") or 4),
            style=str(recipe.get("style") or "cinematic"),
            width=int(recipe.get("width") or 512),
            height=int(recipe.get("height") or 320),
            steps=int(recipe.get("steps") or 18),
            denoise=float(recipe.get("denoise") or 0.50),
            fps=int(recipe.get("fps") or 8),
            seed=int(recipe.get("seed") or 42),
            llm_model=recipe.get("llm_model"),
            llm_backend=str(recipe.get("llm_backend") or "ollama"),
            loras=recipe.get("loras"),
            anchor_first=bool(recipe.get("anchor_first", True)),
            anchor_interval=int(recipe.get("anchor_interval") or 3),
            tiled_vae=bool(recipe.get("tiled_vae", True)),
            relay_vram=bool(recipe.get("relay_vram", True)),
            allow_low_memory=bool(recipe.get("allow_low_memory", False)),
            narration_text=recipe.get("narration_text"),
            narration_engine=str(recipe.get("narration_engine") or "auto"),
            voice_model=Path(str(recipe["voice_model"])) if recipe.get("voice_model") else None,
            output_dir=Path(str(recipe["output_dir"])) if recipe.get("output_dir") else None,
        )
    if kind == "upscale-batch":
        return run_upscale_batch(
            [Path(str(p)) for p in (recipe.get("images") or [])],
            upscale_model=recipe.get("upscale_model"),
            scale_by=float(recipe.get("scale_by") or 2.0),
            method=str(recipe.get("method") or "lanczos"),
            output_dir=Path(str(recipe["output_dir"])) if recipe.get("output_dir") else None,
            relay_vram=bool(recipe.get("relay_vram", False)),
            allow_low_memory=bool(recipe.get("allow_low_memory", False)),
        )
    if kind == "audio-to-summary":
        return run_audio_to_summary(
            Path(str(recipe.get("audio") or "")),
            whisper_model=str(recipe.get("whisper_model") or "small"),
            device=str(recipe.get("device") or "auto"),
            language=recipe.get("language"),
            llm_model=recipe.get("llm_model"),
            llm_backend=str(recipe.get("llm_backend") or "ollama"),
            relay_vram=bool(recipe.get("relay_vram", False)),
        )
    sources = [Path(str(p)) for p in (recipe.get("sources") or [])]
    return history_store.answer_documents(
        str(recipe.get("question") or ""),
        sources,
        model=recipe.get("llm_model"),
        backend=str(recipe.get("llm_backend") or "ollama"),
        top_k=int(recipe.get("top_k") or 4),
        relay_vram=bool(recipe.get("relay_vram", False)),
    )
