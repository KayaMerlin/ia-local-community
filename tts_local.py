"""Advisory-free optional local narration (Piper ONNX CLI, espeak-ng, or Windows SAPI) + FFmpeg mux."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


def available_engines() -> dict[str, bool]:
    piper = bool(shutil.which("piper.exe" if sys.platform == "win32" else "piper"))
    espeak = bool(shutil.which("espeak-ng") or shutil.which("espeak"))
    sapi = sys.platform == "win32" and bool(shutil.which("powershell") or shutil.which("pwsh"))
    return {"piper": piper, "espeak": espeak, "sapi": sapi}


def _publish_no_overwrite(staged: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output file already exists: {output}")
    if sys.platform == "win32":
        staged.rename(output)
    else:
        os.link(staged, output)


def synthesize(
    text: str,
    output_wav: Path,
    *,
    engine: str = "auto",
    voice_model: Path | None = None,
    language: str = "pt-br",
    speed: float = 1.0,
) -> dict[str, Any]:
    """Synthesize local WAV speech without PyTorch/Gradio advisory dependencies."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Provide non-empty text to synthesize.")
    if len(cleaned) > 20_000:
        raise ValueError("Narration text exceeds the 20,000-character limit per pass.")
    if not 0.5 <= float(speed) <= 2.0:
        raise ValueError("Speed must be between 0.5 and 2.0.")

    out_path = output_wav.expanduser().resolve()
    if out_path.suffix.lower() != ".wav":
        raise ValueError("Output narration path must end with .wav.")
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    avail = available_engines()
    chosen = engine
    if chosen == "auto":
        if avail["piper"] and voice_model is not None:
            chosen = "piper"
        elif avail["espeak"]:
            chosen = "espeak"
        elif avail["sapi"]:
            chosen = "sapi"
        else:
            raise ValueError(
                "No lightweight TTS engine found. Install Piper ONNX CLI (with a .onnx voice model), "
                "espeak-ng, or run on Windows with PowerShell SAPI."
            )
    if chosen not in {"piper", "espeak", "sapi"}:
        raise ValueError(f"Unsupported TTS engine: {chosen}")

    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".tts-") as tmp:
        staged = Path(tmp) / "speech.wav"
        if chosen == "piper":
            exe = shutil.which("piper.exe" if sys.platform == "win32" else "piper")
            if not exe:
                raise ValueError("Install the Piper ONNX CLI executable on PATH.")
            if voice_model is None or not voice_model.is_file() or voice_model.suffix.lower() != ".onnx":
                raise ValueError("Piper requires an existing .onnx voice model file (--voice-model).")
            length_scale = round(1.0 / float(speed), 3)
            proc = subprocess.run(
                [exe, "--model", str(voice_model.resolve()), "--output_file", str(staged), "--length_scale", str(length_scale)],
                input=cleaned,
                text=True,
                capture_output=True,
                timeout=180,
            )
            if proc.returncode != 0 or not staged.is_file():
                raise ValueError(f"Piper synthesis failed: {(proc.stderr or proc.stdout).strip()[:300]}")
        elif chosen == "espeak":
            exe = shutil.which("espeak-ng") or shutil.which("espeak")
            if not exe:
                raise ValueError("Install espeak-ng on PATH.")
            wpm = str(int(165 * float(speed)))
            proc = subprocess.run(
                [exe, "-v", language, "-s", wpm, "-w", str(staged), "--stdin"],
                input=cleaned,
                text=True,
                capture_output=True,
                timeout=120,
            )
            if proc.returncode != 0 or not staged.is_file():
                raise ValueError(f"espeak synthesis failed: {(proc.stderr or proc.stdout).strip()[:300]}")
        else:
            ps = shutil.which("powershell") or shutil.which("pwsh")
            if sys.platform != "win32" or not ps:
                raise ValueError("Windows SAPI TTS is only available on Windows with PowerShell.")
            rate = max(-10, min(10, int(round((float(speed) - 1.0) * 6))))
            env = os.environ.copy()
            env["IA_TTS_TEXT"] = cleaned
            env["IA_TTS_OUT"] = str(staged)
            env["IA_TTS_RATE"] = str(rate)
            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = [int]$env:IA_TTS_RATE; "
                "$s.SetOutputToWaveFile($env:IA_TTS_OUT); "
                "$s.Speak($env:IA_TTS_TEXT); "
                "$s.Dispose()"
            )
            proc = subprocess.run([ps, "-NoProfile", "-Command", script], env=env, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0 or not staged.is_file():
                raise ValueError(f"Windows SAPI synthesis failed: {(proc.stderr or proc.stdout).strip()[:300]}")

        _publish_no_overwrite(staged, out_path)
    return {
        "engine": chosen,
        "output": str(out_path),
        "bytes": out_path.stat().st_size,
        "characters": len(cleaned),
    }


def mux_video_audio(video_path: Path, audio_path: Path, output_mp4: Path) -> Path:
    """Combine a video MP4 and a local WAV narration track using ffmpeg without overwriting existing files."""
    ffmpeg = shutil.which("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if not ffmpeg:
        raise ValueError("Install ffmpeg on PATH to mux narration audio with video.")
    vid = video_path.expanduser().resolve()
    aud = audio_path.expanduser().resolve()
    out = output_mp4.expanduser().resolve()
    if not vid.is_file():
        raise ValueError(f"Video file not found: {vid}")
    if not aud.is_file():
        raise ValueError(f"Audio file not found: {aud}")
    if out.suffix.lower() != ".mp4":
        raise ValueError("Muxed output file must end with .mp4.")
    if out.exists():
        raise FileExistsError(f"Output file already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".mux-") as tmp:
        staged = Path(tmp) / "muxed.mp4"
        proc = subprocess.run(
            [
                ffmpeg, "-v", "error", "-y",
                "-i", str(vid), "-i", str(aud),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(staged),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0 or not staged.is_file():
            raise ValueError(f"ffmpeg mux failed: {proc.stderr.strip()[:300]}")
        _publish_no_overwrite(staged, out)
    return out
