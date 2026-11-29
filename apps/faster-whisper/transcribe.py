from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]
CUDA_LIBS = APP_DIR / "cuda-libs"
MODEL_DIR = ROOT / "data" / "faster-whisper" / "models"
OUTPUT_DIR = ROOT / "data" / "faster-whisper" / "output"

_dll_handles = []
if sys.platform == "win32" and CUDA_LIBS.exists():
    _dll_handles.append(os.add_dll_directory(str(CUDA_LIBS)))
    os.environ["PATH"] = f"{CUDA_LIBS}{os.pathsep}{os.environ.get('PATH', '')}"

os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))

from faster_whisper import WhisperModel  # noqa: E402


def timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcrição local acelerada com Faster-Whisper")
    parser.add_argument("input", type=Path, help="Arquivo de áudio ou vídeo")
    parser.add_argument("--model", default="small", help="Modelo Whisper (padrão: small)")
    parser.add_argument("--language", default=None, help="Idioma, por exemplo pt ou en; automático se omitido")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def load_model(model_name: str, requested_device: str) -> tuple[WhisperModel, str]:
    if requested_device == "cpu":
        return WhisperModel(model_name, device="cpu", compute_type="int8", download_root=str(MODEL_DIR)), "cpu"
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="int8_float16", download_root=str(MODEL_DIR))
        return model, "cuda"
    except (RuntimeError, OSError) as error:
        if requested_device == "cuda":
            raise
        print(f"CUDA indisponível ({error}). Usando CPU como contingência.", file=sys.stderr)
        return load_model(model_name, "cpu")


def transcribe_source(args, source):
    def collect(model):
        segments, info = model.transcribe(
            str(source), language=args.language, beam_size=5,
            vad_filter=True, word_timestamps=True,
        )
        return list(segments), info

    model, device = load_model(args.model, args.device)
    try:
        segments, info = collect(model)
    except RuntimeError as error:
        if args.device != "auto" or device != "cuda" or not any(
            part in str(error).casefold()
            for part in ("cuda", "cublas", "cudnn", "out of memory")
        ):
            raise
        print(f"CUDA falhou durante a transcrição ({error}). Tentando CPU.", file=sys.stderr)
    else:
        return segments, info, device
    del model
    model, device = load_model(args.model, "cpu")
    segments, info = collect(model)
    return segments, info, device

def main() -> int:
    args = parse_args()
    source = args.input.expanduser().resolve()
    if not source.is_file():
        print(f"Arquivo não encontrado: {source}", file=sys.stderr)
        return 2

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Transcrevendo {source.name} com {args.model}…")
    segments, info, device = transcribe_source(args, source)
    print(f"Transcrição concluída em {device.upper()}.")
    stem = source.stem
    text_path = args.output_dir / f"{stem}.txt"
    srt_path = args.output_dir / f"{stem}.srt"
    json_path = args.output_dir / f"{stem}.json"

    text_path.write_text("\n".join(segment.text.strip() for segment in segments) + "\n", encoding="utf-8")
    with srt_path.open("w", encoding="utf-8") as output:
        for index, segment in enumerate(segments, start=1):
            output.write(f"{index}\n{timestamp(segment.start)} --> {timestamp(segment.end)}\n")
            output.write(f"{segment.text.strip()}\n\n")

    payload = {
        "source": source.name,
        "model": args.model,
        "device": device,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "segments": [
            {"start": segment.start, "end": segment.end, "text": segment.text.strip()}
            for segment in segments
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Idioma: {info.language} ({info.language_probability:.1%})")
    print(f"Texto: {text_path}")
    print(f"Legendas: {srt_path}")
    print(f"Dados: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
