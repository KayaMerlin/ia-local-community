"""Standardized anonymous multi-GPU community benchmark runner for IA-Local-Community v1.1."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import platform
import time
from typing import Any

import community
import hardware
import llm_client

ROOT = Path(__file__).resolve().parent


def run_benchmark(
    *,
    mode: str = "all",
    llm_model: str | None = None,
    llm_backend: str = "auto",
    checkpoint: str = "auto",
    image_size: int = 512,
    image_steps: int = 20,
    dry_run: bool = False,
    relay_vram: bool = True,
) -> dict[str, Any]:
    """Run an anonymous standardized local LLM and/or ComfyUI image benchmark."""
    if mode not in {"all", "llm", "image"}:
        raise ValueError("Benchmark mode must be 'all', 'llm', or 'image'.")

    profile = hardware.build_profile()
    gpu = profile.primary_gpu
    report: dict[str, Any] = {
        "schema_version": 1,
        "version": community.VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "hardware": {
            "tier": profile.tier,
            "gpu_name": gpu.name if gpu else "CPU-only",
            "vendor": gpu.vendor if gpu else "cpu",
            "backend": gpu.backend if gpu else "cpu",
            "vram_mib": gpu.vram_total_mib if gpu else 0,
            "ram_gib": round(profile.ram_total_mib / 1024, 1),
        },
        "dry_run": bool(dry_run),
        "llm": None,
        "image": None,
    }

    if dry_run:
        report["llm"] = {"status": "dry_run", "planned_backend": llm_backend, "planned_model": llm_model or "auto"}
        report["image"] = {"status": "dry_run", "planned_checkpoint": checkpoint, "size": image_size, "steps": image_steps}
        report["markdown"] = format_markdown(report)
        return report

    if mode in {"all", "llm"}:
        try:
            res = llm_client.chat(
                [{"role": "user", "content": "Explain local AI quantization in exactly 3 concise bullet points."}],
                model=llm_model,
                backend=llm_backend,
                temperature=0.2,
                max_tokens=160,
                relay_vram=relay_vram,
            )
            report["llm"] = {
                "status": "ok",
                "backend": res["backend"],
                "model": res["model"],
                "eval_count": res["eval_count"],
                "elapsed_seconds": res["elapsed_seconds"],
                "tokens_per_sec": res["tokens_per_sec"],
            }
        except (OSError, ValueError) as exc:
            report["llm"] = {"status": "skipped", "reason": str(exc)}

    if mode in {"all", "image"}:
        try:
            ckpt = community.resolve_checkpoint(checkpoint, profile=profile)
            started = time.monotonic()
            imgs = community.generate_images(
                ckpt,
                ["A red origami paper boat floating in a rain puddle, studio lighting"],
                count=1,
                seed=42,
                width=image_size,
                height=image_size,
                steps=image_steps,
                tiled_vae=bool(profile.image_defaults.get("tiled_vae")),
                relay_vram=relay_vram,
                wait_queue=True,
                wait_result=True,
                run_preflight=True,
            )
            report["image"] = {
                "status": "ok",
                "checkpoint": ckpt,
                "size": f"{image_size}x{image_size}",
                "steps": image_steps,
                "seconds": round(time.monotonic() - started, 3),
                "comfy_seconds": imgs[0].get("seconds", 0.0) if imgs else 0.0,
            }
        except (OSError, ValueError) as exc:
            report["image"] = {"status": "skipped", "reason": str(exc)}

    report["markdown"] = format_markdown(report)
    return report


def format_markdown(report: dict[str, Any]) -> str:
    """Format an anonymous Markdown snippet ready to paste into docs/VALIDATION.md."""
    hw = report["hardware"]
    llm = report.get("llm") or {}
    img = report.get("image") or {}
    llm_cell = (
        f"{llm.get('model')} — **{llm.get('tokens_per_sec')} tok/s** ({llm.get('elapsed_seconds')}s)"
        if llm.get("status") == "ok"
        else f"{llm.get('status', 'n/a')}"
    )
    img_cell = (
        f"{img.get('checkpoint')} {img.get('size')} ({img.get('steps')} steps) — **{img.get('seconds')}s**"
        if img.get("status") == "ok"
        else f"{img.get('status', 'n/a')}"
    )
    lines = [
        f"### Community Benchmark — IA-Local-Community v{report['version']} ({report['timestamp_utc']})",
        "",
        "| OS / Arch | GPU / Backend | VRAM / RAM | LLM Throughput | Image Render |",
        "| --- | --- | --- | --- | --- |",
        f"| {report['os']} ({report['arch']}) | {hw['gpu_name']} ({hw['vendor']}/{hw['backend']}) | {hw['vram_mib']} MiB / {hw['ram_gib']} GiB | {llm_cell} | {img_cell} |",
    ]
    return "\n".join(lines) + "\n"


def save_report(report: dict[str, Any], out_path: Path | str) -> Path:
    target = Path(out_path).expanduser().resolve()
    if target == ROOT or target.is_relative_to(ROOT):
        raise ValueError("Benchmark report destination must stay outside the repository checkout.")
    if target.exists():
        raise FileExistsError(f"Benchmark report already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report.get("markdown") or format_markdown(report), encoding="utf-8")
    return target
