# IA-Local-Community v1.0.0

First stable major release of **IA-Local-Community**: a zero-required-dependency, loopback-only local AI orchestrator, multi-GPU optimizer, Web Studio, model registry client, and composable pipeline toolkit for Ollama, OpenAI-compatible local servers, and ComfyUI.

## What Is New in v1.0.0 / Novidades da v1.0.0

- **Persistent External User Configuration (`config_store.py` & `community.py config`):**
  - Save loopback service URLs, external `models_dir`, `history_db`, default language (`pt-BR`/`en`), LLM backend, quality preset, `relay_vram`, GPU index, and Web Studio port outside the repository with atomic writes.
  - Deterministic precedence: `CLI flag > environment variable > config.json > safe default`. Explicitly refuses non-loopback URLs, repo-internal paths, and secret/token keys (`HF_TOKEN` stays env-only).
  - Full `config show|set|unset|reset|path|export|import` CLI plus **Tab 8 (Config & Profile)** in Web Studio.
- **Live Streaming Chat via SSE/NDJSON (`llm_client.stream_chat` + `/api/llm/chat/stream` + `chat --stream`):**
  - Real-time token-by-token streaming for both **Ollama** (`/api/chat` NDJSON) and **OpenAI-compatible loopback servers** (`/v1/chat/completions` SSE, e.g., `llama-server`, LM Studio, vLLM), plus automatic backend detection (`--backend auto`), live `tokens/s` telemetry, **Stop** button (`AbortController`), and `.md` chat export in Web Studio.
- **Curated Creative Style & Quality Presets (`presets.py` & `community.py presets`):**
  - 8 curated creative presets (`cinematic`, `photoreal`, `anime`, `concept-art`, `product-studio`, `isometric-3d`, `noir-documentary`, `watercolor`) + 3 hardware/speed quality tiers (`fast-draft`, `balanced`, `high-detail`), integrated across CLI (`--preset`, `--quality`) and Web Studio without overriding explicit user parameters.
- **Native ComfyUI ControlNet, Inpainting & Upscaling (`community.py`):**
  - **ControlNet** (`--controlnet`, `--control-image`/`--upload-control`, `--control-strength`) via verified native `ControlNetLoader` + `ControlNetApplyAdvanced` plus commit-pinned verified pack **`sd15-controlnet-canny`** (`control_v11p_sd15_canny_fp16.safetensors`, SHA-256 verified) in `modelpacks.json`.
  - **Inpainting** (`--mask-image`/`--upload-mask`, `--mask-channel red|alpha`, `--grow-mask-by`) via verified native `LoadImageMask` + `VAEEncodeForInpaint`.
  - **Upscaling** (`community.py upscale` + `/api/image/upscale` + `pipeline upscale-batch`) via verified native `UpscaleModelLoader` + `ImageUpscaleWithModel` or zero-download `ImageScaleBy` (`lanczos`/`bicubic`), with ComfyUI `/object_info` auto-discovery and preflight validation.
- **Narrated Storyboard Pipeline with Automatic FFmpeg Mux (`pipelines.py`):**
  - `pipeline storyboard-to-video --narrate "..." --output-dir ...` synthesizes local TTS narration (`Piper`/`espeak-ng`/`Windows SAPI`) and automatically muxes audio + MP4 when `ffmpeg` is available.
- **SQLite History v1.0 (`history_store.py`):**
  - Idempotent non-destructive schema migration from `v0.3.0` adding **favorites (`★`)**, **tags**, **notes**, and direct **JSON/CSV export** (`community.py history favorite|tag|export` and `/api/history/export`).
- **Machine-Readable Diagnostics & Disk Space Checks (`community.py doctor --json`, `model_registry.check_disk_space`):**
  - Full readiness score (`0–100`), hardware profile, disk free-space telemetry, loopback services, executables, optional packages, and actionable next steps — also displayed on the Web Studio Dashboard.
- **Installable Console Scripts (`setup.py`):**
  - Optional `pip install -e .` (zero required dependencies) exposes `ia-local` and `ia-local-ui` console commands globally, while `python community.py ...` continues working directly from a plain clone.
- **Windows HTTP 403 Hardening & Stability Contract (`docs/STABILITY.md`):**
  - Drains small POST bodies before returning `403` in `web_ui.py` to prevent Windows TCP `WinError 10053` resets on rejected CSRF requests, and formalizes SemVer `1.x` compatibility guarantees in [STABILITY.md](STABILITY.md).

## Validation Summary / Resumo de Validação

- **101+ offline and loopback unit/integration tests** passing across `windows-latest` and `ubuntu-latest` on Python `3.11` and `3.12`.
- Headless UI self-checks (`web_ui.py --validate-ui`, `demo_gui.py --validate-ui`), chat benchmark input validation (16 cases), and clean `git archive` publication audit (`0 findings`).
- Live hardware measurements remain transparently distinguished from offline-tested experimental backends in [INTEGRATIONS.md](INTEGRATIONS.md) and [VALIDATION.md](VALIDATION.md).
