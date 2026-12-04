# IA-Local-Community v0.2.0

## Highlights / Destaques

- **Local Web Studio (`web_ui.py` / `python community.py ui --open`):** zero-dependency loopback `127.0.0.1` web interface with per-session CSRF token, PT-BR/EN switcher, live GPU/service dashboard, ComfyUI queue/interrupt controls, API model manager, continuous image gallery with 1-click Img2Img/Video promotion, video preflight diagnostics, and offline tools tab.
- **Multi-GPU Hardware Optimizer (`hardware.py` / `python community.py hardware` & `setup`):** automatic detection and 6 VRAM tiers (`cpu`, `vram_4gb`, `vram_6gb`, `vram_8gb`, `vram_12gb`, `vram_16gb_plus`) across NVIDIA CUDA (including compute capability FP8/FP4 checks), AMD ROCm (`rocm-smi` / `amd-smi`), AMD/Intel Windows (64-bit Registry VRAM + DirectML), Intel Arc XPU, Apple Silicon MPS, and CPU-only. Supports `--auto-gpu` and `--checkpoint auto`.
- **Official Model APIs (`model_registry.py` / `python community.py models`):**
  - **Hugging Face Hub REST API v2:** search, inspect commit-pinned SHA-256 weight metadata, and download with license acceptance, 2 GiB reserve check, optional `HF_TOKEN`, and 32 MiB resumable range transfers.
  - **Ollama Local API:** GPU-fit curated catalog, streaming `/api/pull` (including `hf.co/<owner>/<repo>:<quant>` GGUF pulls), list, and delete.
  - **New lightweight pinned video packs (`modelpacks.json`):** `wan21-t2v-1.3b` (9.15 GiB, Apache-2.0) and `ltxv-2b-distilled-fp8` (8.96 GiB, 8-step distilled), both using 100% native ComfyUI nodes.
- **Continuous Image Generation & Video Fixes (`community.py`):**
  - Fixed Image #2+ VRAM cache trap (`torch_vram_free` accounting, offload argv awareness, and `/free` clearing), queue collisions (`--wait-queue`, `--count`), stale lockfile PID recovery, and opaque ComfyUI HTTP 400 errors.
  - Added continuous sequential generation (`--count`, `--seed-step`, `--prompts-file`), chained Img2Img continuity (`--chain`, `--upload-init`, `--denoise`), `VAEDecodeTiled`, custom aspect ratios, and optional MP4 assembly (`--make-video`).
  - Fixed MiniMax H3 workflow (`ref_images.ref_image_0` Autogrow key, `MiniMaxH3SigmaShift`, `17k+5` frame grid, `--clip-device cpu`, native `--loader unet` option) and added `wan`, `ltxv`, and universal `sequence` video backends with `/object_info` preflight checks.
- **Complete Bilingual Documentation:** added [GUIA-COMPLETO.md](GUIA-COMPLETO.md), [USER-GUIDE.md](USER-GUIDE.md), and [HARDWARE-GUIDE.md](HARDWARE-GUIDE.md).

## Validation Scope / Escopo de Validação

- Verified offline with an expanded unit test suite covering hardware profiles, Hugging Face & Ollama API clients, resumable checksummed downloads, continuous/chained image workflows, all four video backends, preflight diagnostics, Web Studio CSRF/routes, and release auditing.
- Live Windows hardware detection verified on NVIDIA RTX 3060 Ti (8 GB VRAM, CC 8.6). Headless self-checks passed for both `web_ui.py --validate-ui` and `demo_gui.py --validate-ui`.
- See [INTEGRATIONS.md](INTEGRATIONS.md) for the exact separation between live-hardware-validated v0.1.0 baselines and offline-tested v0.2.0 experimental workflows. Original code and documentation remain MIT-licensed; third-party terms are listed in [THIRD-PARTY.md](../THIRD-PARTY.md).
