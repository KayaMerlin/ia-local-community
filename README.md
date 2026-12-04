# IA-Local-Community

[Português (Brasil)](README.pt-BR.md) · [Complete Guide](docs/USER-GUIDE.md) · [Multi-GPU Guide](docs/HARDWARE-GUIDE.md) · [Stability v1.0](docs/STABILITY.md) · [Demo](docs/demo/README.md) · [Measured results](docs/VALIDATION.md) · [Licensing](COPYRIGHT.md) · [Roadmap](ROADMAP.md)

A modular, loopback-only toolbox for running AI workflows locally: coding agents, single & continuous/chained image generation, multi-backend local video, easy model downloads via official APIs (Ollama & Hugging Face Hub), transcription, PDFs, and local automation. Install only the modules you need; model weights stay outside this checkout.

**Validated scope:** On Windows, we validated file reading through an OpenCode tool call backed by Ollama, 512×512 SD 1.5 FP16 image generation on an RTX 3060 Ti (8 GB VRAM), CPU transcription, and offline PDF merging. The **Local Web Studio**, **multi-GPU hardware optimizer**, **Hugging Face & Ollama model APIs**, **continuous/chained image generation**, and **multi-backend video workflows (Wan 2.1, LTX-Video, SD Frame Sequence, and fixed MiniMax H3)** are covered by offline unit tests; live GPU validation status is tracked transparently in the [integration matrix](docs/INTEGRATIONS.md).

### Start in 2 commands (v1.1.0)

1. Inspect your GPU/RAM, disk space, local services, and tailored optimization flags (or run `doctor --json`):
   ```text
   python community.py setup
   ```
2. Launch the **Local Web Studio v1.1** (8 tabs, HTML5 Canvas mask painter, Before/After slider, Multimodal Vision, opt-in BYOK Cloud, and local OpenAI `/v1` gateway — zero extra packages, strictly bound to `127.0.0.1`):
   ```text
   python community.py ui --open
   ```
   Optionally install global console commands `ia-local` and `ia-local-ui` (zero required deps) via `python -m pip install -e . --no-build-isolation` — or open the lightweight Tk helper (`python community.py gui`).

![IA-Local-Community command preview](docs/demo/community-overview.jpg)

## Install only the modules you need

Use Python 3.11 or 3.12. Create a virtual environment with `python -m venv .venv` and activate it (`.venv\Scripts\Activate.ps1` on Windows PowerShell, `source .venv/bin/activate` on Linux/macOS).

Run `python community.py doctor` or `python community.py hardware` to detect NVIDIA CUDA, AMD ROCm/DirectML, Intel Arc XPU, Apple Silicon MPS, or CPU-only setups and get exact ComfyUI and Ollama tuning flags. Install optional locked dependencies only for the modules you use (`locks/stt.txt`, `locks/pdf.txt`, `locks/bench.txt`).

- **Easy Model Downloads (Official APIs):**
  - **Ollama API:** `python community.py models ollama-catalog` and `python community.py models ollama-pull qwen3:4b` (also supports `hf.co/owner/repo:Q4_K_M`).
  - **Hugging Face Hub REST API v2:** `python community.py models search-hf "wan 2.1" --kind video`, `inspect-hf`, and `download-hf` with commit-pinned URLs, resumable range downloads, and SHA-256 verification.
- **Coding:** Install OpenCode and Ollama. Pull a model with `python community.py models ollama-pull qwen3:1.7b` and launch `python community.py code ./project --model qwen3:1.7b`.
- **Persistent Config & Curated Presets (v1.0):** `python community.py config show` / `config set language en` (stored outside the repo without secrets) and `python community.py presets` (8 creative styles + 3 quality tiers).
- **Live Streaming Local Chat (SSE/NDJSON), Opt-in BYOK Cloud Hybrid, Vision & OpenAI Gateway (`/v1`):**
  - 100% offline by default: `python community.py chat "Explain..." --stream --relay-vram` and `python community.py enhance-prompt "paper boat in rain" --mode image`.
  - **Opt-in BYOK Cloud Hybrid:** pass `--allow-cloud --cloud-provider openrouter|openai|groq|deepseek|gemini|anthropic` (API keys read **only** from shell env vars — never written to `config.json`), inspect spend with `python community.py cloud usage`, or run cloud images via HF Inference (`FLUX.1-schnell`) / OpenAI with `python community.py cloud image --allow-cloud --prompt "..." --out out.png`.
  - **Multimodal Vision (Reverse Prompt / OCR / Describe):** `python community.py vision image.png --task reverse-prompt` (local Ollama vision models or opt-in cloud).
  - **Local OpenAI Gateway:** point VS Code, Continue, or Obsidian at `http://127.0.0.1:8765/v1` using your session Bearer token to gain automatic **VRAM Relay**.
- **Hybrid RAG & Multi-GPU Community Benchmark:** `python community.py docs-qa "Question?" ./docs --hybrid-embeddings` (BM25 + local Ollama `nomic-embed-text` embeddings with cloud privacy shield) and `python community.py benchmark --dry-run`.
- **Images, Presets, Continuous Chains, LoRAs, ControlNet, Inpainting, Upscale & Flux:**
  - Preset + Anchored chained Img2Img + LoRA: `python community.py image --checkpoint auto --preset cinematic --quality balanced --prompt "A paper boat sailing" --lora style.safetensors:0.8 --count 6 --chain --anchor-first --relay-vram --wait`
  - Native ControlNet & Inpainting: `--controlnet control_v11p_sd15_canny_fp16.safetensors --upload-control edges.png` and `--upload-init base.png --upload-mask mask.png`
  - Local 2x/4x Upscaling (ESRGAN model or zero-download Lanczos): `python community.py upscale image.png --scale 2.0 --out image_2x.png`
  - Flux / SD3.5 GGUF or FP8: `python community.py flux-image --unet flux1-dev-Q4_K_S.gguf --loader gguf --prompt "Paper boat at twilight" --relay-vram --wait`
  - Import & run any ComfyUI API JSON workflow: `python community.py workflow flow_api.json --inspect` or `--set 2.text="new prompt" --wait`.
- **Local Video (Multi-Backend + Preflight + Live WebSocket Progress):**
  - Universal (any 4 GB+ GPU or CPU): `python community.py video --backend sequence --prompt "A red paper boat in rain" --frames 12`
  - Lightweight native ComfyUI (6–12 GB): `python community.py video --backend wan --auto-gpu --allow-experimental --relay-vram --prompt "..." --measure` (or `--backend ltxv`).
  - MiniMax H3 AV (fixed `ref_images.ref_image_0` & `MiniMaxH3SigmaShift`, 12+ GB): `python community.py video --backend minimax-h3 --allow-experimental --prompt "..." --measure`.
- **Pipelines, Offline Docs Q&A (RAG) & SQLite History v1.0:**
  - 1-command Storyboard → MP4 (with optional TTS narration + FFmpeg mux): `python community.py pipeline storyboard-to-video "A paper boat in rain" --frames 4 --narrate "Once upon a time..." --output-dir ./out`
  - Batch upscaling: `python community.py pipeline upscale-batch img1.png img2.png --scale 2.0 --output-dir ./upscaled`
  - Grounded Q&A over local `.txt`/`.md`/`.pdf` files: `python community.py docs-qa "What are the requirements?" ./docs`
  - Persistent local history with favorites, tags & export: `python community.py history list --favorites` and `python community.py history export --format csv --out ./history.csv`.
- **Advisory-Free Lightweight TTS:** `python community.py speak "Hello!" --output voice.wav --engine auto` (Piper ONNX CLI, `espeak-ng`, or Windows SAPI + optional `--mux-video`). Legacy Chatterbox (`narrate`) remains on hold per [SECURITY.md](SECURITY.md).
- **Transcription:** `python community.py transcribe audio.wav --model small --device auto --language en` (or `python community.py pipeline audio-to-summary audio.wav`).
- **Automation & PDFs:** `python community.py automation my-flow data.json` and `python community.py pdf-merge merged.pdf first.pdf second.pdf`.

Override loopback URLs with `IA_OLLAMA_URL`, `IA_OPENAI_URL`, `IA_COMFYUI_URL`, `IA_N8N_URL`, `IA_PDF_URL`, and `IA_VOICE_URL`. Set `HF_TOKEN` only in your shell environment when accessing gated Hugging Face repos.

## Models and hardware

Run `python modelpacks.py list` and `python modelpacks.py plan sd15-base --store MODELS_DIR`. After reviewing terms, install with resumable downloads and SHA-256 verification: `python modelpacks.py install sd15-base --store MODELS_DIR --accept-license` (add `--allow-experimental` for experimental video packs `wan21-t2v-1.3b`, `ltxv-2b-distilled-fp8`, and `minimax-h3-singularity-v2-q3`).

Read the full walkthrough and troubleshooting guide in **[docs/USER-GUIDE.md](docs/USER-GUIDE.md)** and **[docs/HARDWARE-GUIDE.md](docs/HARDWARE-GUIDE.md)**.

## Repeatable validation

- `python -B -m unittest discover -s tests -v` runs the offline test suite.
- `python -B web_ui.py --validate-ui` and `python -B demo_gui.py --validate-ui` validate both UIs headless.
- `python -B audit_release.py` and `python -B tools/ci_audit.py` scan for publication policy compliance.
- `python -B tests/chat-benchmark-qwen35/run_chat_benchmark.py --validate-only` validates all 16 chat benchmark cases.

[MIT License](LICENSE) for original code and documentation. See the [v1.0 stability contract](docs/STABILITY.md), [third-party terms](THIRD-PARTY.md), and the [v1.1.0 release notes](docs/RELEASE-v1.1.0.md).
