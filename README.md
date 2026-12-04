# IA-Local-Community

[Português (Brasil)](README.pt-BR.md) · [Complete Guide](docs/USER-GUIDE.md) · [Multi-GPU Guide](docs/HARDWARE-GUIDE.md) · [Demo](docs/demo/README.md) · [Measured results](docs/VALIDATION.md) · [Licensing](COPYRIGHT.md) · [Roadmap](ROADMAP.md)

A modular, loopback-only toolbox for running AI workflows locally: coding agents, single & continuous/chained image generation, multi-backend local video, easy model downloads via official APIs (Ollama & Hugging Face Hub), transcription, PDFs, and local automation. Install only the modules you need; model weights stay outside this checkout.

**Validated scope:** On Windows, we validated file reading through an OpenCode tool call backed by Ollama, 512×512 SD 1.5 FP16 image generation on an RTX 3060 Ti (8 GB VRAM), CPU transcription, and offline PDF merging. The **Local Web Studio**, **multi-GPU hardware optimizer**, **Hugging Face & Ollama model APIs**, **continuous/chained image generation**, and **multi-backend video workflows (Wan 2.1, LTX-Video, SD Frame Sequence, and fixed MiniMax H3)** are covered by offline unit tests; live GPU validation status is tracked transparently in the [integration matrix](docs/INTEGRATIONS.md).

### Start in 2 commands

1. Inspect your GPU/RAM, local services, and tailored optimization flags:
   ```text
   python community.py setup
   ```
2. Launch the **Local Web Studio** (zero extra packages, strictly bound to `127.0.0.1`):
   ```text
   python community.py ui --open
   ```
   Or open the lightweight Tk helper (`python community.py gui` or `python demo_gui.py`).

![IA-Local-Community command preview](docs/demo/community-overview.jpg)

## Install only the modules you need

Use Python 3.11 or 3.12. Create a virtual environment with `python -m venv .venv` and activate it (`.venv\Scripts\Activate.ps1` on Windows PowerShell, `source .venv/bin/activate` on Linux/macOS).

Run `python community.py doctor` or `python community.py hardware` to detect NVIDIA CUDA, AMD ROCm/DirectML, Intel Arc XPU, Apple Silicon MPS, or CPU-only setups and get exact ComfyUI and Ollama tuning flags. Install optional locked dependencies only for the modules you use (`locks/stt.txt`, `locks/pdf.txt`, `locks/bench.txt`).

- **Easy Model Downloads (Official APIs):**
  - **Ollama API:** `python community.py models ollama-catalog` and `python community.py models ollama-pull qwen3:4b` (also supports `hf.co/owner/repo:Q4_K_M`).
  - **Hugging Face Hub REST API v2:** `python community.py models search-hf "wan 2.1" --kind video`, `inspect-hf`, and `download-hf` with commit-pinned URLs, resumable range downloads, and SHA-256 verification.
- **Coding:** Install OpenCode and Ollama. Pull a model with `python community.py models ollama-pull qwen3:1.7b` and launch `python community.py code ./project --model qwen3:1.7b`.
- **Local Chat, Prompt Enhancer & VRAM Relay:** `python community.py chat "Explain..." --relay-vram` and `python community.py enhance-prompt "paper boat in rain" --mode image` (supports Ollama via `IA_OLLAMA_URL` and OpenAI-compatible loopback servers such as `llama-server` / LM Studio via `IA_OPENAI_URL`).
- **Images, Continuous Chains, LoRAs, Identity Anchor & Flux:**
  - Anchored chained Img2Img + LoRA: `python community.py image --checkpoint auto --auto-gpu --prompt "A paper boat sailing" --lora style.safetensors:0.8 --count 6 --chain --anchor-first --relay-vram --wait`
  - Flux / SD3.5 GGUF or FP8: `python community.py flux-image --unet flux1-dev-Q4_K_S.gguf --loader gguf --prompt "Paper boat at twilight" --relay-vram --wait`
  - Import & run any ComfyUI API JSON workflow: `python community.py workflow flow_api.json --inspect` or `--set 2.text="new prompt" --wait`.
- **Local Video (Multi-Backend + Preflight + Live WebSocket Progress):**
  - Universal (any 4 GB+ GPU or CPU): `python community.py video --backend sequence --prompt "A red paper boat in rain" --frames 12`
  - Lightweight native ComfyUI (6–12 GB): `python community.py video --backend wan --auto-gpu --allow-experimental --relay-vram --prompt "..." --measure` (or `--backend ltxv`).
  - MiniMax H3 AV (fixed `ref_images.ref_image_0` & `MiniMaxH3SigmaShift`, 12+ GB): `python community.py video --backend minimax-h3 --allow-experimental --prompt "..." --measure`.
- **Pipelines, Offline Docs Q&A (RAG) & SQLite History:**
  - 1-command Storyboard → MP4: `python community.py pipeline storyboard-to-video "A paper boat in rain" --frames 4`
  - Grounded Q&A over local `.txt`/`.md`/`.pdf` files: `python community.py docs-qa "What are the requirements?" ./docs`
  - Persistent local history: `python community.py history list` (stored outside the repo via `IA_HISTORY_DB`).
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

[MIT License](LICENSE) for original code and documentation. See [third-party terms](THIRD-PARTY.md) and the [v0.3.0 release notes](docs/RELEASE-v0.3.0.md).
