# Complete User Guide — IA-Local-Community

[Guia Completo em Português](GUIA-COMPLETO.md) · [Multi-GPU Hardware Guide](HARDWARE-GUIDE.md) · [Stability Matrix](INTEGRATIONS.md) · [English README](../README.md)

This guide walks through installation, multi-GPU optimization (NVIDIA, AMD, Intel, Apple Silicon, CPU), easy model downloads via official APIs (Ollama & Hugging Face Hub), single and continuous/chained image generation, and multi-backend local video generation with ComfyUI.

---

## 1. Quick Setup

### Prerequisites
- **Python 3.11 or 3.12** (recommended for all optional dependency locks).
- **Optional external services** (install only what you need):
  - **Ollama** (`https://ollama.com`) — local LLM server and `/api/pull` model downloader.
  - **ComfyUI** (`https://github.com/Comfy-Org/ComfyUI`) — image, continuous sequence, and video rendering.
  - **OpenCode** — coding agent backed by local Ollama.
  - **n8n** / **Stirling PDF** — optional local automation and PDF tools.

### First-run steps

1. Create and activate a virtual environment:
   ```text
   python -m venv .venv
   ```
   - **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
   - **Linux / macOS:** `source .venv/bin/activate`

2. Run the guided setup & hardware check:
   ```text
   python community.py setup
   ```

3. Launch the **Local Web Studio** (zero extra packages, strictly bound to `127.0.0.1`):
   ```text
   python community.py ui --open
   ```
   Or launch the lightweight desktop Tk helper:
   ```text
   python community.py gui
   ```

4. Install optional module dependencies only if you need them:
   - Speech-to-text (Faster-Whisper): `python -m pip install --require-hashes -r locks/stt.txt`
   - Offline PDF merge (pypdf): `python -m pip install --require-hashes -r locks/pdf.txt`
   - Resource measurement: `python -m pip install --require-hashes -r locks/bench.txt`

---

## 2. Multi-GPU Hardware Optimization

Detect your GPU vendor (**NVIDIA CUDA**, **AMD ROCm / DirectML**, **Intel Arc XPU**, **Apple Silicon MPS**, or **CPU**), VRAM, and RAM and print tailored flags:

```text
python community.py hardware
python community.py hardware --json
```

See [HARDWARE-GUIDE.md](HARDWARE-GUIDE.md) for the complete vendor matrix, VRAM tiers (4 GB / 6 GB / 8 GB / 12 GB / 16+ GB / CPU), ComfyUI launch flags, and Ollama memory variables.

---

## 3. Easy Model Downloads via Official APIs

### 3.1 Ollama Local API (Library tags & Hugging Face `hf.co` GGUFs)

```text
python community.py models ollama-catalog
python community.py models ollama-pull qwen3:4b
python community.py models ollama-pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M
python community.py models ollama-list
python community.py models ollama-delete qwen3:4b
```

### 3.2 Hugging Face Hub REST API v2 (Checkpoints, Diffusion, VAE, Text Encoders, LoRAs)

```text
python community.py models search-hf "wan 2.1" --kind video
python community.py models inspect-hf Comfy-Org/Wan-2.1
python community.py models download-hf Comfy-Org/Wan-2.1 split_files/vae/wan_2.1_vae.safetensors --store MODELS_DIR --accept-license
```

- Every download resolves the exact 40-char commit revision and LFS SHA-256 digest from Hugging Face metadata, checks free disk space (+2 GiB reserve), supports resumable 32 MiB chunk transfers, and verifies SHA-256 before publishing the final file.
- For gated repositories or higher rate limits, set the `HF_TOKEN` environment variable in your shell (never commit tokens).

### 3.3 Curated Pinned Model Packs (`modelpacks.py`)

```text
python modelpacks.py list
python modelpacks.py plan wan21-t2v-1.3b --store MODELS_DIR
python modelpacks.py install wan21-t2v-1.3b --store MODELS_DIR --accept-license --allow-experimental
python modelpacks.py verify wan21-t2v-1.3b --store MODELS_DIR
```

---

## 4. Single, Continuous, and Chained Image Generation

### Single image
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "A red origami boat floating in a puddle" --width 512 --height 512 --wait
```

### Continuous series (`--count N`)
Generates N images sequentially with automatic seed increments, queue waiting, and PyTorch VRAM cache clearing between frames:
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Cyberpunk alley in the rain" --count 4 --seed 100 --free-vram --tiled-vae --wait
```

### Continuous chained Img2Img (`--chain`)
Each output frame is automatically fetched from ComfyUI `/view`, uploaded via `/upload/image`, and passed into the next frame with `--denoise` for visual continuity:
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "A paper boat sailing down a misty river" --count 6 --chain --denoise 0.50 --free-vram --tiled-vae --wait
```

### Multi-prompt storyboard + automatic MP4 export
Put one prompt per line in `scenes.txt`:
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompts-file scenes.txt --chain --denoise 0.55 --make-video --fps 8 --save-dir ./frames --wait
```

---

## 5. Multi-Backend Video Generation & Preflight

Always run `--preflight-only` first to verify that ComfyUI has every required node and weight installed:

### Backend 1: Universal SD Frame Sequence (works on 4 GB GPUs & CPU)
```text
python community.py video --backend sequence --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "A red paper boat floating in gentle rain" --frames 12 --width 512 --height 320 --fps 8
```

### Backend 2: Wan 2.1 1.3B (6–12 GB GPUs, Apache-2.0, native ComfyUI nodes)
```text
python community.py video --backend wan --prompt "A red paper boat drifting across a puddle" --preflight-only
python community.py video --backend wan --allow-experimental --prompt "A red paper boat drifting across a puddle" --width 640 --height 384 --frames 33 --steps 20 --clip-device cpu --tiled-vae --measure
```

### Backend 3: LTX-Video 2B Distilled (fast 8-step video, 6–8 GB+ GPUs, native nodes)
```text
python community.py video --backend ltxv --allow-experimental --prompt "Ocean waves at sunrise, cinematic motion" --width 512 --height 320 --frames 25 --steps 8 --clip-device cpu --tiled-vae --measure
```

### Backend 4: MiniMax H3 Audio+Video (fixed graph, 12+ GB VRAM / 32 GB RAM)
Includes the fixed `ref_images.ref_image_0` Autogrow input key, `MiniMaxH3SigmaShift`, automatic `17k + 5` frame alignment, and optional `--loader unet` for native `.safetensors` weights:
```text
python community.py video --backend minimax-h3 --allow-experimental --prompt "A red paper boat on water with rain sound" --upload-reference boat.png --clip-device cpu --tiled-vae --measure
```

---

## 6. Advanced Features (v0.3.0)

### 6.1 VRAM Relay Mode (Ollama ↔ ComfyUI)
Pass `--relay-vram` (or keep it checked in Web Studio) on 4–8 GB GPUs: Ollama models are automatically unloaded (`keep_alive: 0`) before ComfyUI renders, and ComfyUI VRAM is freed (`/free`) before local LLM chat or prompt enhancement.

### 6.2 Local Chat, Prompt Enhancer & OpenAI-Compatible Loopback Backends
```text
python community.py chat "Explain GGUF quantization in 3 bullets" --relay-vram
python community.py enhance-prompt "red paper boat in rain" --mode image --style cinematic
```
Point `IA_OPENAI_URL` (default `http://127.0.0.1:8081`) at `llama-server`, LM Studio, or vLLM and pass `--backend openai`.

### 6.3 LoRAs, Identity Anchor Continuity & Flux / SD3.5 GGUF
```text
python community.py image --checkpoint auto --auto-gpu --prompt "Paper boat sailing" --lora style.safetensors:0.8 --count 6 --chain --anchor-first --anchor-interval 3 --relay-vram --wait
python community.py flux-image --unet flux1-dev-Q4_K_S.gguf --loader gguf --prompt "Paper boat at twilight" --clip-device cpu --tiled-vae --relay-vram --wait
```

### 6.4 Import Any ComfyUI API Workflow JSON
Export with ComfyUI Dev Mode **Export (API)**, then inspect, preflight, override, and execute:
```text
python community.py workflow flow_api.json --inspect
python community.py workflow flow_api.json --set 2.text="New prompt" --set 5.seed=123 --relay-vram --wait
```

### 6.5 Composable Pipelines, Offline Docs Q&A (RAG), Lightweight TTS & SQLite History
```text
python community.py pipeline storyboard-to-video "A paper boat sailing through a rainy city" --frames 4
python community.py pipeline audio-to-summary lecture.wav --language en
python community.py docs-qa "Which ComfyUI flags fit a 6 GB GPU?" ./docs
python community.py speak "Hello from local narration." --output voice.wav --engine auto
python community.py history list --favorites
python community.py history export --format csv --out ./history.csv
```

### 6.6 v1.0.0 Studio Features: Persistent Config, Presets, Streaming Chat, ControlNet, Inpainting & Upscale
```text
python community.py config show
python community.py config set language en
python community.py presets
python community.py chat "Explain GGUF quantization in 3 bullets" --stream --relay-vram
python community.py image --checkpoint auto --preset cinematic --quality balanced --prompt "Paper boat in rain" --wait
python community.py image --checkpoint auto --prompt "Paper boat" --controlnet control_v11p_sd15_canny_fp16.safetensors --upload-control edges.png --wait
python community.py image --checkpoint auto --prompt "Golden boat" --upload-init base.png --upload-mask mask.png --denoise 0.75 --wait
python community.py upscale ./image.png --scale 2.0 --out ./image_2x.png
python community.py doctor --json
```
Optional editable install (`python -m pip install -e . --no-build-isolation`) exposes `ia-local` and `ia-local-ui` console commands with zero required external packages. See [STABILITY.md](STABILITY.md) for `1.x` compatibility guarantees.

### 6.7 v1.1.0 Hybrid Cloud (BYOK), Multimodal Vision, Canvas Mask Painter, Hybrid RAG, OpenAI Gateway & Benchmark
```text
python community.py cloud providers
python community.py chat "Compare Flux and SDXL" --cloud-provider openrouter --allow-cloud --stream
python community.py cloud image --provider huggingface --allow-cloud --prompt "Paper boat at twilight" --out ./flux.png
python community.py cloud usage
python community.py vision ./photo.png --task reverse-prompt
python community.py docs-qa "How to avoid VRAM OOM?" ./docs --hybrid-embeddings
python community.py benchmark --dry-run
```
- Cloud APIs stay strictly disabled unless `--allow-cloud` is passed (and `--allow-cloud-docs` for document excerpts). API keys are read exclusively from environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN`) and are never written to `config.json`.
- In Web Studio, paint inpainting masks directly in the HTML5 Canvas editor (Tab 4), compare any two renders with the interactive Before/After slider (Tab 7), or point local OpenAI-compatible clients at `http://127.0.0.1:8765/v1` using your session Bearer token.

---

## 7. Troubleshooting

- **"VRAM below the preflight target" on image #2:** ComfyUI caches weights in VRAM after image #1. Pass `--free-vram` and `--tiled-vae` (default in continuous mode and Web Studio) or start ComfyUI with `--lowvram`.
- **"ComfyUI is busy":** Pass `--wait-queue` or use `--count N` so frames queue cleanly one by one.
- **ComfyUI HTTP 400 errors:** `community.py` now decodes and prints ComfyUI's exact `error.message` and `node_errors`. Run `--preflight` / `--preflight-only` to see missing nodes or model filenames.
- **MiniMax H3 GGUF load error (`Unexpected architecture type`):** Standard upstream `ComfyUI-GGUF` does not include `minimax` in `IMG_ARCH_LIST`. Use a MiniMax-capable GGUF fork, use `--loader unet` with safetensors weights, or switch to `--backend wan` or `--backend ltxv`.
- **Interrupted downloads:** Large transfers resume automatically in 32 MiB blocks on retry and validate full SHA-256 before publishing.
