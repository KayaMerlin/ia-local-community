# IA-Local-Community v0.3.0

## Highlights / Destaques

- **VRAM Relay Mode (`--relay-vram` / Modo Revezamento de VRAM):** automatically unloads Ollama models (`keep_alive: 0`) before ComfyUI image/video runs and frees ComfyUI VRAM (`/free`) before local LLM calls — making 4–8 GB GPUs switch smoothly between LLMs and image/video rendering without manual restarts.
- **Local Chat, Multi-Backend LLM & Prompt Enhancer (`llm_client.py`):**
  - Supports **Ollama** (`IA_OLLAMA_URL`) and any **OpenAI-compatible loopback server** (`IA_OPENAI_URL`, e.g. `llama.cpp` `llama-server`, LM Studio, vLLM — great for Vulkan on AMD/Intel GPUs).
  - Built-in **Chat & Prompt AI** tab in Web Studio plus **✨ Enhance** buttons inside Image & Video forms (expands PT-BR/EN ideas into optimized English positive/negative prompts) and `community.py chat` / `enhance-prompt`.
- **Live ComfyUI Step Progress via WebSocket (`comfy_ws.py`):** zero-dependency RFC 6455 loopback WebSocket client streaming live step counts (`Step 12/20`) into the Web Studio with transparent `/history` fallback.
- **LoRA Chaining, Identity Anchor Continuity & Flux/SD3.5 Support (`community.py`):**
  - Repeatable `--lora name.safetensors[:strength[:clip_strength]]` (`LoraLoader` / `LoraLoaderModelOnly`) + LoRA auto-discovery in Web Studio.
  - Periodic **Identity Anchor** (`--anchor-first`, `--anchor-image`, `--anchor-interval`) to prevent drift in long continuous Img2Img sequences.
  - Native **Flux / SD3.5 GGUF & FP8** workflow (`community.py flux-image` + Web Studio Flux panel) using `DualCLIPLoader`, `FluxGuidance`, `EmptySD3LatentImage`, and `VAEDecodeTiled`.
- **ComfyUI API Workflow Importer (`workflows.py`):** paste or load any ComfyUI API-format `.json` workflow (`community.py workflow` or Web Studio Tab 6), auto-extract editable prompts/seeds/models/resolutions into a form, preflight against `/object_info`, override cleanly, and run.
- **Persistent SQLite History & Side-by-Side Comparison (`history_store.py`):** local SQLite database stored outside the repository (`IA_HISTORY_DB`), supporting search, 1-click parameter cloning, and side-by-side image comparison in Web Studio.
- **Offline Document Q&A / Light RAG (`history_store.py` / `community.py docs-qa`):** zero-vector-DB pure-Python BM25 retrieval over local `.txt`, `.md`, `.csv`, `.json`, `.py`, and `.pdf` files answered strictly by your local LLM.
- **Advisory-Free Lightweight Local Narration (`tts_local.py` / `community.py speak`):** optional Piper ONNX CLI, `espeak-ng`, or Windows SAPI WAV synthesis + optional FFmpeg MP4 audio muxing (keeping legacy Chatterbox held separately per `SECURITY.md`).
- **Composable Local Pipelines (`pipelines.py` / `community.py pipeline`):** 1-click `storyboard-to-video` (Idea → LLM storyboard → VRAM Relay → Anchored Chained Img2Img → MP4), `audio-to-summary` (Whisper → LLM chapters), and JSON recipe runner.

## Validation Scope / Escopo de Validação

- Verified offline with an expanded unit suite covering every v0.1.0, v0.2.0, and v0.3.0 module (including live loopback RFC 6455 WebSocket handshake/streaming, SQLite history & BM25 RAG, Piper TTS & no-overwrite protection, LoRA/Flux/Workflow graphs, VRAM relay, and locked `pypdf` integration).
- Live hardware validation status for new experimental workflows remains honestly separated in [INTEGRATIONS.md](INTEGRATIONS.md). Original code and documentation remain MIT-licensed; third-party notices are in [THIRD-PARTY.md](../THIRD-PARTY.md).
