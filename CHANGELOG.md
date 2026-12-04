# Changelog

## v1.1.0

- **Opt-in BYOK Cloud Hybrid (`cloud_client.py`, `community.py cloud`, `config_store.py`):** offline-by-default (`--allow-cloud`), env-only API keys (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN`), HTTPS allowlist without redirects, SSE streaming chat for OpenAI/OpenRouter/Groq/DeepSeek/Gemini/Anthropic, cloud image generation (HF Inference / OpenAI), `local-only`/`local-first`/`cloud` routing, and local SQLite `cloud_usage` telemetry.
- **Local OpenAI-Compatible Gateway (`web_ui.py`):** `/v1/models` and `/v1/chat/completions` (JSON & SSE) on loopback with Bearer session token auth, automatic VRAM Relay, and opt-in `X-Allow-Cloud: 1`.
- **Multimodal Vision (`llm_client.describe_image`, `community.py vision`, `/api/llm/vision`):** reverse-prompt, scene description, and OCR over local Ollama/OpenAI vision models or opt-in cloud vision.
- **Visual Web Studio Upgrades (`web_ui.py`):** zero-dependency HTML5 Canvas mask painter for Inpainting, interactive Before/After comparison slider in History, Cloud BYOK controls & provider env status table, Hybrid RAG toggle, and Benchmark runner.
- **Hybrid Semantic RAG & Privacy Shield (`history_store.py`, `llm_client.embed_texts`):** BM25 + local Ollama embeddings (`--hybrid-embeddings`) with cosine similarity and graceful `bm25_fallback`, plus double-opt-in `--allow-cloud-docs` privacy guard.
- **Community Multi-GPU Benchmark (`benchmark.py`, `community.py benchmark`):** standardized anonymous LLM + image benchmark emitting Markdown for `docs/VALIDATION.md`.

## v1.0.0

- **Persistent External Configuration (`config_store.py` & `community.py config`):** atomic external `config.json` with deterministic precedence (`CLI > env > config.json > defaults`), strict loopback URL validation, secret-key write refusal, export/import, and **Tab 8 (Config & Profile)** in Web Studio.
- **Live Streaming Chat (`llm_client.stream_chat`, `/api/llm/chat/stream`, `chat --stream`):** real-time Ollama NDJSON and OpenAI-compatible SSE streaming with `--backend auto`, live `tokens/s` telemetry, Stop button (`AbortController`), and `.md` chat export.
- **Curated Creative & Quality Presets (`presets.py` & `community.py presets`):** 8 style presets (`cinematic`, `photoreal`, `anime`, `concept-art`, `product-studio`, `isometric-3d`, `noir-documentary`, `watercolor`) + 3 quality tiers (`fast-draft`, `balanced`, `high-detail`) usable via CLI and 1-click Web Studio selectors.
- **Native ControlNet, Inpainting & Upscaling (`community.py`, `modelpacks.json`, `model_registry.py`):**
  - `ControlNetLoader` + `ControlNetApplyAdvanced` (`--controlnet`, `--control-image`/`--upload-control`, `--control-strength`) + verified commit-pinned pack **`sd15-controlnet-canny`** (`control_v11p_sd15_canny_fp16.safetensors`, SHA-256 verified).
  - `LoadImageMask` + `VAEEncodeForInpaint` (`--mask-image`/`--upload-mask`, `--mask-channel`, `--grow-mask-by`).
  - `community.py upscale` + `/api/image/upscale` + `pipeline upscale-batch` (`UpscaleModelLoader` + `ImageUpscaleWithModel` or zero-download `ImageScaleBy` Lanczos).
- **Narrated Storyboard Pipeline (`pipelines.py`):** optional `--narrate` TTS synthesis + automatic `ffmpeg` MP4 audio muxing inside `storyboard-to-video`.
- **SQLite History v1.0 (`history_store.py`):** idempotent non-destructive schema migration adding favorites (`★`), tags, notes, and JSON/CSV export (`community.py history favorite|tag|export` and `/api/history/export`).
- **Diagnostics, Disk Telemetry, Packaging & Stability (`community.py doctor --json`, `setup.py`, `docs/STABILITY.md`):** readiness score (`0–100`), free disk space monitoring, optional `pip install -e .` console scripts (`ia-local`, `ia-local-ui`), Windows HTTP 403 socket drain fix, and SemVer `1.x` stability contract.

## v0.3.0

- **VRAM Relay Mode & Multi-Backend LLM (`llm_client.py`):** Ollama + OpenAI-compatible loopback server support (`IA_OPENAI_URL` for `llama-server`/LM Studio/vLLM), automatic Ollama ↔ ComfyUI VRAM handoff (`--relay-vram`), local Chat tab, and Prompt Enhancer (`enhance-prompt` / `✨ Melhorar`).
- **Live ComfyUI WebSocket Progress (`comfy_ws.py`):** zero-dependency loopback RFC 6455 WebSocket client streaming live sampling step progress with transparent `/history` fallback.
- **LoRA Chaining, Identity Anchor Continuity & Flux/GGUF (`community.py`):** `--lora`, `--anchor-first` / `--anchor-image` / `--anchor-interval` for drift-free continuous Img2Img series, and `flux-image` (`DualCLIPLoader`, `FluxGuidance`, `EmptySD3LatentImage`).
- **ComfyUI API Workflow Importer (`workflows.py`):** import any ComfyUI API `.json`, auto-extract editable inputs, apply overrides, preflight, and execute via CLI (`community.py workflow`) or Web Studio.
- **Persistent SQLite History & Offline Document Q&A (`history_store.py`):** external SQLite generation catalog with clone/compare + pure-stdlib BM25 offline RAG (`community.py docs-qa`).
- **Advisory-Free Lightweight TTS & Pipelines (`tts_local.py`, `pipelines.py`):** optional Piper ONNX / `espeak-ng` / Windows SAPI WAV narration + FFmpeg MP4 mux (`community.py speak`) and composable `storyboard-to-video` / `audio-to-summary` / JSON recipes (`community.py pipeline`).
- **Web Studio v0.3.0 (`web_ui.py`):** 7-tab bilingual PT-BR/EN studio integrating Chat, Prompt Enhancer, LoRA & Flux, live WebSocket step bar, Workflow Importer, Pipelines, Offline Docs Q&A, TTS, and SQLite History/Compare.

## v0.2.0

- **Local Web Studio & upgraded Tk helper (`web_ui.py`, `demo_gui.py`):** zero-dependency loopback `127.0.0.1` Web UI with CSRF session token, PT-BR/EN i18n, live GPU/service dashboard, ComfyUI interrupt/queue bar, API model downloader + pack SHA-256 verifier, continuous image gallery with 1-click Img2Img/Video promotion, video preflight/player, and offline Tools tab. / Web Studio local sem dependências extras, bilíngue PT-BR/EN, com token CSRF, painel multi-GPU, controle de fila/interrupção do ComfyUI, download via API, galeria contínua com promoção 1-clique para Img2Img/Vídeo e aba Ferramentas.
- **Multi-GPU hardware optimizer (`hardware.py`, `tools/measure.py`, `tools/ollama_smoke.py`):** cross-vendor detection (`nvidia-smi`, `rocm-smi`, `amd-smi`, `xpu-smi`, 64-bit Windows Registry VRAM + WMI, Apple `sysctl`, ComfyUI `/system_stats`) and 6 VRAM tuning profiles with `--gpu-index` and `--auto-gpu`. / Detecção e otimização multi-GPU (NVIDIA, AMD ROCm/DirectML, Intel Arc, Apple Silicon e CPU) com `--gpu-index` e `--auto-gpu`.
- **Official Model Registry APIs (`model_registry.py`, `modelpacks.py`, `modelpacks.json`):** Hugging Face Hub REST API v2 search/inspect/verified download with resumable 32 MiB chunk transfers + Ollama `/api/pull` streaming progress and `hf.co` GGUF support + curated `wan21-t2v-1.3b` and `ltxv-2b-distilled-fp8` packs. / Integração oficial com APIs do Hugging Face Hub e Ollama + downloads retomáveis e pacotes leves de vídeo.
- **Continuous images & fixed video workflows (`community.py`):**
  - Fixed Image #2+ VRAM trap (`torch_vram_free` accounting + `/free` cache clearing + offload argv detection), queue-busy collision (`--wait-queue`, `--count`), stale lockfile PID recovery, and opaque ComfyUI HTTP 400 error reporting.
  - Added `--version`, `--checkpoint auto`, `--auto-gpu`, continuous batch (`--count`, `--seed-step`, `--prompts-file`), chained Img2Img continuity (`--chain`, `--upload-init`, `--denoise`), `VAEDecodeTiled`, custom aspect ratios, and optional MP4 stitching (`--make-video`).
  - Fixed MiniMax H3 graph (`ref_images.ref_image_0` Autogrow key, `MiniMaxH3SigmaShift`, `17k+5` frame alignment, native `--loader unet` option) and added native ComfyUI `wan`, `ltxv`, and universal `sequence` video backends with `/object_info` preflight diagnostics (including Wan T2V/I2V mismatch warnings).
- **Complete bilingual documentation (`docs/GUIA-COMPLETO.md`, `docs/USER-GUIDE.md`, `docs/HARDWARE-GUIDE.md`, `docs/RELEASE-v0.2.0.md`, `community.py setup`):** end-to-end guides in PT-BR and English.

## v0.1.0 — candidate / candidato

- Modular CLI and a local graphical demonstration. / CLI modular e demonstração gráfica local.
- Source-only release audit and CI. / Auditoria de publicação de código e CI.
- Pinned model packs with disk preflight and checksums. / Pacotes de modelos com verificação de espaço e integridade.
- SD-compatible images, transcription, speech, PDFs and local automation. / Imagens compatíveis com SD, transcrição, voz, PDFs e automação local.
- Experimental MiniMax H3 audio/video smoke, without a hardware support claim. / Teste audiovisual experimental MiniMax H3, sem declaração de compatibilidade de hardware.
- Validate one real OpenCode read, SD 1.5 FP16 CUDA generation and an exact normalized CPU transcription fixture. / Validação de leitura real com OpenCode, geração SD 1.5 FP16 em CUDA e transcrição CPU de amostra com comparação normalizada exata.
- Hold the optional narration launcher while dependencies are reviewed. / Narração opcional pausada durante a revisão de dependências.
