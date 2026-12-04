# Changelog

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
