# IA-Local-Community v1.1.0

Hybrid Local-First + Opt-in Cloud (BYOK) & Visual Studio release. Preserves 100% of the `v1.0.0` offline/loopback privacy and SemVer guarantees while adding explicit opt-in cloud APIs, interactive visual tooling, multimodal vision, hybrid RAG, an OpenAI-compatible local gateway, and community multi-GPU benchmarking.

## Highlights / Destaques da v1.1.0

- **Opt-in BYOK Cloud API Client (`cloud_client.py` & `community.py cloud`):**
  - Strictly **offline by default**: every cloud request requires explicit opt-in (`--allow-cloud` or UI checkbox).
  - **Zero secrets on disk**: keys are read exclusively from shell environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN`) and never stored in `config.json`.
  - Zero external SDK dependencies: HTTPS allowlist with redirects disabled, streaming SSE support across **OpenAI, OpenRouter, Groq, DeepSeek, Google Gemini, and Anthropic Claude**, plus opt-in cloud image generation via **Hugging Face Inference (`FLUX.1-schnell`)** and **OpenAI Images (`gpt-image-1`)**.
  - Hybrid routing modes (`local-only`, `local-first` fallback, `cloud`) and local SQLite `cloud_usage` token/USD telemetry (`community.py cloud usage`).
- **Local OpenAI-Compatible Gateway (`/v1/models`, `/v1/chat/completions`):**
  - Connect external local editors/clients (VS Code, Continue, Obsidian, scripts) to `http://127.0.0.1:8765/v1` with `Authorization: Bearer <session_token>` to inherit automatic **VRAM Relay** and optional hybrid routing (`X-Allow-Cloud: 1`).
- **Multimodal Vision (`llm_client.describe_image`, `community.py vision`, `/api/llm/vision`):**
  - Analyze images locally (Ollama `qwen2.5vl`, `llama3.2-vision`, `gemma3`, or `llama-server` multimodal) or via opt-in cloud vision (Gemini/OpenAI/Anthropic) for **Reverse Prompt** (1-click send to Image Studio), **Scene Description**, and **OCR**.
- **Interactive HTML5 Canvas Mask Painter & Before/After Slider (`web_ui.py`):**
  - Paint inpainting masks directly over a base image in the browser with adjustable brush size and upload base + mask to ComfyUI in 1 click (zero JS libraries).
  - Interactive drag slider in History Comparison to inspect Upscale, Img2Img, and Inpainting side-by-side and overlaid.
- **Hybrid Semantic RAG (`history_store.py` & `llm_client.embed_texts`):**
  - Combine BM25 lexical scoring with local Ollama embeddings (`--hybrid-embeddings`, default `nomic-embed-text`) via pure-Python cosine similarity with automatic `bm25_fallback` when Ollama embeddings are unavailable.
  - Double-opt-in **Document Privacy Shield**: sending local document excerpts to any cloud provider requires both `--allow-cloud` and `--allow-cloud-docs`.
- **Anonymous Multi-GPU Community Benchmark (`benchmark.py` & `community.py benchmark`):**
  - Standardized LLM tokens/s + 512px ComfyUI image benchmark emitting anonymous Markdown tables ready to contribute to [VALIDATION.md](VALIDATION.md) (with `--dry-run` and Web Studio runner).

## Validation / Validação

- **109+ offline and loopback integration tests** passing on `windows-latest` and `ubuntu-latest` (Python `3.11` and `3.12`), covering BYOK security/opt-in enforcement, OpenAI/Gemini/Anthropic/HF protocols, local-first fallback, multimodal vision, hybrid BM25+embeddings RAG, privacy shield, OpenAI gateway, benchmark runner, and Web Studio headless validation (`0 audit findings`).
