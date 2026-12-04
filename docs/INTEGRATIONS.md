# Integrações / Integrations — v1.1.0

Estável significa que o fluxo indicado passou em execução real na máquina testada ou pertence ao núcleo determinístico 100% stdlib com contrato SemVer 1.0 ([STABILITY.md](STABILITY.md)). Não implica suporte geral não testado a todos os modelos, drivers ou GPUs. / Stable applies strictly to the core orchestrator and validated configurations below.

## Estável / Stable

- **Núcleo CLI, Configuração, Presets, Diagnóstico & Auditoria (`community.py`, `config_store.py`, `presets.py`, `hardware.py`, `audit_release.py`):** contrato SemVer 1.0, perfil externo seguro sem segredos, diagnóstico estruturado (`doctor --json`) e detecção de hardware NVIDIA validada ao vivo em Windows + RTX 3060 Ti 8 GB (`vram_8gb`, CC 8.6).
- **Programação:** OpenCode 1.19.6 + Ollama 0.40.2 + Qwen3 1.7B. Uma chamada real de leitura, resposta verificada e fixture preservada. Escrita, shell e tarefas longas estão fora da validação.
- **Imagem (única SD 1.5):** ComfyUI 0.46.0 + SD 1.5 FP16, 512×512, lote 1, RTX 3060 Ti 8 GB. Checkpoint confirmado por SHA-256 em ComfyUI independente.
- **Transcrição:** Faster-Whisper 1.2.1, tiny.en, CPU int8. Uma amostra sintética em inglês passou na comparação exata normalizada.
- **PDF local:** pypdf 7.2.0, junção sintética e proteção contra sobrescrita.
- **Benchmarks offline & CI:** bases de programação, validação dos 16 inputs de chat e 100+ testes automatizados em Windows + Ubuntu (Python 3.11 e 3.12).

## Experimental / Testado Offline (Offline-Verified, Live Multi-GPU Pending)

- **Web Studio Local v1.1.0 (`web_ui.py`):** interface web loopback `127.0.0.1` bilíngue (8 abas) com token CSRF, painel multi-GPU/disco, chat com streaming SSE, modo híbrido BYOK opt-in, visão multimodal, melhorador de prompts, busca/download via API, presets criativos, pincel Canvas HTML5 para Inpainting, LoRA/ControlNet/Upscale/Flux, imagem em nuvem opt-in, progresso WebSocket, importador de workflows, pipelines, RAG híbrido, benchmark, TTS leve, histórico SQLite com favoritos/slider Antes-Depois/exportação, painel de configuração e gateway OpenAI `/v1`. Validado em self-check headless e testes de integração loopback.
- **Cliente Nuvem BYOK Opt-in (`cloud_client.py`), Visão Multimodal (`llm_client.describe_image`), RAG Híbrido BM25+Embeddings (`history_store.py`) e Benchmark Comunitário (`benchmark.py`):** cobertos por testes unitários e de protocolo offline (incluindo bloqueio offline por padrão, proteção de segredos em disco, escudo de privacidade `--allow-cloud-docs`, streaming SSE OpenAI/Gemini/Anthropic, HF Inference image e gateway `/v1/chat/completions`). Chamadas ao vivo com chaves reais dependem das credenciais e cotas de cada usuário.
- **Modo Revezamento de VRAM & Streaming LLM Multi-Backend (`llm_client.py`):** revezamento Ollama ↔ ComfyUI, auto-detecção de backend e streaming NDJSON/SSE contra Ollama e servidores loopback OpenAI-compatible (`IA_OPENAI_URL`). Coberto por testes loopback reais.
- **WebSocket ComfyUI (`comfy_ws.py`), LoRAs, Âncora de Identidade, ControlNet, Inpainting, Upscale, Flux/SD3.5 e Importador de Workflows (`workflows.py`):** schemas de nós nativos validados no código-fonte upstream do ComfyUI e cobertos por testes automatizados offline (incluindo coalescência TCP pós-handshake RFC 6455).
- **Histórico SQLite v1.0, RAG Offline BM25 (`history_store.py`), Pipelines (`pipelines.py`) e Narração Leve (`tts_local.py` — Piper ONNX / espeak / SAPI):** cobertos por testes unitários e de migração offline; validação ao vivo em múltiplas GPUs segue aberta à comunidade.
- **GUI Tk (`demo_gui.py`):** auxiliar desktop atualizado com atalhos da v1.0.0. Validado em `--validate-ui`.
- **API de Modelos (`model_registry.py` — Hugging Face Hub REST v2 & Ollama Local API) & Pacotes Curados (`modelpacks.json`):** metadados e SHA-256 reais (incluindo `sd15-controlnet-canny`, `wan21-t2v-1.3b`, `ltxv-2b-distilled-fp8`) verificados via Hugging Face API; downloads retomáveis e checagem de disco cobertos por testes offline.
- **Vídeo Multi-Backend (`wan`, `ltxv`, `sequence`, `minimax-h3`):** nós nativos do ComfyUI verificados no upstream e hashes verificados via API; render ao vivo em GPU pendente.
- **Chatterbox legado (`narrate`):** código e lock preservados para auditoria. Launcher permanece pausado por avisos de segurança nas dependências (use `speak` para Piper ONNX / TTS nativo).

## Ainda não validado em hardware real / Unverified on live hardware

- GPUs AMD (ROCm / DirectML), Intel Arc (XPU), Apple Silicon (MPS), GPUs de 4 GB / 6 GB e Linux/macOS em execução real ponta a ponta.
- SDXL, Flux, ControlNet, Inpainting, Upscale ESRGAN e vídeo Wan 2.1 / LTX-Video / MiniMax H3 / Sequência MP4 em render GPU ao vivo.
- STT CUDA no Windows sem cuBLAS 12 (contingência CPU funcionou).
- Conversão de voz em tempo real, n8n externo, Stirling PDF externo.

Nenhuma integração experimental é necessária para instalar ou executar as integrações estáveis. / Stable workflows do not require experimental dependencies.
