# Integrações / Integrations — v0.3.0

Estável significa que o fluxo indicado passou em execução real na máquina testada. Não implica suporte geral a todos os modelos, plataformas ou ações. / Stable applies only to the validated configuration and operation.

## Estável / Stable

- **Programação:** OpenCode 1.19.6 + Ollama 0.40.2 + Qwen3 1.7B. Uma chamada real de leitura, resposta verificada e fixture preservada. Escrita, shell e tarefas longas estão fora da validação.
- **Imagem (única):** ComfyUI 0.46.0 + SD 1.5 FP16, 512×512, lote 1, RTX 3060 Ti 8 GB. Checkpoint confirmado por SHA-256 em ComfyUI independente.
- **Transcrição:** Faster-Whisper 1.2.1, tiny.en, CPU int8. Uma amostra sintética em inglês passou na comparação exata normalizada.
- **PDF local:** pypdf 7.2.0, junção sintética e proteção contra sobrescrita.
- **Benchmarks offline & auditoria:** bases de programação, validação dos 16 inputs de chat e auditoria de árvore limpa.
- **Detecção de hardware (NVIDIA Windows):** `hardware.py` executado ao vivo em Windows + RTX 3060 Ti 8 GB (detecção de VRAM, CC 8.6, RAM e perfil `vram_8gb`).

## Experimental / Experimental

- **Web Studio Local v0.3.0 (`web_ui.py`):** interface web loopback `127.0.0.1` bilíngue (7 abas) com token CSRF, painel multi-GPU, chat local, melhorador de prompts, busca/download via API, LoRA/Flux, geração contínua, importador de workflows, pipelines, RAG offline, TTS leve e histórico SQLite. Validado em self-check headless e testes unitários.
- **Modo Revezamento de VRAM & LLM Multi-Backend (`llm_client.py`):** revezamento Ollama ↔ ComfyUI e suporte a servidores loopback compatíveis com OpenAI (`IA_OPENAI_URL`). Coberto por testes unitários offline.
- **WebSocket ComfyUI (`comfy_ws.py`), LoRAs, Âncora de Identidade, Flux/SD3.5 e Importador de Workflows (`workflows.py`):** schemas validados no código-fonte upstream do ComfyUI e testados offline (incluindo handshake RFC 6455 loopback real).
- **Histórico SQLite, RAG Offline BM25 (`history_store.py`), Pipelines (`pipelines.py`) e Narração Leve (`tts_local.py` — Piper ONNX / espeak / SAPI):** cobertos por testes unitários offline; validação ao vivo em múltiplas GPUs segue pendente.
- **GUI Tk (`demo_gui.py`):** auxiliar desktop atualizado com atalhos da v0.3.0. Validado em `--validate-ui`.
- **API de Modelos (`model_registry.py` — Hugging Face Hub REST v2 & Ollama Local API):** metadados reais do Hugging Face verificados via API; downloads retomáveis cobertos por testes unitários offline.
- **Vídeo Multi-Backend (`wan`, `ltxv`, `sequence`, `minimax-h3`):** nós nativos do ComfyUI verificados no código-fonte upstream e hashes verificados via Hugging Face API; render ao vivo em GPU pendente.
- **Chatterbox legado (`narrate`):** código e lock preservados para auditoria. Launcher permanece pausado por avisos de segurança nas dependências (use `speak` para Piper ONNX / TTS nativo).

## Ainda não validado em hardware real / Unverified on live hardware

- GPUs AMD (ROCm / DirectML), Intel Arc (XPU), Apple Silicon (MPS), GPUs de 4 GB / 6 GB e Linux/macOS em execução real ponta a ponta.
- SDXL ao vivo, render ao vivo de Wan 2.1 / LTX-Video / MiniMax H3 / Sequência MP4.
- STT CUDA no Windows sem cuBLAS 12 (contingência CPU funcionou).
- Conversão de voz em tempo real, n8n externo, Stirling PDF externo.

Nenhuma integração experimental é necessária para instalar ou executar as integrações estáveis. / Stable workflows do not require experimental dependencies.
