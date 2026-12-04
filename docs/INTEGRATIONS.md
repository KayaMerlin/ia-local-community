# Integrações / Integrations — v0.2.0

Estável significa que o fluxo indicado passou em execução real na máquina testada. Não implica suporte geral a todos os modelos, plataformas ou ações. / Stable applies only to the validated configuration and operation.

## Estável / Stable

- **Programação:** OpenCode 1.19.6 + Ollama 0.40.2 + Qwen3 1.7B. Uma chamada real de leitura, resposta verificada e fixture preservada. Escrita, shell e tarefas longas estão fora da validação.
- **Imagem (única):** ComfyUI 0.46.0 + SD 1.5 FP16, 512×512, lote 1, RTX 3060 Ti 8 GB. Checkpoint confirmado por SHA-256 em ComfyUI independente.
- **Transcrição:** Faster-Whisper 1.2.1, tiny.en, CPU int8. Uma amostra sintética em inglês passou na comparação exata normalizada.
- **PDF local:** pypdf 7.2.0, junção sintética e proteção contra sobrescrita.
- **Benchmarks offline & auditoria:** bases de programação, validação dos 16 inputs de chat e auditoria de árvore limpa.
- **Detecção de hardware (NVIDIA Windows):** `hardware.py` executado ao vivo em Windows + RTX 3060 Ti 8 GB (detecção de VRAM, CC 8.6, RAM e perfil `vram_8gb`).

## Experimental / Experimental

- **Web Studio Local (`web_ui.py`):** interface web loopback `127.0.0.1` com token CSRF, painel multi-GPU, busca/download via API, geração contínua e preflight de vídeo. Validado em self-check headless e testes unitários; validação visual interativa em múltiplos navegadores/SOs segue pendente.
- **GUI Tk (`demo_gui.py`):** auxiliar desktop atualizado com detecção de GPU e atalho para o Web Studio. Validado em `--validate-ui`.
- **API de Modelos (`model_registry.py` — Hugging Face Hub REST v2 & Ollama Local API):** metadados reais do Hugging Face verificados via API; fluxo de download/pull coberto por testes unitários offline com mocks.
- **Imagens Contínuas e Img2Img Encadeado (`--count`, `--chain`, `--free-vram`, `--tiled-vae`):** lógica de fila, limpeza de VRAM, upload/view e grafos verificada contra o schema do ComfyUI e testes unitários offline; execução contínua ao vivo em GPU pendente de medição formal.
- **Vídeo Multi-Backend (`wan`, `ltxv`, `sequence`, `minimax-h3`):**
  - `wan21-t2v-1.3b` e `ltxv-2b-distilled-fp8`: nós nativos do ComfyUI verificados no código-fonte upstream e hashes verificados via Hugging Face API; render ao vivo em GPU pendente.
  - `minimax-h3`: corrigidos `ref_images.ref_image_0` (Autogrow), `MiniMaxH3SigmaShift` e grade `17k+5`; render real aprovado ainda pendente (lembrete: `ComfyUI-GGUF` padrão não lista `minimax` em `IMG_ARCH_LIST`).
- **Chatterbox:** código e lock preservados para auditoria. Launcher desabilitado por avisos de segurança nas dependências.

## Ainda não validado em hardware real / Unverified on live hardware

- GPUs AMD (ROCm / DirectML), Intel Arc (XPU), Apple Silicon (MPS), GPUs de 4 GB / 6 GB e Linux/macOS em execução real ponta a ponta.
- SDXL ao vivo, render ao vivo de Wan 2.1 / LTX-Video / MiniMax H3 / Sequência MP4.
- STT CUDA no Windows sem cuBLAS 12 (contingência CPU funcionou).
- Conversão de voz em tempo real, n8n externo, Stirling PDF externo.

Nenhuma integração experimental é necessária para instalar ou executar as integrações estáveis. / Stable workflows do not require experimental dependencies.
