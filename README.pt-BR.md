# IA-Local-Community

[English](README.md) · [Guia Completo](docs/GUIA-COMPLETO.md) · [Guia Multi-GPU](docs/HARDWARE-GUIDE.md) · [Estabilidade v1.0](docs/STABILITY.md) · [Demonstração](docs/demo/README.md) · [Resultados medidos](docs/VALIDATION.md) · [Licenças](COPYRIGHT.md) · [Roteiro](ROADMAP.md)

Plataforma modular e 100% local para programação, geração de imagens (únicas e contínuas/encadeadas), vídeo local multi-backend, download fácil de modelos via API (Ollama e Hugging Face Hub), transcrição, voz, automação e PDFs. Cada módulo pode ser instalado separadamente.

**Estado validado:** No Windows, validamos leitura de arquivo com uma ferramenta do OpenCode via Ollama, geração SD 1.5 FP16 a 512×512 em uma RTX 3060 Ti de 8 GB, transcrição em CPU e junção local de PDFs. Os novos fluxos de **Web Studio local**, **otimização multi-GPU**, **API do Hugging Face / Ollama**, **imagens contínuas/encadeadas** e **vídeo multi-backend (Wan 2.1 / LTX-Video / Sequência SD / MiniMax H3 corrigido)** possuem testes automatizados offline; a validação em GPU real de cada novo backend segue registrada na [matriz de estabilidade](docs/INTEGRATIONS.md).

### Início em 2 comandos (v1.1.0)

1. Diagnostique sua GPU/RAM, disco e serviços locais (ou use `doctor --json`):
   ```text
   python community.py setup
   ```
2. Abra o **Web Studio local v1.1** (8 abas, Pincel Canvas, Slider Antes/Depois, Visão, Nuvem BYOK opt-in e Gateway OpenAI `/v1`, sem dependências extras, somente loopback `127.0.0.1`):
   ```text
   python community.py ui --open
   ```
   Opcionalmente instale os comandos globais `ia-local` e `ia-local-ui` (zero dependências externas): `python -m pip install -e . --no-build-isolation` — ou abra o auxiliar desktop em Tk (`python community.py gui`).

![Demonstração da janela de comandos do IA-Local-Community](docs/demo/community-overview.jpg)

## Instalação

Use Python 3.11 ou 3.12. Crie um ambiente na raiz com **python -m venv .venv**. No Windows, ative **.venv\Scripts\Activate.ps1**. Em Linux ou macOS, use **source .venv/bin/activate**.

Execute **python community.py doctor** ou **python community.py hardware** para verificar serviços locais e otimizações da sua GPU (NVIDIA CUDA, AMD ROCm/DirectML, Intel Arc XPU, Apple Silicon MPS ou CPU). Instale apenas os locks opcionais que precisar: **python -m pip install --require-hashes -r locks/stt.txt**, **locks/pdf.txt** ou **locks/bench.txt**.

- **Download fácil de modelos (API oficial):**
  - **Ollama API:** `python community.py models ollama-catalog` e `python community.py models ollama-pull qwen3:4b` (também suporta `hf.co/owner/repo:Q4_K_M`).
  - **Hugging Face Hub API v2:** `python community.py models search-hf "wan 2.1" --kind video`, `inspect-hf` e `download-hf` com revisão fixada, retomada automática e verificação SHA-256.
- **Programação:** Instale OpenCode e Ollama. Baixe o modelo com `python community.py models ollama-pull qwen3:1.7b` e execute `python community.py code ./meu-projeto --model qwen3:1.7b`.
- **Configuração Persistente & Presets (v1.0):** `python community.py config set language pt-BR`, `python community.py config show` (salvo fora do repositório sem segredos) e `python community.py presets` (8 estilos criativos + 3 perfis de qualidade).
- **Chat Local em Streaming (SSE/NDJSON), Nuvem Híbrida BYOK (Opt-in), Visão & Gateway OpenAI (`/v1`):**
  - 100% offline por padrão: `python community.py chat "Explique..." --stream --relay-vram` e `python community.py enhance-prompt "barco de papel na chuva" --mode image`.
  - **Nuvem Híbrida Opt-in (BYOK):** passe `--allow-cloud --cloud-provider openrouter|openai|groq|deepseek|gemini|anthropic` (chaves lidas **somente** de variáveis de ambiente — nunca gravadas em `config.json`), acompanhe gasto em `python community.py cloud usage` e gere imagens via HF Inference (`FLUX.1-schnell`) ou OpenAI com `python community.py cloud image --allow-cloud --prompt "..." --out foto.png`.
  - **Visão Multimodal (Prompt Reverso / OCR / Descrição):** `python community.py vision imagem.png --task reverse-prompt` (Ollama `qwen2.5vl`/`llama3.2-vision` ou nuvem opt-in).
  - **Gateway OpenAI Local:** aponte VS Code, Continue ou Obsidian para `http://127.0.0.1:8765/v1` com o token de sessão para herdar **VRAM Relay** automaticamente.
- **RAG Híbrido & Benchmark Comunitário:** `python community.py docs-qa "Pergunta?" ./docs --hybrid-embeddings` (BM25 + embeddings locais Ollama `nomic-embed-text`, com escudo de privacidade contra nuvem) e `python community.py benchmark --dry-run`.
- **Imagens, Presets, Contínuo, LoRAs, ControlNet, Inpainting, Upscale & Flux:**
  - Com preset + contínua encadeada + âncora + LoRA: `python community.py image --checkpoint auto --preset cinematic --quality balanced --prompt "Barco de papel navegando" --lora estilo.safetensors:0.8 --count 6 --chain --anchor-first --relay-vram --wait`
  - ControlNet e Inpainting nativos: `--controlnet control_v11p_sd15_canny_fp16.safetensors --upload-control borda.png` e `--upload-init foto.png --upload-mask mascara.png`
  - Upscale 2x/4x (modelo ESRGAN ou Lanczos nativo): `python community.py upscale imagem.png --scale 2.0 --out imagem_2x.png`
  - Flux / SD3.5 GGUF ou FP8: `python community.py flux-image --unet flux1-dev-Q4_K_S.gguf --loader gguf --prompt "Paper boat at twilight" --relay-vram --wait`
  - Importar qualquer workflow API JSON do ComfyUI: `python community.py workflow fluxo_api.json --inspect` ou `--set 2.text="novo prompt" --wait`.
- **Vídeo Local (Multi-Backend + Preflight + Progresso WebSocket):**
  - Universal (qualquer GPU 4 GB+ / CPU): `python community.py video --backend sequence --prompt "Barco de papel na chuva" --frames 12`
  - Leve nativo ComfyUI (6–12 GB): `python community.py video --backend wan --auto-gpu --allow-experimental --relay-vram --prompt "..." --measure` (ou `--backend ltxv`).
  - MiniMax H3 AV (corrigido com `ref_images.ref_image_0` e `MiniMaxH3SigmaShift`, 12+ GB): `python community.py video --backend minimax-h3 --allow-experimental --prompt "..." --measure`.
- **Pipelines, Docs Q&A Offline (RAG) & Histórico SQLite v1.0:**
  - Storyboard → MP4 (com narração + mux FFmpeg opcionais): `python community.py pipeline storyboard-to-video "Barco de papel na chuva" --frames 4 --narrate "Era uma vez..." --output-dir ./saida`
  - Upscale em lote: `python community.py pipeline upscale-batch img1.png img2.png --scale 2.0 --output-dir ./upscaled`
  - Perguntas sobre seus PDFs/MDs/TXTs offline: `python community.py docs-qa "Quais são os requisitos?" ./documentos`
  - Histórico local com favoritos, tags e exportação: `python community.py history list --favorites` e `python community.py history export --format csv --out ./historico.csv`.
- **Narração Leve (sem CVEs):** `python community.py speak "Olá!" --output narracao.wav --engine auto` (suporta Piper ONNX CLI, `espeak-ng` ou Windows SAPI + `--mux-video`). A narração legada do Chatterbox (`narrate`) segue pausada conforme [SECURITY.md](SECURITY.md).
- **Transcrição:** `python community.py transcribe audio.wav --model small --device auto --language pt` (ou `python community.py pipeline audio-to-summary audio.wav` para resumo + capítulos via Ollama).
- **Automação & PDFs:** `python community.py automation meu-fluxo dados.json` e `python community.py pdf-merge combinado.pdf parte-a.pdf parte-b.pdf`.

Configure portas loopback com `IA_OLLAMA_URL`, `IA_OPENAI_URL`, `IA_COMFYUI_URL`, `IA_N8N_URL`, `IA_PDF_URL` e `IA_VOICE_URL`. Defina `HF_TOKEN` no ambiente apenas se precisar baixar repositórios restritos do Hugging Face.

## Modelos e hardware

Use `python modelpacks.py list` e `python modelpacks.py plan sd15-base --store PASTA_DE_MODELOS`. Após revisar a licença, instale com retomada automática e verificação SHA-256: `python modelpacks.py install sd15-base --store PASTA_DE_MODELOS --accept-license` (acrescente `--allow-experimental` para pacotes experimentais como `wan21-t2v-1.3b`, `ltxv-2b-distilled-fp8` e `minimax-h3-singularity-v2-q3`).

Para o manual completo passo a passo (instalação, otimização de placas NVIDIA/AMD/Intel/Apple/CPU, prompts contínuos, vídeo e solução de erros), leia **[docs/GUIA-COMPLETO.md](docs/GUIA-COMPLETO.md)** e **[docs/HARDWARE-GUIDE.md](docs/HARDWARE-GUIDE.md)**.

## Validação e benchmarks

- `python -B -m unittest discover -s tests -v` verifica a lógica offline (hardware, APIs, grafos de imagem/vídeo, Web Studio e auditoria).
- `python -B web_ui.py --validate-ui` e `python -B demo_gui.py --validate-ui` validam as interfaces gráficas sem abrir janela externa.
- `python -B audit_release.py` e `python -B tools/ci_audit.py` auditam a árvore de publicação.
- `python -B tests/chat-benchmark-qwen35/run_chat_benchmark.py --validate-only` valida os 16 casos de chat.

[Licença MIT](LICENSE) para código e documentação de autoria do projeto. Consulte o [contrato de estabilidade v1.0](docs/STABILITY.md), os [termos de terceiros](THIRD-PARTY.md) e as [notas da v1.1.0](docs/RELEASE-v1.1.0.md).
