# IA-Local-Community

[English](README.md) · [Guia Completo](docs/GUIA-COMPLETO.md) · [Guia Multi-GPU](docs/HARDWARE-GUIDE.md) · [Demonstração](docs/demo/README.md) · [Resultados medidos](docs/VALIDATION.md) · [Licenças](COPYRIGHT.md) · [Roteiro](ROADMAP.md)

Plataforma modular e 100% local para programação, geração de imagens (únicas e contínuas/encadeadas), vídeo local multi-backend, download fácil de modelos via API (Ollama e Hugging Face Hub), transcrição, voz, automação e PDFs. Cada módulo pode ser instalado separadamente.

**Estado validado:** No Windows, validamos leitura de arquivo com uma ferramenta do OpenCode via Ollama, geração SD 1.5 FP16 a 512×512 em uma RTX 3060 Ti de 8 GB, transcrição em CPU e junção local de PDFs. Os novos fluxos de **Web Studio local**, **otimização multi-GPU**, **API do Hugging Face / Ollama**, **imagens contínuas/encadeadas** e **vídeo multi-backend (Wan 2.1 / LTX-Video / Sequência SD / MiniMax H3 corrigido)** possuem testes automatizados offline; a validação em GPU real de cada novo backend segue registrada na [matriz de estabilidade](docs/INTEGRATIONS.md).

### Início em 2 comandos

1. Diagnostique sua GPU/RAM e veja exatamente o que falta e quais flags usar:
   ```text
   python community.py setup
   ```
2. Abra o **Web Studio local** (sem dependências extras, somente loopback `127.0.0.1`):
   ```text
   python community.py ui --open
   ```
   Ou abra o auxiliar desktop em Tk (`python community.py gui` ou `python demo_gui.py`).

![Demonstração da janela de comandos do IA-Local-Community](docs/demo/community-overview.jpg)

## Instalação

Use Python 3.11 ou 3.12. Crie um ambiente na raiz com **python -m venv .venv**. No Windows, ative **.venv\Scripts\Activate.ps1**. Em Linux ou macOS, use **source .venv/bin/activate**.

Execute **python community.py doctor** ou **python community.py hardware** para verificar serviços locais e otimizações da sua GPU (NVIDIA CUDA, AMD ROCm/DirectML, Intel Arc XPU, Apple Silicon MPS ou CPU). Instale apenas os locks opcionais que precisar: **python -m pip install --require-hashes -r locks/stt.txt**, **locks/pdf.txt** ou **locks/bench.txt**.

- **Download fácil de modelos (API oficial):**
  - **Ollama API:** `python community.py models ollama-catalog` e `python community.py models ollama-pull qwen3:4b` (também suporta `hf.co/owner/repo:Q4_K_M`).
  - **Hugging Face Hub API v2:** `python community.py models search-hf "wan 2.1" --kind video`, `inspect-hf` e `download-hf` com revisão fixada, retomada automática e verificação SHA-256.
- **Programação:** Instale OpenCode e Ollama. Baixe o modelo com `python community.py models ollama-pull qwen3:1.7b` e execute `python community.py code ./meu-projeto --model qwen3:1.7b`.
- **Imagens & Imagens Contínuas:**
  - Única: `python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Uma montanha ao amanhecer" --size 512 --wait`
  - Contínua encadeada (Img2Img frame → frame, sem travar fila nem VRAM): `python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Barco de papel navegando" --count 4 --chain --denoise 0.55 --free-vram --tiled-vae --wait`
- **Vídeo Local (Multi-Backend + Preflight):**
  - Universal (qualquer GPU 4 GB+ / CPU): `python community.py video --backend sequence --prompt "Barco de papel na chuva" --frames 12`
  - Leve nativo ComfyUI (6–12 GB): `python community.py video --backend wan --prompt "..." --preflight-only` (ou `--backend ltxv`), depois execute com `--allow-experimental --clip-device cpu --tiled-vae --measure`.
  - MiniMax H3 AV (corrigido com `ref_images.ref_image_0` e `MiniMaxH3SigmaShift`, 12+ GB): `python community.py video --backend minimax-h3 --allow-experimental --prompt "..." --measure` (ou `video-smoke`).
- **Transcrição:** `python community.py transcribe audio.wav --model small --device auto --language pt` (gera TXT, SRT e JSON com fallback automático para CPU).
- **Voz:** Narração experimental pausada por avisos de segurança em dependências; conversão em tempo real aponta para serviço separado não validado.
- **Automação:** `python community.py automation meu-fluxo dados.json` chama um webhook local do n8n.
- **PDFs:** `python community.py pdf-merge combinado.pdf parte-a.pdf parte-b.pdf`.

Configure portas loopback com `IA_OLLAMA_URL`, `IA_COMFYUI_URL`, `IA_N8N_URL`, `IA_PDF_URL` e `IA_VOICE_URL`. Defina `HF_TOKEN` no ambiente apenas se precisar baixar repositórios restritos do Hugging Face.

## Modelos e hardware

Use `python modelpacks.py list` e `python modelpacks.py plan sd15-base --store PASTA_DE_MODELOS`. Após revisar a licença, instale com retomada automática e verificação SHA-256: `python modelpacks.py install sd15-base --store PASTA_DE_MODELOS --accept-license` (acrescente `--allow-experimental` para pacotes experimentais como `wan21-t2v-1.3b`, `ltxv-2b-distilled-fp8` e `minimax-h3-singularity-v2-q3`).

Para o manual completo passo a passo (instalação, otimização de placas NVIDIA/AMD/Intel/Apple/CPU, prompts contínuos, vídeo e solução de erros), leia **[docs/GUIA-COMPLETO.md](docs/GUIA-COMPLETO.md)** e **[docs/HARDWARE-GUIDE.md](docs/HARDWARE-GUIDE.md)**.

## Validação e benchmarks

- `python -B -m unittest discover -s tests -v` verifica a lógica offline (hardware, APIs, grafos de imagem/vídeo, Web Studio e auditoria).
- `python -B web_ui.py --validate-ui` e `python -B demo_gui.py --validate-ui` validam as interfaces gráficas sem abrir janela externa.
- `python -B audit_release.py` e `python -B tools/ci_audit.py` auditam a árvore de publicação.
- `python -B tests/chat-benchmark-qwen35/run_chat_benchmark.py --validate-only` valida os 16 casos de chat.

[Licença MIT](LICENSE) para código e documentação de autoria do projeto. Consulte os [termos de terceiros](THIRD-PARTY.md) e as [notas da v0.2.0](docs/RELEASE-v0.2.0.md).
