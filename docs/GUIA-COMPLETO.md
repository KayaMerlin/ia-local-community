# Guia Completo de Uso — IA-Local-Community

[English User Guide](USER-GUIDE.md) · [Guia Multi-GPU](HARDWARE-GUIDE.md) · [Matriz de Estabilidade](INTEGRATIONS.md) · [README PT-BR](../README.pt-BR.md)

Este guia ensina passo a passo como instalar, otimizar para a sua placa de vídeo (NVIDIA, AMD, Intel, Apple Silicon ou CPU), baixar modelos facilmente por API oficial (Ollama e Hugging Face Hub), gerar imagens únicas e contínuas (em série ou encadeadas Img2Img) e gerar vídeos locais no ComfyUI.

---

## 1. Requisitos e Instalação Rápida

### Pré-requisitos
- **Python 3.11 ou 3.12** (recomendado para compatibilidade com todos os módulos opcionais).
- **Serviços externos opcionais** (instale apenas o que for usar):
  - **Ollama** (`https://ollama.com`) — para modelos de texto/código e download via API `/api/pull`.
  - **ComfyUI** (`https://github.com/Comfy-Org/ComfyUI`) — para geração de imagens, séries contínuas e vídeos.
  - **OpenCode** — para agente local de programação conectado ao Ollama.
  - **n8n** / **Stirling PDF** — opcionais para automação e ferramentas avançadas de PDF.

### Passo a passo (Windows, Linux e macOS)

1. Crie e ative o ambiente virtual na pasta do projeto:
   ```text
   python -m venv .venv
   ```
   - **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
   - **Linux / macOS:** `source .venv/bin/activate`

2. Rode o diagnóstico guiado (detecta GPU, RAM, serviços online e mostra os próximos passos):
   ```text
   python community.py setup
   ```

3. Abra a **Interface Web Studio** (100% local em `127.0.0.1`, sem dependências extras):
   ```text
   python community.py ui --open
   ```
   Se preferir o auxiliar leve de janela desktop em Tk:
   ```text
   python community.py gui
   ```

4. Instale dependências opcionais **somente** dos módulos que quiser usar:
   - Transcrição (Faster-Whisper): `python -m pip install --require-hashes -r locks/stt.txt`
   - Junção de PDFs (pypdf): `python -m pip install --require-hashes -r locks/pdf.txt`
   - Medição de recursos: `python -m pip install --require-hashes -r locks/bench.txt`

---

## 2. Otimização para Qualquer Placa de Vídeo (Multi-GPU)

O comando abaixo detecta automaticamente sua placa (**NVIDIA CUDA**, **AMD ROCm / DirectML**, **Intel Arc XPU**, **Apple Silicon MPS** ou **CPU**), sua VRAM e RAM e gera a configuração exata:

```text
python community.py hardware
```

Para saída em JSON (útil para automação):
```text
python community.py hardware --json
```

### Resumo rápido por faixa de VRAM

| Perfil | VRAM | Flags recomendadas no ComfyUI | Imagens | Vídeo | Ollama (`num_ctx`) |
| --- | --- | --- | --- | --- | --- |
| `cpu` | < 4 GB / CPU | `--cpu --fp32-vae` | SD 1.5 512 px + Tiled VAE | `sequence` (SD encadeado) | 1B–3B Q4 (`2048`) |
| `vram_4gb` | 4 GB | `--lowvram --fp16-vae --force-fp16` | SD 1.5 512 px + Tiled VAE | `sequence` | 1.7B–3B Q4 (`2048`) |
| `vram_6gb` | 6 GB | `--lowvram --fp16-vae --use-pytorch-cross-attention` | SD 1.5 512–768 px + Tiled VAE | `wan` / `ltxv` (CLIP em CPU) | 3B–4B Q4 (`4096`) |
| `vram_8gb` | 8 GB | `--normalvram --use-pytorch-cross-attention` | SD 1.5 / SDXL + Tiled VAE ≥768 | `wan` / `ltxv` (CLIP em CPU) | 4B–8B Q4 (`8192`) |
| `vram_12gb` | 12 GB | `--normalvram` | SDXL 1024 px | `wan` / `ltxv` / `minimax-h3` | 8B–14B Q4 (`16384`) |
| `vram_16gb_plus` | 16–24+ GB | `--normalvram` ou `--highvram` | SDXL 1024+ px lote 2 | `wan` / `ltxv` / `minimax-h3` | 14B–32B (`32768`) |

Veja detalhes por fabricante (AMD DirectML vs ROCm, Intel Arc XPU, Apple Metal, aviso de FP8/NVFP4 em GPUs Ampere/Turing) em [HARDWARE-GUIDE.md](HARDWARE-GUIDE.md).

---

## 3. Baixar Modelos Facilmente via API Oficial

O projeto integra duas APIs oficiais e documentadas sem precisar baixar arquivos manualmente no navegador:

### 3.1 API Local do Ollama (LLMs e GGUFs do Hugging Face)

1. Ver catálogo recomendado e classificado para a sua GPU (`fits_gpu`, `tight_gpu`, `cpu_or_offload`):
   ```text
   python community.py models ollama-catalog
   ```
2. Baixar um modelo do registro do Ollama com progresso em tempo real:
   ```text
   python community.py models ollama-pull qwen3:4b
   ```
3. Baixar qualquer modelo GGUF diretamente do Hugging Face via ponte nativa `hf.co`:
   ```text
   python community.py models ollama-pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M
   ```
4. Listar ou remover modelos locais:
   ```text
   python community.py models ollama-list
   python community.py models ollama-delete qwen3:4b
   ```

### 3.2 API REST v2 do Hugging Face Hub (Checkpoints, Diffusion, VAE, Text Encoders, LoRAs)

1. Pesquisar repositórios por tipo (`all`, `gguf`, `image`, `video`):
   ```text
   python community.py models search-hf "wan 2.1" --kind video
   python community.py models search-hf "stable diffusion" --kind image
   ```
2. Inspecionar commit fixado, licença, tamanho e hash SHA-256 LFS de cada peso:
   ```text
   python community.py models inspect-hf Comfy-Org/Wan-2.1
   ```
3. Baixar com verificação SHA-256 automática, reserva de 2 GiB em disco e retomada automática (resumable download):
   ```text
   python community.py models download-hf Comfy-Org/Wan-2.1 split_files/vae/wan_2.1_vae.safetensors --store PASTA_DE_MODELOS --accept-license
   ```

> **Modelos restritos ou limite de taxa (401/403/429):** defina a variável de ambiente `HF_TOKEN` na sessão do terminal antes de rodar o comando. Nunca salve tokens dentro do repositório.

### 3.3 Pacotes Curados Verificados (`modelpacks.py`)

```text
python modelpacks.py list
python modelpacks.py plan sd15-base --store PASTA_DE_MODELOS
python modelpacks.py install sd15-base --store PASTA_DE_MODELOS --accept-license
python modelpacks.py verify sd15-base --store PASTA_DE_MODELOS
```

Pacotes disponíveis:
- `sd15-base` (1,99 GiB, estável, ≥ 4–6 GB VRAM) — Stable Diffusion 1.5 FP16.
- `sdxl-base` (6,46 GiB, ≥ 8 GB VRAM) — Stable Diffusion XL Base 1.0.
- `wan21-t2v-1.3b` (9,15 GiB, experimental, Apache-2.0, ≥ 6–8 GB VRAM) — Vídeo leve Wan 2.1 1.3B + UMT5 FP8 + VAE (100% nós nativos do ComfyUI).
- `ltxv-2b-distilled-fp8` (8,96 GiB, experimental, ≥ 6–8 GB VRAM) — Vídeo rápido em 8 passos LTX-Video 2B + T5 FP8 (100% nós nativos do ComfyUI).
- `minimax-h3-singularity-v2-q3` (28,32 GiB, experimental, ≥ 12 GB VRAM / 32 GB RAM) — Áudio + vídeo MiniMax H3.

---

## 4. Geração de Imagens e Imagens Contínuas

### 4.1 Imagem única (com espera e diagnóstico)
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Barco de papel vermelho em uma poça, aquarela" --width 512 --height 512 --wait
```

### 4.2 Série contínua (N imagens em sequência, sem travar fila nem VRAM)
Gera 4 variações sequenciais, incrementa a seed automaticamente, aguarda a fila e limpa cache de VRAM do PyTorch entre cada imagem:
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Cidade cyberpunk na chuva" --count 4 --seed 100 --seed-step 1 --free-vram --tiled-vae --wait
```

### 4.3 Imagens contínuas encadeadas (Img2Img Continuity: frame N → frame N+1)
Cada imagem gerada é enviada automaticamente de volta ao ComfyUI (`/upload/image`) e usada como entrada do próximo frame com força `--denoise` (ex.: `0.45` a `0.60`), preservando composição, cor e personagem:
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Barco de papel navegando por um riacho ao entardecer" --count 6 --chain --denoise 0.50 --free-vram --tiled-vae --wait
```

### 4.4 Storyboard contínuo por arquivo de prompts + exportação em vídeo MP4
Crie um arquivo `cenas.txt` com 1 prompt por linha e execute:
```text
python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompts-file cenas.txt --chain --denoise 0.55 --make-video --fps 8 --save-dir ./minhas_cenas --wait
```

Você também pode partir de uma foto/imagem local com `--upload-init foto.png`.

---

## 5. Geração de Vídeo Local (4 Backends + Preflight)

Antes de renderizar qualquer vídeo, rode `--preflight-only` para o sistema consultar o `/object_info` do ComfyUI e avisar exatamente qual nó ou peso está faltando:

### Opção A — Vídeo Universal para qualquer GPU (4 GB+ ou CPU, sem baixar 28 GB)
Usa seu checkpoint SD 1.5 / SDXL já instalado em modo contínuo encadeado e gera um MP4 nativo no ComfyUI:
```text
python community.py video --backend sequence --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Barco de papel vermelho flutuando na chuva" --frames 12 --width 512 --height 320 --fps 8
```

### Opção B — Wan 2.1 1.3B (Recomendado para GPUs de 6–12 GB, Apache-2.0)
1. Instale o pacote: `python modelpacks.py install wan21-t2v-1.3b --store PASTA_DE_MODELOS --accept-license --allow-experimental`
2. Verifique os nós e pesos:
   ```text
   python community.py video --backend wan --prompt "A red paper boat drifting on calm water" --preflight-only
   ```
3. Gere o vídeo (mantém UMT5 na CPU e decodifica VAE em tiles para caber em 6–8 GB VRAM):
   ```text
   python community.py video --backend wan --allow-experimental --prompt "A red paper boat drifting on calm water" --width 640 --height 384 --frames 33 --steps 20 --clip-device cpu --tiled-vae --measure
   ```
   Para Image-to-Video (usando um checkpoint Wan I2V), adicione `--upload-reference inicio.png --unet SEU_WAN_I2V.safetensors`.

### Opção C — LTX-Video 2B Distilled (Muito rápido, 8 passos, 6–8 GB+)
1. Instale o pacote: `python modelpacks.py install ltxv-2b-distilled-fp8 --store PASTA_DE_MODELOS --accept-license --allow-experimental`
2. Gere:
   ```text
   python community.py video --backend ltxv --allow-experimental --prompt "Ocean waves at golden hour, cinematic camera" --width 512 --height 320 --frames 25 --steps 8 --clip-device cpu --tiled-vae --measure
   ```

### Opção D — MiniMax H3 Áudio + Vídeo (Corrigido, 12+ GB VRAM / 32 GB RAM)
Correções aplicadas no grafo: chave de referência corrigida para `ref_images.ref_image_0` (schema `io.Autogrow` do ComfyUI), adição do nó `MiniMaxH3SigmaShift` (`shift_video=12.0`, `shift_audio=3.0`), alinhamento automático de frames na grade `17k + 5` e opção de `--loader unet` (para `.safetensors` nativo sem depender de fork do `ComfyUI-GGUF`):
```text
python community.py video --backend minimax-h3 --allow-experimental --prompt "A red paper boat drifting on water, gentle rain audio" --upload-reference barco.png --clip-device cpu --tiled-vae --measure
```

---

## 6. Outros Módulos

- **Programação local (OpenCode + Ollama):**
  ```text
  python community.py code ./meu-projeto --model qwen3:1.7b
  ```
- **Transcrição de áudio/vídeo (Faster-Whisper com fallback automático para CPU):**
  ```text
  python community.py transcribe audio.wav --model small --device auto --language pt
  ```
- **Junção offline de PDFs:**
  ```text
  python community.py pdf-merge final.pdf parte1.pdf parte2.pdf
  ```
- **Webhook local do n8n:**
  ```text
  python community.py automation meu-fluxo dados.json
  ```

---

## 7. Solução de Problemas Comuns

### "VRAM below the preflight target" na 2ª imagem contínua
- **Causa:** após a 1ª imagem, o ComfyUI mantém pesos e cache do PyTorch alocados na VRAM, reduzindo `vram_free`.
- **Solução:** use `--free-vram` e `--tiled-vae` (ativados automaticamente no modo contínuo `--count > 1` e no Web Studio), ou inicie o ComfyUI com `--lowvram` / `--medvram`.

### "ComfyUI is busy. Run one generation at a time."
- **Causa:** a geração anterior ainda estava na fila.
- **Solução:** use `--wait-queue` ou `--count N` (o CLI agora aguarda cada frame concluir antes de enviar o próximo).

### MiniMax H3 falha ao carregar `.gguf` (`Unexpected architecture type in GGUF file`)
- **Causa:** o repositório padrão `city96/ComfyUI-GGUF` não inclui a arquitetura `minimax` na lista `IMG_ARCH_LIST`.
- **Solução:** use um fork do `ComfyUI-GGUF` compatível com MiniMax H3, troque para `--loader unet` com o modelo `.safetensors` oficial, ou prefira `--backend wan` / `--backend ltxv` (100% nós nativos, sem custom nodes).

### Download grande parou no meio
- **Solução:** `modelpacks.py install` e `community.py models download-hf` agora salvam progresso em blocos de 32 MiB e retomam automaticamente do ponto onde parou, verificando o SHA-256 completo antes de publicar o arquivo final.

### Faster-Whisper falha em CUDA no Windows (`cublas64_12.dll` ausente)
- **Solução:** use `--device auto` (faz fallback seguro para CPU `int8`) ou instale os binários cuBLAS 12 compatíveis no ambiente de transcrição.

### Variáveis de endereço loopback
Você pode customizar portas locais mantendo segurança estrita em loopback (`127.0.0.1` / `localhost` / `::1`):
- `IA_OLLAMA_URL` (padrão `http://127.0.0.1:11434`)
- `IA_COMFYUI_URL` (padrão `http://127.0.0.1:8188`)
- `IA_N8N_URL` (padrão `http://127.0.0.1:5678`)
- `IA_PDF_URL` (padrão `http://127.0.0.1:8080`)
- `IA_VOICE_URL` (padrão `http://127.0.0.1:18888`)
