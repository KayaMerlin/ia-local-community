# Guia Multi-GPU / Multi-GPU Hardware Optimization Guide

Execute `python community.py hardware` para detectar sua GPU, VRAM e RAM automaticamente e gerar as flags recomendadas. / Run `python community.py hardware` to detect your GPU, VRAM, and RAM automatically.

---

## 1. Matriz por Fabricante / Vendor Matrix

### NVIDIA (CUDA)
- **Pascal / Turing (GTX 10/16, RTX 20, CC 6.x–7.5):** use pesos FP16 ou GGUF Q4_K_M; sem suporte nativo a FP8/BF16 rápido. ComfyUI: `--lowvram --fp16-vae --force-fp16` (4–6 GB) ou `--normalvram --use-pytorch-cross-attention` (8+ GB).
- **Ampere (RTX 30 — ex. RTX 3060 Ti 8 GB, RTX 3060 12 GB, CC 8.6):** suporte excelente a FP16/BF16 e PyTorch SDPA (`--use-pytorch-cross-attention`). Não possui tensor cores FP8/NVFP4 nativos: modelos NVFP4 (como Qwen3-VL NVFP4 do MiniMax H3) exigem dequantização com maior consumo de memória. Prefira FP16, FP8 escalado com offload ou GGUF Q4/Q5.
- **Ada Lovelace (RTX 40, CC 8.9):** suporte nativo a FP8 (ótimo para UMT5 FP8, T5 FP8 e LTX-Video FP8).
- **Blackwell (RTX 50, CC 12.0):** suporte nativo a FP8 e NVFP4.

### AMD Radeon (ROCm & DirectML)
- **Linux (ROCm):** prefira PyTorch com ROCm e ComfyUI com `--use-pytorch-cross-attention` e `PYTORCH_TUNABLEOP_ENABLED=1`. Em placas RDNA2/RDNA3 não listadas oficialmente, configure `HSA_OVERRIDE_GFX_VERSION` conforme sua arquitetura (ex.: `10.3.0` para RX 6000, `11.0.0` para RX 7000).
- **Windows (DirectML / Vulkan):**
  - **ComfyUI:** inicie com `--directml --lowvram --disable-smart-memory --fp16-vae`, mantenha `batch_size=1` e ative `--tiled-vae` acima de 512 px.
  - **Ollama:** versões recentes do Ollama no Windows oferecem aceleração Vulkan/ROCm para GPUs AMD suportadas.

### Intel Arc / Iris (XPU & DirectML)
- **Intel Arc (A380 / A750 / A770 / B580):** use a build Intel XPU do PyTorch/ComfyUI com `--use-pytorch-cross-attention --bf16-unet` (e `--lowvram` em placas de 6–8 GB), ou `--directml --lowvram --disable-smart-memory` no Windows se usar DirectML.

### Apple Silicon (M1 / M2 / M3 / M4 — Metal / MPS)
- Memória unificada é compartilhada entre CPU e GPU (~70% disponível ao Metal).
- **ComfyUI:** defina `PYTORCH_ENABLE_MPS_FALLBACK=1` e inicie com `--force-fp16 --use-pytorch-cross-attention`.
- **Ollama:** aceleração Metal nativa; ajuste `OLLAMA_KV_CACHE_TYPE=q8_0` e `OLLAMA_FLASH_ATTENTION=1` para liberar memória para contextos longos.

### CPU-Only (Sem GPU dedicada)
- **ComfyUI:** `--cpu --fp32-vae`, imagens 512×512 com `--tiled-vae`, vídeo via `--backend sequence`.
- **Ollama:** modelos quantizados Q4 de 0.5B a 3B (`qwen2.5:0.5b`, `qwen3:1.7b`, `llama3.2:3b`).
- **Transcrição:** Faster-Whisper `--device cpu` (`int8`) com `tiny` ou `small`.

---

## 2. Otimizações Universais que Funcionam em Quase Todas as GPUs

1. **Ollama (reduz uso de VRAM em 30–50% em contextos longos):**
   ```text
   OLLAMA_FLASH_ATTENTION=1
   OLLAMA_KV_CACHE_TYPE=q8_0
   OLLAMA_MAX_LOADED_MODELS=1
   OLLAMA_NUM_PARALLEL=1
   ```
2. **ComfyUI em séries contínuas (evita OOM na 2ª imagem):**
   - Use `--free-vram` (chama `POST /free` no ComfyUI entre frames).
   - Use `--tiled-vae` (`VAEDecodeTiled`) para qualquer resolução ≥ 768 px em placas de 4–8 GB e em todos os vídeos.
3. **Vídeo em GPUs de 6–8 GB:**
   - Sempre mantenha `--clip-device cpu` para que o encoder de texto (UMT5 / T5 / Qwen3-VL) fique na RAM do sistema e deixe a VRAM livre para o modelo de difusão.
   - Feche abas pesadas de navegador e jogos (no Windows, o desktop + navegador facilmente consomem 2–3 GiB de VRAM).
