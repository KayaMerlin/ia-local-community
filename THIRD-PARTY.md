# Dependências externas / Third-party components

Estes componentes são instalados separadamente pelo usuário. As licenças abaixo valem para o componente indicado e não concedem licença para pesos, vozes, plugins ou extensões. / Users install these components separately. The terms below apply to each named component. Models, voices and extensions have separate terms.

- [OpenCode](https://github.com/anomalyco/opencode/blob/dev/LICENSE) and [Ollama](https://github.com/ollama/ollama/blob/main/LICENSE) — MIT. OpenCode resolves its provider packages separately. Model terms depend on the installed tag. Optional loopback OpenAI-compatible servers such as [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) (MIT) are installed separately by the user.
- [Piper TTS](https://github.com/rhasspy/piper/blob/master/LICENSE.md) — MIT (optional external CLI for `community.py speak`, installed separately alongside voice `.onnx` models with their own terms). [espeak-ng](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING) (GPL-3.0) and [FFmpeg](https://ffmpeg.org/legal.html) (LGPL/GPL depending on user build) are optional external CLI executables invoked via subprocess and never bundled.
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE) — GPL-3.0. This project calls its loopback HTTP API. [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) and any H3-specific fork need release-specific review before a compatibility recommendation. No custom node is packaged.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE) — MIT. Runtime dependencies include CTranslate2, PyAV and associated native libraries. Accelerator libraries and model terms are separate.
- [Chatterbox](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE) — MIT for the upstream code. PyTorch, torchaudio, audio libraries, upstream weights and reference voices have separate distribution considerations. The public package is selected independently from any local checkout.
- [pypdf](https://github.com/py-pdf/pypdf/blob/main/LICENSE) — BSD-3-Clause.
- [n8n](https://github.com/n8n-io/n8n/blob/master/LICENSE.md) — Sustainable Use License and separate enterprise terms. Optional external service with use restrictions. This repository supplies a loopback webhook client.
- [Stirling PDF](https://www.stirling.com/open-core) — MIT core and separate terms for proprietary components. Optional external PDF UI.
- [W-Okada Voice Changer](https://github.com/w-okada/voice-changer/blob/master/LICENSE) — upstream MIT notices and bundled component notices. Review the exact server/client release, voice conversion engine and each voice separately. Optional external service.

## Pesos / Weights

- [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) — upstream Apache-2.0. The test used the corresponding [Ollama package](https://ollama.com/library/qwen3:1.7b), with model weights obtained from the registry at runtime.

- [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) — CreativeML Open RAIL++-M. The installer downloads the pinned file directly from the upstream repository after acceptance.
- [Stable Diffusion 1.5 FP16](https://huggingface.co/Comfy-Org/stable-diffusion-1.5) — CreativeML Open RAIL-M. The pinned source is the documented FP16 conversion published by Comfy-Org. Both base model packs are general-purpose and do not enforce an output safety filter by themselves.
- [ControlNet v1.1 SD 1.5 Canny (FP16 safetensors)](https://huggingface.co/lllyasviel/ControlNet-v1-1) — CreativeML Open RAIL-M. Optional experimental pack (`sd15-controlnet-canny`) referencing the pinned safetensors FP16 conversion in [comfyanonymous/ControlNet-v1-1_fp16_safetensors](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors).
- [Wan 2.1 (Comfy-Org repackaged)](https://huggingface.co/Comfy-Org/Wan-2.1) — Apache-2.0. Optional experimental video pack (`wan21-t2v-1.3b`) referencing pinned FP16 1.3B diffusion, UMT5-XXL FP8 scaled text encoder, and Wan 2.1 VAE weights.
- [LTX-Video](https://huggingface.co/Lightricks/LTX-Video/blob/main/LICENSE) and [T5-XXL FP8 text encoder](https://huggingface.co/comfyanonymous/flux_text_encoders) — LTX-Video Community License for Lightricks weights and Apache-2.0 for T5-XXL. Optional experimental video pack (`ltxv-2b-distilled-fp8`).
- [Hugging Face Hub REST API](https://huggingface.co/docs/hub/api) — public metadata and download API used by `model_registry.py`. Individual repositories remain subject to their own upstream licenses and terms of use.
- [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) — Community License with territorial and use restrictions. The model pack contains URLs, sizes and hashes for [Abiray's derivative quantization](https://huggingface.co/Abiray/Minimax-h3-Singularity-V2-Pruned-GGUF) and the [ComfyUI support weights](https://huggingface.co/Comfy-Org/MiniMax-H3). Review both the derivative and base model terms before downloading or using. The upstream license excludes specified territories from its automatic grant.

The release tree contains original example graph code. Third-party workflows, installer archives, media examples and model weights are outside the distribution. The [dependency inventory](docs/dependency-metadata.json) covers every version in the hash locks and records PyPI declarations for each. Missing or ambiguous declarations, native wheels such as PyAV, proprietary NVIDIA components, and release-specific notices are review gates. Package registry metadata does not substitute for the license text and notices shipped with the exact wheel. Optional upstream services are installed independently. Ollama 0.40.2 was the isolated runtime tested.

The tested Windows wheel metadata contained license or notice files for pypdf, faster-whisper, psutil, PyAV, ONNX Runtime, Chatterbox, PyTorch, torchaudio and soxr. The CTranslate2 wheel did not list a file with one of those names. This is an inventory, not clearance to redistribute the wheels or their native libraries.

## Resolution of the 14 missing PyPI declarations

Checked the license members from exact public wheel archives. The earlier dependency inventory preserves the unmodified registry declarations.

- **Chatterbox 0.1.7:** MIT notice in the wheel. See also [upstream license](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE).
- **CUDA Toolkit metapackage 13.2.2:** 2.6 kB wheel with no license member found. Treat as NVIDIA packaging metadata. Keep outside redistribution and retain the [CUDA Toolkit terms](https://docs.nvidia.com/cuda/eula/index.html) for its dependencies.
- **cuBLAS, CUPTI, CUDA NVRTC, CUDA runtime, cuFFT, cuFile, cuSolver, cuSparse:** the eight reviewed wheels each shipped an end-user license agreement. Treat as proprietary NVIDIA components under their shipped terms, not as MIT dependencies.
- **cuDNN 13 wheel:** NVIDIA SDK agreement. See [cuDNN terms](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html).
- **NCCL 13 wheel:** NVIDIA copyright notice and upstream [BSD-3-Clause redistribution terms](https://github.com/NVIDIA/nccl/blob/master/LICENSE.txt). Retain notices if ever distributed.
- **NVSHMEM 13 wheel:** shipped NVIDIA end-user license agreement. Keep it outside the source release.
- **NVTX 13 wheel:** Apache license text in the exact wheel. Preserve all related notices if ever distributed.

None of these 14 entries is a required dependency of the stable installation path. The wheel selection was x86-64 or platform-independent.

## Native-component boundary

PyAV reports BSD-3-Clause for its wrapper. The tested Windows libavcodec 62.28.103 reported LGPL v3 or later and no GPL or nonfree build flag. Its wheel also contains other codec DLLs, including x264 and x265. Their notices and any applicable source obligations require separate review before redistribution. CTranslate2 has an [upstream MIT license](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE) but the scanned Windows wheel had no matching license member. CUDA drivers, codecs, portable backends, voice weights and wheels are excluded from the source release. The [voice hold](SECURITY.md) addresses security advisories separately from licensing.
