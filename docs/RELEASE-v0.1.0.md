# IA-Local-Community v0.1.0

The first source release provides a modular CLI for local AI workflows. Install the runtimes you need and keep model weights in a separate store. Downloads are pinned by revision and verified by SHA-256.

## Validated on Windows

- Read a synthetic file through a real OpenCode tool call backed by Ollama and Qwen3 1.7B. Editing and shell workflows are outside this validation.
- Generated a 512×512 image with ComfyUI 0.46.0 and Stable Diffusion 1.5 FP16 on an RTX 3060 Ti with 8 GB VRAM. Verified a fresh download of the pinned checkpoint.
- Transcribed a clearly spoken synthetic English fixture on CPU and verified the text. CUDA transcription was unavailable in the tested environment. Automatic mode fell back to CPU.
- Merged synthetic PDFs locally and ran the offline test suite and benchmark-input validation.

## Experimental and optional

MiniMax H3 and the Tk demonstration are experimental. Narration is on hold due to dependency advisories. SDXL, real-time voice conversion, n8n, and Stirling PDF are outside the verified baseline. The project makes no support claim for 6 GB GPUs.

Start with the [README](../README.en.md), review the [integration matrix](INTEGRATIONS.md), and see [measured results](VALIDATION.md). Original code and documentation are MIT-licensed. [Third-party components and weights](../THIRD-PARTY.md) retain their own terms and are installed separately.
