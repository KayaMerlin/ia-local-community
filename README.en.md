# IA-Local-Community

[Português](README.md) · [Demo](docs/demo/README.md) · [Measured validation](docs/VALIDATION.md) · [Licensing](COPYRIGHT.md) · [Roadmap](ROADMAP.md)

A local, modular toolbox for coding, images, experimental audio/video, transcription, speech, automation, and PDFs.

**v0.1.0 candidate.** The CLI connects to local services and keeps model weights outside the distribution. On the RTX 3060 Ti with 8 GB VRAM we verified OpenCode tool-based reading via Ollama, SD 1.5 FP16 image generation at 512 px, CPU transcription and local PDF merging. See the [integration matrix](docs/INTEGRATIONS.md) for the tested scope.

Run **python demo_gui.py** with Tk to see the standalone graphical demo. It lets you browse modules and copy commands. Launching processes and installing models remain explicit terminal operations.

![IA-Local-Community command preview](docs/demo/community-overview.jpg)

## Install only the modules you need

Use Python 3.11 or 3.12. Create a virtual environment with **python -m venv .venv**, then activate it. Use **python community.py doctor** to check loopback services. Install optional packages using **python -m pip install --require-hashes -r locks/stt.txt** or **locks/pdf.txt**. For measurements use **locks/bench.txt**. The clean Windows test covered STT, PDF, and measurement packages. Missing cuBLAS 12 prevented GPU STT here, and automatic mode completed on CPU.

- **Coding:** Install OpenCode and Ollama. Run **ollama pull qwen3:1.7b** and **python community.py code ./project --model qwen3:1.7b**. Review OpenCode approval settings, plugins and project configuration. The verified example used a read tool in a synthetic project.
- **Images:** Start ComfyUI with the **sd15-base** pack. Use **python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "A mountain at sunrise" --size 512**. Check the queue ID in ComfyUI.
- **Transcription:** **python community.py transcribe audio.wav --model small --device cpu --language en** exports text, SRT and JSON.
- **Voice:** Experimental narration is on hold because of dependency advisories. Optional real-time voice conversion points to a separate unverified service.
- **Automation:** **python community.py automation my-flow data.json** calls a local n8n webhook that you configure; review any downstream external connections.
- **PDFs:** **python community.py pdf-merge merged.pdf first.pdf second.pdf** merges files offline. **python community.py url pdf** shows the URL for a separately installed Stirling PDF.

Use IA_OLLAMA_URL, IA_COMFYUI_URL, IA_N8N_URL, IA_PDF_URL, and IA_VOICE_URL to override loopback addresses. Transcription and speech models may download on first use.

## Models and limited hardware

Run **python modelpacks.py list** and **python modelpacks.py plan sd15-base --store MODELS_DIR**. The model store must already exist outside this checkout and be configured in ComfyUI. Review the terms, then use **python modelpacks.py install sd15-base --store MODELS_DIR --accept-license**. The installer checks free disk space with a 2 GiB reserve, verifies SHA-256, and refuses to overwrite incompatible files. If a transfer fails, obtain the exact file from the pinned source, put it under **checkpoints/** and run **python modelpacks.py verify sd15-base --store MODELS_DIR** before using it.

- On CPU or 6 GB GPUs, start with CPU int8 transcription, a small text model and 512 px batch-one images with the optional **sd15-base** pack (1.99 GiB on disk). Rendering was verified on an 8 GB GPU. Configure offload in ComfyUI.
- On 8–12 GB GPUs, measure at 512 px before increasing resolution. The CLI checks the queue and free VRAM. Other clients can still submit work independently. **--allow-low-memory** allows a deliberate CPU or offload attempt.
- The **minimax-h3-singularity-v2-q3** pack is experimental. It uses 28.32 GiB of disk, native H3 ComfyUI nodes and a compatible GGUF loader. Installation requires **--allow-experimental** and explicit acceptance of the upstream territorial license. Treat 12 GiB VRAM and 32 GiB RAM as attempt targets. Smaller setups remain unverified.

**python community.py video-smoke --allow-experimental --prompt "A red paper boat drifts across a puddle" --seed 42 --measure** submits a source-generated audio/video graph at 320×192 with 22 frames and two sampling steps. Optionally add **--reference boat.png** for an authorized image already in the ComfyUI input folder. This is a diagnostic clip below the recommended quality range.

## Repeatable validation

Run **python -B -m unittest discover -s tests** and **python -B audit_release.py** on the clean release tree. Validate the 16 chat benchmark cases with **python -B tests/chat-benchmark-qwen35/run_chat_benchmark.py --validate-only**. For inference select **--model qwen3.5:4b** or **--model qwen3.5:9b** in separate runs. Copy either coding benchmark base into a disposable workspace and run its **run_tests.py** before and after the agent. Baseline failures are intentional. Keep test files unchanged.

For comparable video runs, record model revisions, runtime versions, GPU, RAM, driver, warm/cold state, offload, seed, resolution, frames and steps. The measured wall time includes queue, load and generation. MiniMax hardware validation is pending.

[MIT License](LICENSE) for original code and documentation. See [third-party terms](THIRD-PARTY.md) and the [v0.1.0 release notes](docs/RELEASE-v0.1.0.md).
