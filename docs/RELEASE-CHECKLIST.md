# v1.0.0 — Readiness Checklist

## Complete in the `v1.0.0` release

- **Portability & Packaging:** independent source tree, external config (`config_store.py`) and history/model stores, zero project credentials, optional `setup.py` console entry points (`ia-local`, `ia-local-ui`) with zero mandatory external dependencies.
- **Reproducibility:** hash-locked optional dependency files (`locks/pdf.txt`, `locks/stt.txt`, `locks/bench.txt`, `locks/voice.txt`) and commit-pinned SHA-256 model packs (`modelpacks.json`, strictly `.safetensors` and `.gguf`).
- **Automated Verification:** 100+ unit and loopback integration tests (`unittest`), synthetic PDF merge, exact normalized CPU transcription fixture, CPU fallback after explicit CUDA failure, live loopback RFC 6455 WebSocket & SSE/NDJSON streaming tests, SQLite v0.3.0→v1.0.0 schema migration test, headless Web Studio (`web_ui.py --validate-ui`) and Tk helper (`demo_gui.py --validate-ui`) checks.
- **Security & Governance:** strict loopback-only URL validation, per-session CSRF token (`X-Community-Token`), secret-key write refusal in `config_store.py`, no-overwrite output guards, MIT license for original code/docs, third-party notices in [THIRD-PARTY.md](../THIRD-PARTY.md), SemVer contract in [STABILITY.md](STABILITY.md), and source-only `audit_release.py` (0 findings).
- **Voice Advisory Hold Maintained:** legacy Chatterbox (`narrate`) remains paused per [SECURITY.md](../SECURITY.md); advisory-free optional local narration is provided separately via `speak` (Piper ONNX / `espeak-ng` / Windows SAPI).
- **CI Matrix:** pinned GitHub Actions workflow validating `windows-latest` and `ubuntu-latest` on Python `3.11` and `3.12`.

## Ongoing Post-1.0 Community Validation

- Expand live hardware measurements across AMD ROCm/DirectML, Intel Arc XPU, Apple Silicon MPS, and 4–6 GB GPUs in [VALIDATION.md](VALIDATION.md) and [INTEGRATIONS.md](INTEGRATIONS.md).
- Keep binary wheels, CUDA drivers, and model weights excluded from source releases unless separately reviewed for license/redistribution obligations.
