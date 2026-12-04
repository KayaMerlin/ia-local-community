# Stability & SemVer Guarantee — v1.0.0

Starting with **`v1.0.0`**, IA-Local-Community follows [Semantic Versioning 2.0.0](https://semver.org/) for its core CLI, local HTTP API, configuration schema, SQLite history schema, and security invariants.

## Guaranteed Stable Across `1.x`

1. **Loopback-Only, Opt-in Cloud & Zero-Secret Security Invariants**
   - Every local service URL (`IA_OLLAMA_URL`, `IA_OPENAI_URL`, `IA_COMFYUI_URL`, `IA_N8N_URL`, `IA_PDF_URL`, `IA_VOICE_URL`, and `config.json`) remains strictly restricted to loopback HTTP (`127.0.0.1`, `localhost`, `::1`) with no credentials or path traversal.
   - Optional BYOK cloud APIs (`cloud_client.py`, added in `v1.1.0`) stay **disabled by default** and require explicit opt-in (`--allow-cloud`, plus `--allow-cloud-docs` for local document excerpts). Only HTTPS allowlisted provider hosts are contacted (redirects disabled) and API keys are read exclusively from environment variables.
   - `config_store.py` never writes sensitive keys (`HF_TOKEN`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, passwords, secrets) to disk and refuses paths inside the repository tree.
   - Verified model packs (`modelpacks.py` / `modelpacks.json`) require 40-character commit revisions, exact LFS SHA-256 digests, and safe weight extensions (`.safetensors`, `.gguf`) — pickle-based `.pth`/`.ckpt` files are never auto-downloaded.
   - Web Studio POST endpoints require a per-session `X-Community-Token` header and bind strictly to loopback.

2. **CLI Compatibility (`community.py` / `ia-local`)**
   - Core subcommands (`doctor`, `setup`, `config`, `presets`, `hardware`, `ui`, `gui`, `url`, `models`, `chat`, `enhance-prompt`, `code`, `image`, `upscale`, `flux-image`, `workflow`, `video`, `docs-qa`, `speak`, `pipeline`, `history`, `pdf-merge`, `automation`, `transcribe`) preserve documented flags and exit codes (`0` on success, `1` on error) throughout `1.x`.
   - `doctor --json` preserves top-level keys (`version`, `python`, `platform`, `hardware`, `executables`, `optional_packages`, `services`, `disk`, `readiness_score`, `next_steps`). New keys may be added in minor releases without removing existing ones.

3. **Persistent External Data Schemas**
   - `config.json` (`schema_version: 1`) and `history_store.py` SQLite tables evolve only through backward-compatible, idempotent migrations (`ALTER TABLE ... ADD COLUMN` with defaults). Databases created in `v0.3.0` upgrade cleanly on first open in `v1.0.0`.
   - Export/output operations refuse to overwrite existing files by default and refuse destinations inside the repository checkout.

4. **Honest Hardware Scope**
   - `v1.0.0` guarantees stability of the **orchestrator, CLI, Web Studio, security model, and verified offline/loopback contracts**.
   - Live end-to-end GPU measurements remain explicitly separated from offline-tested experimental backends in [INTEGRATIONS.md](INTEGRATIONS.md) and [VALIDATION.md](VALIDATION.md).

---

## Contrato de Estabilidade (PT-BR)

A partir da **`v1.0.0`**, o IA-Local-Community segue **SemVer 2.0.0**:
- Subcomandos CLI, formato JSON de `doctor --json`, rotas locais do Web Studio, `config.json` e o banco SQLite de histórico mantêm compatibilidade retroativa durante toda a série **`1.x`** (migrações SQLite automáticas e não-destrutivas).
- As garantias de segurança (loopback exclusivo, token CSRF por sessão, bloqueio de gravação de segredos em disco, downloads apenas `.safetensors`/`.gguf` com SHA-256 e revisão pinada, e proteção anti-sobrescrita) não serão enfraquecidas.
- O escopo medido em hardware real continua separado com transparência dos fluxos experimentais em [INTEGRATIONS.md](INTEGRATIONS.md).
