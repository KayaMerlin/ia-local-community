# v0.1.0 — readiness checklist

## Complete in the local candidate

- Portability: independent tree, external model stores, no project credentials, no imported Git history.
- Reproducibility: hash locks for PDF, transcription, measurement and voice. Independent clean Windows installs confirmed for these dependency sets.
- Tests: unit suite, synthetic PDF merge, exact normalized CPU transcription on a clear fixture, CPU fallback after an explicit CUDA failure, actual OpenCode read over isolated Ollama, actual ComfyUI SD 1.5 FP16 CUDA generation, Tk widget construction.
- Dependency review: read exact wheel notices for the 14 previously incomplete registry entries. Voice lock advisories are documented and narration is held outside the stable path. The release contains source only.
- Fresh install: the corrected community SD 1.5 FP16 installer downloaded into an empty model store and passed an independent checksum verification.
- Governance: contribution rules, security reporting guidance, change log, roadmap, bilingual readmes, pinned Actions workflow.

## Before publishing

- MIT approved for original project code and documentation. Preserve the copyright notice and third-party credits.
- Keep native wheels and installers out of distribution. A bundled binary release would need a separate exact-component review and notices.
- Review the staged release tree alongside secret scanning and Windows metadata checks. Keep raw measurements, model caches and machine-specific paths outside release artifacts.
- Validate the Windows/Linux CI matrix on the destination repository after it exists. Review permissions and private reporting settings before granting contributors access.
- Make support claims only for measured integrations. The [integration matrix](INTEGRATIONS.md) separates the validated paths from the optional ones.
- Obtain the maintainer's publication authorization and leave PR creation to the maintainer.

## GUI evaluation

The independent Tk prototype provides a module list and command preview. A CLI-first release keeps dependency footprint small and makes model downloads and side effects visible. Tk is available on Windows with the standard Python installer and may require a distro package on Linux. Future work can validate English localization, keyboard and screen-reader use, visual scaling and status updates before adding process controls.
