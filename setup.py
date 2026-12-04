"""Installable source packaging for IA-Local-Community v1.1.0 (zero required dependencies)."""
from pathlib import Path
from setuptools import setup

ROOT = Path(__file__).resolve().parent
README = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="ia-local-community",
    version="1.1.0",
    description="Local-first AI orchestrator, multi-GPU optimizer, opt-in BYOK cloud hybrid, Web Studio, and pipelines.",
    long_description=README,
    long_description_content_type="text/markdown",
    license="MIT",
    python_requires=">=3.11",
    py_modules=[
        "audit_release",
        "benchmark",
        "cloud_client",
        "comfy_ws",
        "community",
        "config_store",
        "demo_gui",
        "hardware",
        "history_store",
        "llm_client",
        "model_registry",
        "modelpacks",
        "pipelines",
        "presets",
        "tts_local",
        "web_ui",
        "workflows",
    ],
    install_requires=[],
    extras_require={
        "pdf": ["pypdf>=7.0,<8.0"],
        "stt": ["faster-whisper>=1.2,<2.0"],
    },
    entry_points={
        "console_scripts": [
            "ia-local=community:main",
            "ia-local-ui=web_ui:main",
        ],
    },
)
