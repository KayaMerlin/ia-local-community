"""Safe external JSON configuration store for IA-Local-Community v1.0.

Stores non-sensitive user preferences outside the repository tree with atomic
writes, strict loopback validation for service URLs, and explicit rejection of
secret/credential keys.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = 1
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SECRET_KEY_RE = re.compile(r"(?i)(token|secret|password|passwd|api[_-]?key|auth|credential|bearer)")

URL_KEYS = {
    "comfyui_url",
    "ollama_url",
    "openai_url",
    "n8n_url",
    "voice_conversion_url",
    "stirling_pdf_url",
}
PATH_KEYS = {"models_dir", "history_db"}
BOOL_KEYS = {"relay_vram"}
INT_KEYS = {"gpu_index", "web_port"}
FLOAT_KEYS = {"cloud_budget_warn_usd"}
ENUM_KEYS: dict[str, set[str]] = {
    "language": {"pt-BR", "en"},
    "default_llm_backend": {"auto", "ollama", "openai"},
    "default_quality": {"fast-draft", "balanced", "high-detail"},
    "routing_mode": {"local-only", "local-first", "cloud"},
    "default_cloud_provider": {"", "openai", "openrouter", "groq", "deepseek", "gemini", "anthropic", "huggingface"},
}
STRING_KEYS = {
    "default_llm_model",
    "default_cloud_model",
    "default_embed_model",
    "default_checkpoint",
    "default_preset",
    "default_tts_engine",
}

ALLOWED_KEYS = URL_KEYS | PATH_KEYS | BOOL_KEYS | INT_KEYS | FLOAT_KEYS | set(ENUM_KEYS) | STRING_KEYS

DEFAULTS: dict[str, Any] = {
    "language": "pt-BR",
    "comfyui_url": "http://127.0.0.1:8188",
    "ollama_url": "http://127.0.0.1:11434",
    "openai_url": "http://127.0.0.1:8081",
    "n8n_url": "http://127.0.0.1:5678",
    "voice_conversion_url": "http://127.0.0.1:18888",
    "stirling_pdf_url": "http://127.0.0.1:8080",
    "models_dir": "",
    "history_db": "",
    "routing_mode": "local-only",
    "default_llm_backend": "auto",
    "default_llm_model": "",
    "default_cloud_provider": "",
    "default_cloud_model": "",
    "default_embed_model": "nomic-embed-text",
    "cloud_budget_warn_usd": 1.0,
    "default_checkpoint": "",
    "default_preset": "",
    "default_quality": "balanced",
    "default_tts_engine": "auto",
    "relay_vram": True,
    "gpu_index": 0,
    "web_port": 8765,
}


def _ensure_external_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == ROOT or resolved.is_relative_to(ROOT):
        raise ValueError(f"{label} must stay outside the repository directory.")
    return resolved


def default_config_path() -> Path:
    env = os.environ.get("IA_CONFIG_FILE", "").strip()
    if env:
        return _ensure_external_path(Path(env), "Config file")
    try:
        if os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    except RuntimeError:
        base = Path(tempfile.gettempdir())
    candidate = (base / "ia-local-community" / "config.json").resolve()
    if candidate.is_relative_to(ROOT):
        candidate = (Path(tempfile.gettempdir()) / "ia-local-community" / "config.json").resolve()
    return candidate


def _validate_loopback_http(url: str, key: str) -> str:
    clean = str(url or "").strip().rstrip("/")
    if not clean:
        return DEFAULTS[key]
    parsed = urlsplit(clean)
    if parsed.scheme != "http" or parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError(f"{key} must be a local loopback http:// URL (127.0.0.1, localhost, or ::1).")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"{key} cannot include credentials, query strings, or fragments.")
    return clean


def _coerce_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on", "sim"}:
            return True
        if low in {"0", "false", "no", "off", "nao", "não"}:
            return False
    raise ValueError(f"{key} expects a boolean (true/false).")


def validate_setting(key: str, value: Any) -> Any:
    clean_key = str(key or "").strip()
    if not clean_key:
        raise ValueError("Configuration key cannot be empty.")
    if SECRET_KEY_RE.search(clean_key):
        raise ValueError(f"Refusing to store sensitive key '{clean_key}' in config.json; use environment variables.")
    if clean_key not in ALLOWED_KEYS:
        raise ValueError(f"Unknown configuration key '{clean_key}'. Allowed: {', '.join(sorted(ALLOWED_KEYS))}")

    if clean_key in URL_KEYS:
        return _validate_loopback_http(str(value), clean_key)
    if clean_key in PATH_KEYS:
        raw = str(value or "").strip()
        if not raw:
            return ""
        return str(_ensure_external_path(Path(raw), clean_key))
    if clean_key in BOOL_KEYS:
        return _coerce_bool(value, clean_key)
    if clean_key in INT_KEYS:
        try:
            num = int(str(value).strip())
        except ValueError as exc:
            raise ValueError(f"{clean_key} must be an integer.") from exc
        if clean_key == "gpu_index" and not (0 <= num <= 64):
            raise ValueError("gpu_index must be between 0 and 64.")
        if clean_key == "web_port" and not (1024 <= num <= 65535):
            raise ValueError("web_port must be between 1024 and 65535.")
        return num
    if clean_key in FLOAT_KEYS:
        try:
            fnum = float(str(value).strip())
        except ValueError as exc:
            raise ValueError(f"{clean_key} must be a number.") from exc
        if not (0.0 <= fnum <= 10000.0):
            raise ValueError(f"{clean_key} must be between 0.0 and 10000.0.")
        return round(fnum, 4)
    if clean_key in ENUM_KEYS:
        text = str(value or "").strip()
        if text not in ENUM_KEYS[clean_key]:
            raise ValueError(f"{clean_key} must be one of: {', '.join(sorted(ENUM_KEYS[clean_key]))}")
        return text
    text = str(value or "").strip()
    if len(text) > 256:
        raise ValueError(f"{clean_key} is too long (max 256 chars).")
    return text


def validate_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Configuration payload must be a JSON object.")
    clean: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "schema_version":
            continue
        clean[key] = validate_setting(key, value)
    return clean


def load_raw_overrides(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = _ensure_external_path(Path(path), "Config file") if path else default_config_path()
    if not cfg_path.is_file():
        return {}
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else payload
    validated: dict[str, Any] = {}
    for key, value in settings.items():
        if key in ALLOWED_KEYS:
            try:
                validated[key] = validate_setting(key, value)
            except ValueError:
                continue
    return validated


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    merged = dict(DEFAULTS)
    merged.update(load_raw_overrides(path))
    return merged


def save_config(updates: dict[str, Any], path: Path | str | None = None, *, replace: bool = False) -> dict[str, Any]:
    cfg_path = _ensure_external_path(Path(path), "Config file") if path else default_config_path()
    validated_updates = validate_config_dict(updates)
    current = {} if replace else load_raw_overrides(cfg_path)
    current.update(validated_updates)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {"schema_version": SCHEMA_VERSION, "settings": current}
    data = json.dumps(envelope, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".cfg_", suffix=".tmp", dir=str(cfg_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
        os.replace(tmp_name, cfg_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return load_config(cfg_path)


def set_setting(key: str, value: Any, path: Path | str | None = None) -> dict[str, Any]:
    return save_config({key: value}, path=path)


def unset_setting(key: str, path: Path | str | None = None) -> dict[str, Any]:
    clean_key = str(key or "").strip()
    if clean_key not in ALLOWED_KEYS:
        raise ValueError(f"Unknown configuration key '{clean_key}'.")
    cfg_path = _ensure_external_path(Path(path), "Config file") if path else default_config_path()
    current = load_raw_overrides(cfg_path)
    current.pop(clean_key, None)
    return save_config(current, path=cfg_path, replace=True)


def reset_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = _ensure_external_path(Path(path), "Config file") if path else default_config_path()
    if cfg_path.exists():
        cfg_path.unlink()
    return dict(DEFAULTS)


def get_setting(key: str, *, env_var: str | None = None, default: Any = None, path: Path | str | None = None) -> Any:
    """Resolve a setting with deterministic precedence: env var > config.json > default."""
    if env_var:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return validate_setting(key, env_val) if key in ALLOWED_KEYS else env_val
    overrides = load_raw_overrides(path)
    if key in overrides and overrides[key] != "":
        return overrides[key]
    if default is not None:
        return default
    return DEFAULTS.get(key)


def export_config(out_path: Path | str, path: Path | str | None = None) -> Path:
    target = _ensure_external_path(Path(out_path), "Export destination")
    if target.exists():
        raise FileExistsError(f"Export destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    envelope = {"schema_version": SCHEMA_VERSION, "settings": load_config(path)}
    target.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def import_config(in_path: Path | str, path: Path | str | None = None) -> dict[str, Any]:
    src = Path(in_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Config import file not found: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Imported config must be a JSON object.")
    settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else payload
    return save_config(settings, path=path, replace=True)
