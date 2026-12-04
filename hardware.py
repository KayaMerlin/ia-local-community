"""Cross-vendor GPU/RAM detection and optimization profiles for local AI workloads."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any


@dataclass(frozen=True)
class GPUDevice:
    name: str
    vendor: str  # nvidia, amd, intel, apple, cpu, unknown
    backend: str  # cuda, rocm, directml, xpu, mps, cpu
    vram_total_mib: int
    vram_free_mib: int | None = None
    vram_used_mib: int | None = None
    driver: str | None = None
    compute_capability: str | None = None
    unified_memory: bool = False
    source: str = "probe"

    @property
    def supports_native_fp8(self) -> bool:
        if self.vendor != "nvidia" or not self.compute_capability:
            return False
        parts = _parse_cc(self.compute_capability)
        return parts is not None and parts >= (8, 9)

    @property
    def supports_native_fp4(self) -> bool:
        if self.vendor != "nvidia" or not self.compute_capability:
            return False
        parts = _parse_cc(self.compute_capability)
        return parts is not None and parts >= (12, 0)


@dataclass(frozen=True)
class HardwareProfile:
    tier: str
    label_pt: str
    label_en: str
    primary_gpu: GPUDevice | None
    gpus: list[GPUDevice]
    ram_total_mib: int
    ram_available_mib: int
    comfyui_args: list[str]
    comfyui_env: dict[str, str]
    ollama_env: dict[str, str]
    recommended_num_ctx: int
    image_defaults: dict[str, Any]
    video_defaults: dict[str, Any]
    whisper_defaults: dict[str, Any]
    vram_thresholds_mib: dict[str, int]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "label_pt": self.label_pt,
            "label_en": self.label_en,
            "primary_gpu": asdict(self.primary_gpu) if self.primary_gpu else None,
            "gpus": [asdict(gpu) for gpu in self.gpus],
            "ram_total_mib": self.ram_total_mib,
            "ram_available_mib": self.ram_available_mib,
            "comfyui_args": list(self.comfyui_args),
            "comfyui_env": dict(self.comfyui_env),
            "ollama_env": dict(self.ollama_env),
            "recommended_num_ctx": self.recommended_num_ctx,
            "image_defaults": dict(self.image_defaults),
            "video_defaults": dict(self.video_defaults),
            "whisper_defaults": dict(self.whisper_defaults),
            "vram_thresholds_mib": dict(self.vram_thresholds_mib),
            "warnings": list(self.warnings),
        }


def _parse_cc(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"(\d+)\.(\d+)", value.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _run_cmd(command: list[str], timeout: float = 4.0) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return completed.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def detect_ram_mib() -> tuple[int, int]:
    """Return (total_mib, available_mib) using stdlib only."""
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // 1024**2), int(stat.ullAvailPhys // 1024**2)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            total = avail = 0
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        total = int(line.split()[1]) // 1024
                    elif line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) // 1024
            if total > 0:
                return total, avail or total // 2
        except OSError:
            pass
    elif sys.platform == "darwin":
        out = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            total = int(out.strip()) // 1024**2
            return total, int(total * 0.65)
    return 8192, 4096


def _classify_vendor(name: str, reported_type: str = "") -> tuple[str, str]:
    lowered = f"{name} {reported_type}".casefold()
    if "nvidia" in lowered or "geforce" in lowered or "rtx" in lowered or "gtx" in lowered or "quadro" in lowered or "tesla" in lowered:
        return "nvidia", "cuda"
    if "amd" in lowered or "radeon" in lowered or "rx " in lowered:
        if sys.platform == "win32" and "rocm" not in lowered and "hip" not in lowered:
            return "amd", "directml"
        return "amd", "rocm"
    if "intel" in lowered or "arc" in lowered or "iris" in lowered or "uhd" in lowered or reported_type == "xpu":
        if "arc" in lowered or reported_type == "xpu":
            return "intel", "xpu"
        return "intel", "directml" if sys.platform == "win32" else "xpu"
    if "apple" in lowered or reported_type == "mps":
        return "apple", "mps"
    if reported_type in {"privateuseone", "directml", "dml"}:
        return "unknown", "directml"
    if reported_type == "cpu":
        return "cpu", "cpu"
    return "unknown", "cuda" if reported_type == "cuda" else "cpu"


def probe_nvidia_gpus() -> list[GPUDevice]:
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    out = _run_cmd([
        tool,
        "--query-gpu=name,memory.total,memory.free,memory.used,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return []
    devices: list[GPUDevice] = []
    for raw_line in out.splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 5:
            continue
        try:
            total = int(float(parts[1]))
            free = int(float(parts[2]))
            used = int(float(parts[3]))
        except ValueError:
            continue
        driver = parts[4] if parts[4] and parts[4] != "[N/A]" else None
        cc = parts[5] if len(parts) > 5 and parts[5] != "[N/A]" else None
        devices.append(
            GPUDevice(
                name=parts[0],
                vendor="nvidia",
                backend="cuda",
                vram_total_mib=total,
                vram_free_mib=free,
                vram_used_mib=used,
                driver=driver,
                compute_capability=cc,
                source="nvidia-smi",
            )
        )
    return devices


def probe_amd_rocm_gpus() -> list[GPUDevice]:
    rocm = shutil.which("rocm-smi")
    if rocm:
        out = _run_cmd([rocm, "--showmeminfo", "vram", "--showproductname", "--json"])
        if out:
            try:
                payload = json.loads(out)
            except json.JSONDecodeError:
                payload = {}
            devices: list[GPUDevice] = []
            for card_data in payload.values() if isinstance(payload, dict) else []:
                if not isinstance(card_data, dict):
                    continue
                name = (
                    card_data.get("Card series")
                    or card_data.get("Card Series")
                    or card_data.get("Card model")
                    or "AMD Radeon GPU"
                )
                total_b = int(card_data.get("VRAM Total Memory (B)", 0) or 0)
                used_b = int(card_data.get("VRAM Total Used Memory (B)", 0) or 0)
                if total_b <= 0:
                    continue
                total_mib = total_b // 1024**2
                used_mib = used_b // 1024**2
                devices.append(
                    GPUDevice(
                        name=str(name),
                        vendor="amd",
                        backend="rocm",
                        vram_total_mib=total_mib,
                        vram_free_mib=max(0, total_mib - used_mib),
                        vram_used_mib=used_mib,
                        source="rocm-smi",
                    )
                )
            if devices:
                return devices

    amdsmi = shutil.which("amd-smi")
    if amdsmi:
        out = _run_cmd([amdsmi, "static", "--json"])
        if out:
            try:
                payload = json.loads(out)
            except json.JSONDecodeError:
                payload = []
            entries = payload if isinstance(payload, list) else payload.get("gpu_data", []) if isinstance(payload, dict) else []
            devices = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                asic = entry.get("asic") or {}
                vram = entry.get("vram") or {}
                name = str(asic.get("market_name") or asic.get("name") or "AMD Radeon GPU")
                vram_size = vram.get("size")
                if isinstance(vram_size, dict):
                    val = int(vram_size.get("value") or 0)
                    unit = str(vram_size.get("unit") or "MB").upper()
                    total_mib = val * 1024 if unit in {"GB", "GIB"} else (val // 1024**2 if unit == "B" else val)
                else:
                    total_mib = int(vram_size or 0)
                if total_mib <= 0:
                    continue
                devices.append(
                    GPUDevice(
                        name=name,
                        vendor="amd",
                        backend="rocm",
                        vram_total_mib=total_mib,
                        source="amd-smi",
                    )
                )
            if devices:
                return devices
    return []


def probe_intel_xpu_gpus() -> list[GPUDevice]:
    tool = shutil.which("xpu-smi")
    if not tool:
        return []
    out = _run_cmd([tool, "discovery", "--json"])
    if not out:
        return []
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return []
    devices: list[GPUDevice] = []
    for item in payload.get("device_list", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("device_name") or "Intel Arc GPU")
        mem_raw = str(item.get("memory_physical_size_byte") or "0")
        mem_bytes = int(re.sub(r"[^\d]", "", mem_raw) or "0")
        total_mib = mem_bytes // 1024**2 if mem_bytes > 1024**2 else 0
        devices.append(
            GPUDevice(
                name=name,
                vendor="intel",
                backend="xpu",
                vram_total_mib=total_mib,
                source="xpu-smi",
            )
        )
    return devices


def probe_apple_silicon() -> list[GPUDevice]:
    if sys.platform != "darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        return []
    brand = (_run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon").strip()
    total_ram_mib, avail_ram_mib = detect_ram_mib()
    # macOS Metal typically exposes ~70-75% of unified memory as GPU working set
    gpu_budget = int(total_ram_mib * 0.70)
    return [
        GPUDevice(
            name=f"{brand} (Metal / MPS)",
            vendor="apple",
            backend="mps",
            vram_total_mib=gpu_budget,
            vram_free_mib=min(gpu_budget, avail_ram_mib),
            unified_memory=True,
            source="sysctl",
        )
    ]


def probe_windows_video_controllers() -> list[GPUDevice]:
    """Fallback probe on Windows for AMD/Intel/NVIDIA adapters using 64-bit Registry VRAM + WMI."""
    if sys.platform != "win32":
        return []
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        return []
    # Win32_VideoController.AdapterRAM is uint32 (caps at 4 GiB). HardwareInformation.qwMemorySize is 64-bit.
    script = (
        "$reg = @{}; "
        "Get-ItemProperty 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | "
        "ForEach-Object { if ($_.DriverDesc -and $_.'HardwareInformation.qwMemorySize') { "
        "$reg[$_.DriverDesc] = [int64]$_.'HardwareInformation.qwMemorySize' } }; "
        "Get-CimInstance Win32_VideoController | ForEach-Object { "
        "[pscustomobject]@{ Name=$_.Name; AdapterRAM=$_.AdapterRAM; QwMemorySize=$reg[$_.Name]; DriverVersion=$_.DriverVersion } "
        "} | ConvertTo-Json -Compress"
    )
    out = _run_cmd([ps, "-NoProfile", "-Command", script], timeout=6.0)
    if not out or not out.strip():
        return []
    try:
        raw = json.loads(out)
    except json.JSONDecodeError:
        return []
    items = raw if isinstance(raw, list) else [raw]
    devices: list[GPUDevice] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name or any(skip in name.casefold() for skip in ("basic display", "virtual", "parsec", "remote")):
            continue
        vendor, backend = _classify_vendor(name)
        qw_ram = int(item.get("QwMemorySize") or 0)
        adapter_ram = int(item.get("AdapterRAM") or 0)
        best_bytes = qw_ram if qw_ram > adapter_ram else adapter_ram
        vram_mib = best_bytes // 1024**2 if best_bytes > 0 else 0
        source = "win-reg64" if qw_ram > adapter_ram else "wmi"
        devices.append(
            GPUDevice(
                name=name,
                vendor=vendor,
                backend=backend,
                vram_total_mib=vram_mib,
                driver=str(item.get("DriverVersion") or "") or None,
                source=source,
            )
        )
    return devices


def parse_comfyui_devices(system_stats: dict[str, Any]) -> list[GPUDevice]:
    """Extract normalized GPU devices from ComfyUI /system_stats JSON."""
    devices: list[GPUDevice] = []
    for entry in system_stats.get("devices", []):
        if not isinstance(entry, dict):
            continue
        dev_type = str(entry.get("type") or "cpu").casefold()
        name = str(entry.get("name") or dev_type)
        vram_total = int(entry.get("vram_total") or 0) // 1024**2
        vram_free = int(entry.get("vram_free") or 0) // 1024**2
        torch_free = int(entry.get("torch_vram_free") or 0) // 1024**2
        effective_free = min(vram_total, vram_free + torch_free) if vram_total else vram_free
        vendor, backend = _classify_vendor(name, dev_type)
        devices.append(
            GPUDevice(
                name=name,
                vendor=vendor,
                backend=backend,
                vram_total_mib=vram_total,
                vram_free_mib=effective_free,
                vram_used_mib=max(0, vram_total - vram_free) if vram_total else None,
                unified_memory=(backend == "mps"),
                source="comfyui",
            )
        )
    return devices


def detect_gpus(comfyui_stats: dict[str, Any] | None = None) -> list[GPUDevice]:
    """Detect GPUs across NVIDIA, AMD, Intel, Apple Silicon, or ComfyUI stats."""
    found: list[GPUDevice] = []
    found.extend(probe_nvidia_gpus())
    found.extend(probe_amd_rocm_gpus())
    found.extend(probe_intel_xpu_gpus())
    found.extend(probe_apple_silicon())
    if not found and comfyui_stats:
        found.extend([d for d in parse_comfyui_devices(comfyui_stats) if d.backend != "cpu"])
    if not found:
        found.extend(probe_windows_video_controllers())
    # Sort discrete GPUs with highest VRAM first
    found.sort(key=lambda d: (d.backend != "cpu", d.vram_total_mib), reverse=True)
    return found


def classify_tier(primary: GPUDevice | None) -> tuple[str, str, str]:
    if primary is None or primary.backend == "cpu" or primary.vram_total_mib < 3500:
        return "cpu", "CPU / GPU integrada (< 4 GB VRAM)", "CPU / Integrated GPU (< 4 GB VRAM)"
    vram = primary.vram_total_mib
    if vram < 5500:
        return "vram_4gb", "GPU Ultra-Leve (4 GB VRAM)", "Entry GPU (4 GB VRAM)"
    if vram < 7500:
        return "vram_6gb", "GPU Intermediária Leve (6 GB VRAM)", "Low-Mid GPU (6 GB VRAM)"
    if vram < 11000:
        return "vram_8gb", "GPU Intermediária (8 GB VRAM)", "Midrange GPU (8 GB VRAM)"
    if vram < 15000:
        return "vram_12gb", "GPU Avançada (12 GB VRAM)", "Performance GPU (12 GB VRAM)"
    return "vram_16gb_plus", "GPU Alta Capacidade (16+ GB VRAM)", "High-VRAM GPU (16+ GB VRAM)"


def build_profile(
    gpus: list[GPUDevice] | None = None,
    ram_mib: tuple[int, int] | None = None,
    comfyui_stats: dict[str, Any] | None = None,
    gpu_index: int = 0,
) -> HardwareProfile:
    detected = list(gpus) if gpus is not None else detect_gpus(comfyui_stats)
    ram_total, ram_avail = ram_mib if ram_mib is not None else detect_ram_mib()
    if detected:
        idx = max(0, min(int(gpu_index), len(detected) - 1))
        primary = detected[idx]
    else:
        primary = None
    tier, label_pt, label_en = classify_tier(primary)

    warnings: list[str] = []
    comfyui_args: list[str] = []
    comfyui_env: dict[str, str] = {}
    ollama_env: dict[str, str] = {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_NUM_PARALLEL": "1",
    }

    if primary is not None and primary.source == "wmi" and primary.vram_total_mib == 4096:
        warnings.append(
            "Windows WMI caps reported AdapterRAM at 4 GiB. If your GPU has 6–24 GB VRAM, verify with vendor tools or start ComfyUI so /system_stats reports exact VRAM."
        )

    # Vendor-specific ComfyUI flags
    if tier == "cpu" or primary is None:
        comfyui_args = ["--cpu", "--fp32-vae"]
        ollama_env["OLLAMA_KEEP_ALIVE"] = "2m"
    else:
        if primary.vendor == "nvidia":
            if tier == "vram_4gb":
                comfyui_args = ["--lowvram", "--fp16-vae", "--force-fp16", "--preview-method", "none"]
            elif tier == "vram_6gb":
                comfyui_args = ["--lowvram", "--fp16-vae", "--use-pytorch-cross-attention"]
            elif tier == "vram_8gb":
                comfyui_args = ["--normalvram", "--use-pytorch-cross-attention"]
            elif tier == "vram_12gb":
                comfyui_args = ["--normalvram"]
            else:
                comfyui_args = ["--highvram"] if primary.vram_total_mib >= 20000 else ["--normalvram"]

            if not primary.supports_native_fp8:
                warnings.append(
                    f"{primary.name} (CC {primary.compute_capability or 'unknown'}) lacks native FP8/FP4 tensor cores (Ada/Blackwell). Prefer FP16 or GGUF Q4_K_M/Q5_K_M weights."
                )
            elif not primary.supports_native_fp4:
                warnings.append(
                    f"{primary.name} supports FP8, but NVFP4 models (like MiniMax H3 Qwen3-VL NVFP4) dequantize with extra overhead outside RTX 50-series."
                )
        elif primary.vendor == "amd":
            if primary.backend == "directml":
                comfyui_args = ["--directml", "--lowvram", "--disable-smart-memory", "--fp16-vae"]
                warnings.append(
                    "AMD on Windows via DirectML: use --directml --lowvram, keep batch_size=1, and enable Tiled VAE for resolutions above 512 px. For Ollama on AMD Windows, install Ollama with Vulkan/ROCm support."
                )
            else:
                comfyui_args = ["--lowvram" if tier in {"vram_4gb", "vram_6gb"} else "--normalvram", "--use-pytorch-cross-attention"]
                comfyui_env["PYTORCH_TUNABLEOP_ENABLED"] = "1"
                warnings.append(
                    "AMD ROCm detected: if PyTorch reports unsupported GFX architecture, set HSA_OVERRIDE_GFX_VERSION for your RDNA generation."
                )
        elif primary.vendor == "intel":
            comfyui_args = ["--lowvram" if tier in {"vram_4gb", "vram_6gb"} else "--normalvram", "--use-pytorch-cross-attention", "--bf16-unet"]
            if primary.backend == "directml":
                comfyui_args = ["--directml", "--lowvram", "--disable-smart-memory"]
            warnings.append("Intel GPU detected: use ComfyUI Intel XPU build (or DirectML on Windows) and Tiled VAE on 6–8 GB cards.")
        elif primary.vendor == "apple":
            comfyui_args = ["--force-fp16", "--use-pytorch-cross-attention"]
            comfyui_env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            warnings.append("Apple Silicon unified memory detected: keep PYTORCH_ENABLE_MPS_FALLBACK=1 for ops not yet native on MPS.")
        else:
            comfyui_args = ["--lowvram", "--use-pytorch-cross-attention"]

    # Tier-specific workloads and safe defaults
    tier_presets: dict[str, dict[str, Any]] = {
        "cpu": {
            "num_ctx": 2048,
            "image": {"width": 512, "height": 512, "steps": 15, "batch_size": 1, "tiled_vae": True, "tile_size": 384, "recommended_pack": "sd15-base"},
            "video": {"backend": "sequence", "width": 512, "height": 320, "frames": 12, "steps": 12, "fps": 8, "clip_device": "cpu", "tiled_vae": True},
            "whisper": {"device": "cpu", "model": "tiny", "compute_type": "int8"},
            "thresholds": {"image_512": 0, "image_high": 0, "video_light": 0, "video_heavy": 0},
        },
        "vram_4gb": {
            "num_ctx": 2048,
            "image": {"width": 512, "height": 512, "steps": 20, "batch_size": 1, "tiled_vae": True, "tile_size": 384, "recommended_pack": "sd15-base"},
            "video": {"backend": "sequence", "width": 512, "height": 320, "frames": 16, "steps": 15, "fps": 8, "clip_device": "cpu", "tiled_vae": True},
            "whisper": {"device": "cpu", "model": "small", "compute_type": "int8"},
            "thresholds": {"image_512": 1800, "image_high": 2400, "video_light": 2500, "video_heavy": 10240},
        },
        "vram_6gb": {
            "num_ctx": 4096,
            "image": {"width": 512, "height": 512, "steps": 20, "batch_size": 1, "tiled_vae": True, "tile_size": 512, "recommended_pack": "sd15-base"},
            "video": {"backend": "wan", "width": 480, "height": 320, "frames": 17, "steps": 15, "fps": 16, "clip_device": "cpu", "tiled_vae": True},
            "whisper": {"device": "auto", "model": "small", "compute_type": "int8"},
            "thresholds": {"image_512": 2200, "image_high": 3200, "video_light": 3500, "video_heavy": 10240},
        },
        "vram_8gb": {
            "num_ctx": 8192,
            "image": {"width": 512, "height": 512, "steps": 20, "batch_size": 1, "tiled_vae": False, "tile_size": 512, "recommended_pack": "sd15-base"},
            "video": {"backend": "wan", "width": 640, "height": 384, "frames": 33, "steps": 20, "fps": 16, "clip_device": "cpu", "tiled_vae": True},
            "whisper": {"device": "auto", "model": "medium", "compute_type": "int8_float16"},
            "thresholds": {"image_512": 2500, "image_high": 3800, "video_light": 4096, "video_heavy": 10240},
        },
        "vram_12gb": {
            "num_ctx": 16384,
            "image": {"width": 1024, "height": 1024, "steps": 25, "batch_size": 1, "tiled_vae": False, "tile_size": 512, "recommended_pack": "sdxl-base"},
            "video": {"backend": "wan", "width": 832, "height": 480, "frames": 49, "steps": 20, "fps": 16, "clip_device": "cpu", "tiled_vae": True},
            "whisper": {"device": "auto", "model": "medium", "compute_type": "int8_float16"},
            "thresholds": {"image_512": 3000, "image_high": 5000, "video_light": 6144, "video_heavy": 10240},
        },
        "vram_16gb_plus": {
            "num_ctx": 32768,
            "image": {"width": 1024, "height": 1024, "steps": 28, "batch_size": 2, "tiled_vae": False, "tile_size": 512, "recommended_pack": "sdxl-base"},
            "video": {"backend": "wan", "width": 832, "height": 480, "frames": 81, "steps": 25, "fps": 16, "clip_device": "default", "tiled_vae": False},
            "whisper": {"device": "auto", "model": "large-v3", "compute_type": "int8_float16"},
            "thresholds": {"image_512": 3072, "image_high": 6144, "video_light": 8192, "video_heavy": 10240},
        },
    }

    preset = tier_presets[tier]
    if ram_total < 16000:
        warnings.append(
            f"System RAM is {ram_total / 1024:.1f} GiB. Heavy video text encoders (UMT5/Qwen3-VL) and SDXL offload work best with 16–32 GiB RAM."
        )
    if primary and primary.vram_free_mib is not None and primary.vram_total_mib >= 6000:
        used_ratio = 1.0 - (primary.vram_free_mib / max(1, primary.vram_total_mib))
        if used_ratio > 0.35:
            warnings.append(
                f"Other apps are currently using ~{primary.vram_total_mib - primary.vram_free_mib} MiB VRAM. Close browsers/games or enable --free-vram between continuous runs."
            )

    return HardwareProfile(
        tier=tier,
        label_pt=label_pt,
        label_en=label_en,
        primary_gpu=primary,
        gpus=detected,
        ram_total_mib=ram_total,
        ram_available_mib=ram_avail,
        comfyui_args=comfyui_args,
        comfyui_env=comfyui_env,
        ollama_env=ollama_env,
        recommended_num_ctx=preset["num_ctx"],
        image_defaults=preset["image"],
        video_defaults=preset["video"],
        whisper_defaults=preset["whisper"],
        vram_thresholds_mib=preset["thresholds"],
        warnings=warnings,
    )


def format_report(profile: HardwareProfile) -> str:
    lines = [
        f"Hardware Profile / Perfil: {profile.tier} — {profile.label_pt}",
        f"System RAM: {profile.ram_total_mib / 1024:.1f} GiB total ({profile.ram_available_mib / 1024:.1f} GiB free)",
    ]
    if profile.gpus:
        for idx, gpu in enumerate(profile.gpus):
            free_txt = f", {gpu.vram_free_mib} MiB free" if gpu.vram_free_mib is not None else ""
            cc_txt = f", CC {gpu.compute_capability}" if gpu.compute_capability else ""
            lines.append(
                f"GPU [{idx}]: {gpu.name} ({gpu.vendor}/{gpu.backend}, {gpu.vram_total_mib} MiB VRAM{free_txt}{cc_txt}) [{gpu.source}]"
            )
    else:
        lines.append("GPU: None detected (CPU fallback mode)")
    lines.append("Recommended ComfyUI flags: python main.py " + " ".join(profile.comfyui_args))
    if profile.comfyui_env:
        lines.append("ComfyUI env: " + " ".join(f"{k}={v}" for k, v in profile.comfyui_env.items()))
    lines.append("Recommended Ollama env: " + " ".join(f"{k}={v}" for k, v in profile.ollama_env.items()))
    lines.append(
        f"Image preset: {profile.image_defaults['width']}x{profile.image_defaults['height']}, "
        f"steps={profile.image_defaults['steps']}, tiled_vae={profile.image_defaults['tiled_vae']}, "
        f"pack={profile.image_defaults['recommended_pack']}"
    )
    lines.append(
        f"Video preset: backend={profile.video_defaults['backend']}, "
        f"{profile.video_defaults['width']}x{profile.video_defaults['height']}, "
        f"frames={profile.video_defaults['frames']}, clip_device={profile.video_defaults['clip_device']}, "
        f"tiled_vae={profile.video_defaults['tiled_vae']}"
    )
    if profile.warnings:
        lines.append("Notes / Avisos:")
        for warning in profile.warnings:
            lines.append(f"  - {warning}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect local GPU/RAM and recommend safe AI optimization settings.")
    parser.add_argument("--json", action="store_true", help="Output profile as JSON.")
    parser.add_argument("--gpu-index", type=int, default=0, help="Select GPU index on multi-GPU systems.")
    args = parser.parse_args(argv)
    profile = build_profile(gpu_index=args.gpu_index)
    if args.json:
        print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_report(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
