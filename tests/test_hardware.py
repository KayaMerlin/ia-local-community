from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import hardware


class HardwareOptimizerTests(unittest.TestCase):
    def test_nvidia_ampere_8gb_profile_and_fp4_warning(self):
        gpu = hardware.GPUDevice(
            name="NVIDIA GeForce RTX 3060 Ti",
            vendor="nvidia",
            backend="cuda",
            vram_total_mib=8192,
            vram_free_mib=5200,
            compute_capability="8.6",
        )
        profile = hardware.build_profile(gpus=[gpu], ram_mib=(16384, 8192))
        self.assertEqual(profile.tier, "vram_8gb")
        self.assertFalse(gpu.supports_native_fp8)
        self.assertFalse(gpu.supports_native_fp4)
        self.assertIn("--normalvram", profile.comfyui_args)
        self.assertEqual(profile.video_defaults["backend"], "wan")
        self.assertEqual(profile.video_defaults["clip_device"], "cpu")
        self.assertTrue(any("FP8/FP4" in w for w in profile.warnings))

    def test_nvidia_ada_12gb_supports_fp8_not_fp4(self):
        gpu = hardware.GPUDevice(
            name="NVIDIA GeForce RTX 4070",
            vendor="nvidia",
            backend="cuda",
            vram_total_mib=12288,
            vram_free_mib=10500,
            compute_capability="8.9",
        )
        profile = hardware.build_profile(gpus=[gpu], ram_mib=(32768, 24000))
        self.assertEqual(profile.tier, "vram_12gb")
        self.assertTrue(gpu.supports_native_fp8)
        self.assertFalse(gpu.supports_native_fp4)
        self.assertTrue(any("NVFP4" in w for w in profile.warnings))

    def test_nvidia_blackwell_16gb_supports_fp8_and_fp4(self):
        gpu = hardware.GPUDevice(
            name="NVIDIA GeForce RTX 5080",
            vendor="nvidia",
            backend="cuda",
            vram_total_mib=16384,
            vram_free_mib=15000,
            compute_capability="12.0",
        )
        profile = hardware.build_profile(gpus=[gpu], ram_mib=(32768, 24000))
        self.assertEqual(profile.tier, "vram_16gb_plus")
        self.assertTrue(gpu.supports_native_fp8)
        self.assertTrue(gpu.supports_native_fp4)

    def test_nvidia_6gb_tier_uses_lowvram_and_tiled_vae(self):
        gpu = hardware.GPUDevice("NVIDIA GeForce RTX 2060", "nvidia", "cuda", 6144, vram_free_mib=5000, compute_capability="7.5")
        profile = hardware.build_profile(gpus=[gpu], ram_mib=(16384, 10000))
        self.assertEqual(profile.tier, "vram_6gb")
        self.assertIn("--lowvram", profile.comfyui_args)
        self.assertTrue(profile.image_defaults["tiled_vae"])
        self.assertEqual(profile.recommended_num_ctx, 4096)

    def test_amd_directml_4gb_enables_lowvram_and_tiled_vae(self):
        gpu = hardware.GPUDevice(
            name="AMD Radeon RX 6400",
            vendor="amd",
            backend="directml",
            vram_total_mib=4096,
        )
        profile = hardware.build_profile(gpus=[gpu], ram_mib=(16384, 10000))
        self.assertEqual(profile.tier, "vram_4gb")
        self.assertIn("--directml", profile.comfyui_args)
        self.assertIn("--lowvram", profile.comfyui_args)
        self.assertTrue(profile.image_defaults["tiled_vae"])
        self.assertEqual(profile.video_defaults["backend"], "sequence")

    def test_amd_rocm_and_intel_xpu_profiles(self):
        amd = hardware.GPUDevice("AMD Radeon RX 7800 XT", "amd", "rocm", 16384, vram_free_mib=14000)
        p_amd = hardware.build_profile(gpus=[amd], ram_mib=(32768, 20000))
        self.assertEqual(p_amd.comfyui_env.get("PYTORCH_TUNABLEOP_ENABLED"), "1")
        self.assertTrue(any("HSA_OVERRIDE_GFX_VERSION" in w for w in p_amd.warnings))

        intel = hardware.GPUDevice("Intel Arc A750", "intel", "xpu", 8192, vram_free_mib=7000)
        p_intel = hardware.build_profile(gpus=[intel], ram_mib=(16384, 10000))
        self.assertIn("--bf16-unet", p_intel.comfyui_args)
        self.assertEqual(p_intel.tier, "vram_8gb")

    def test_apple_silicon_mps_and_cpu_fallback(self):
        apple = hardware.GPUDevice(
            name="Apple M3 Max (Metal / MPS)",
            vendor="apple",
            backend="mps",
            vram_total_mib=24576,
            unified_memory=True,
        )
        p_apple = hardware.build_profile(gpus=[apple], ram_mib=(36864, 24000))
        self.assertEqual(p_apple.comfyui_env.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")
        self.assertEqual(p_apple.tier, "vram_16gb_plus")

        p_cpu = hardware.build_profile(gpus=[], ram_mib=(8192, 4096))
        self.assertEqual(p_cpu.tier, "cpu")
        self.assertIn("--cpu", p_cpu.comfyui_args)
        self.assertTrue(p_cpu.image_defaults["tiled_vae"])
        self.assertTrue(any("System RAM" in w for w in p_cpu.warnings))

    def test_multi_gpu_index_selection_and_high_vram_usage_warning(self):
        g0 = hardware.GPUDevice("NVIDIA RTX 4090", "nvidia", "cuda", 24576, vram_free_mib=22000, compute_capability="8.9")
        g1 = hardware.GPUDevice("NVIDIA RTX 3060 Ti", "nvidia", "cuda", 8192, vram_free_mib=3000, compute_capability="8.6")
        p1 = hardware.build_profile(gpus=[g0, g1], ram_mib=(32768, 20000), gpu_index=1)
        self.assertEqual(p1.primary_gpu.name, "NVIDIA RTX 3060 Ti")
        self.assertEqual(p1.tier, "vram_8gb")
        self.assertTrue(any("Other apps" in w for w in p1.warnings))

    def test_probe_nvidia_csv_parser(self):
        csv_out = (
            "NVIDIA GeForce RTX 3060 Ti, 8192, 5100, 3092, 616.92, 8.6\n"
            "NVIDIA GeForce GTX 1650, 4096, 3500, 596, 616.92, [N/A]\n"
        )
        with patch.object(hardware.shutil, "which", return_value="nvidia-smi"), patch.object(hardware, "_run_cmd", return_value=csv_out):
            gpus = hardware.probe_nvidia_gpus()
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].compute_capability, "8.6")
        self.assertIsNone(gpus[1].compute_capability)

    def test_probe_rocm_smi_and_amd_smi_parsers(self):
        rocm_json = json.dumps({
            "card0": {
                "Card series": "AMD Radeon RX 6700 XT",
                "VRAM Total Memory (B)": str(12 * 1024**3),
                "VRAM Total Used Memory (B)": str(2 * 1024**3),
            }
        })
        with patch.object(hardware.shutil, "which", side_effect=lambda name: "rocm-smi" if name == "rocm-smi" else None), \
             patch.object(hardware, "_run_cmd", return_value=rocm_json):
            gpus = hardware.probe_amd_rocm_gpus()
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vram_total_mib, 12288)
        self.assertEqual(gpus[0].vram_free_mib, 10240)

        amdsmi_json = json.dumps([{"asic": {"market_name": "Radeon RX 7900 XTX"}, "vram": {"size": {"value": 24, "unit": "GB"}}}])
        with patch.object(hardware.shutil, "which", side_effect=lambda name: "amd-smi" if name == "amd-smi" else None), \
             patch.object(hardware, "_run_cmd", return_value=amdsmi_json):
            gpus2 = hardware.probe_amd_rocm_gpus()
        self.assertEqual(len(gpus2), 1)
        self.assertEqual(gpus2[0].vram_total_mib, 24576)
        self.assertEqual(gpus2[0].source, "amd-smi")

    def test_probe_intel_xpu_parser(self):
        xpu_json = json.dumps({"device_list": [{"device_name": "Intel Arc B580", "memory_physical_size_byte": str(12 * 1024**3)}]})
        with patch.object(hardware.shutil, "which", return_value="xpu-smi"), patch.object(hardware, "_run_cmd", return_value=xpu_json):
            gpus = hardware.probe_intel_xpu_gpus()
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vram_total_mib, 12288)

    def test_probe_windows_uses_64bit_registry_vram_and_filters_virtual_adapters(self):
        wmi_json = json.dumps([
            {"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0, "QwMemorySize": 0, "DriverVersion": "10.0"},
            {"Name": "AMD Radeon RX 7800 XT", "AdapterRAM": 4293918720, "QwMemorySize": 16 * 1024**3, "DriverVersion": "24.10"},
        ])
        with (
            patch.object(hardware.sys, "platform", "win32"),
            patch.object(hardware.shutil, "which", return_value="powershell"),
            patch.object(hardware, "_run_cmd", return_value=wmi_json),
        ):
            gpus = hardware.probe_windows_video_controllers()
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].name, "AMD Radeon RX 7800 XT")
        self.assertEqual(gpus[0].vram_total_mib, 16384)
        self.assertEqual(gpus[0].source, "win-reg64")

    def test_parse_comfyui_system_stats_devices_and_cli_json(self):
        stats = {
            "devices": [
                {
                    "name": "Intel Arc A770",
                    "type": "xpu",
                    "vram_total": 16384 * 1024**2,
                    "vram_free": 12000 * 1024**2,
                    "torch_vram_free": 2000 * 1024**2,
                }
            ]
        }
        devices = hardware.parse_comfyui_devices(stats)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].vendor, "intel")
        self.assertEqual(devices[0].backend, "xpu")
        self.assertEqual(devices[0].vram_free_mib, 14000)

        profile = hardware.build_profile(gpus=devices, ram_mib=(32768, 24000))
        buf = io.StringIO()
        with patch.object(hardware, "build_profile", return_value=profile), redirect_stdout(buf):
            rc = hardware.main(["--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["tier"], "vram_16gb_plus")
        self.assertIn("Intel Arc A770", hardware.format_report(profile))


if __name__ == "__main__":
    unittest.main()
