from contextlib import redirect_stdout
import io
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import community
import hardware

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import measure  # noqa: E402


class ToolsAndCliIntegrationTests(unittest.TestCase):
    def test_measure_gpu_falls_back_to_amd_rocm_when_nvidia_absent(self):
        fake_amd = [hardware.GPUDevice("AMD RX 7800 XT", "amd", "rocm", 16384, vram_free_mib=14000, vram_used_mib=2384)]
        with (
            patch.object(measure.shutil, "which", return_value=None),
            patch.object(hardware, "probe_amd_rocm_gpus", return_value=fake_amd),
        ):
            result = measure.gpu()
        self.assertIsNotNone(result)
        self.assertEqual(result["amd-0"]["total_mib"], 16384)
        self.assertEqual(result["amd-0"]["used_mib"], 2384)
        self.assertEqual(result["amd-0"]["vendor"], "amd")

    def test_cli_setup_and_video_preflight_only_with_auto_gpu(self):
        fake_profile = hardware.build_profile(
            gpus=[hardware.GPUDevice("RTX 3060 Ti", "nvidia", "cuda", 8192, vram_free_mib=5000, compute_capability="8.6")],
            ram_mib=(16384, 8192),
        )
        fake_services = {name: {"url": f"http://127.0.0.1:{8000 + i}", "reachable": False} for i, name in enumerate(community.ENDPOINTS)}
        buf = io.StringIO()
        with (
            patch.object(hardware, "build_profile", return_value=fake_profile),
            patch.object(community, "service_statuses", return_value=fake_services),
            redirect_stdout(buf),
        ):
            rc = community.main(["setup"])
        self.assertEqual(rc, 0)
        self.assertIn("vram_8gb", buf.getvalue())
        self.assertIn("qwen3:8b", buf.getvalue())

        pf_buf = io.StringIO()
        with (
            patch.object(hardware, "build_profile", return_value=fake_profile),
            patch.object(community, "preflight_comfyui_graph", return_value={"ok": True, "missing_nodes": [], "missing_models": [], "warnings": []}) as pf_mock,
            redirect_stdout(pf_buf),
        ):
            rc2 = community.main(["video", "--backend", "wan", "--auto-gpu", "--prompt", "red boat", "--preflight-only"])
        self.assertEqual(rc2, 0)
        parsed = json.loads(pf_buf.getvalue())
        self.assertTrue(parsed["ok"])
        graph = pf_mock.call_args.args[0]
        self.assertEqual(graph["3"]["inputs"]["device"], "cpu")
        self.assertEqual(graph["9"]["class_type"], "VAEDecodeTiled")

    def test_cli_image_auto_gpu_and_auto_checkpoint(self):
        fake_profile = hardware.build_profile(
            gpus=[hardware.GPUDevice("GTX 1650", "nvidia", "cuda", 4096, vram_free_mib=3200, compute_capability="7.5")],
            ram_mib=(16384, 8192),
        )
        buf = io.StringIO()
        with (
            patch.object(hardware, "build_profile", return_value=fake_profile),
            patch.object(community, "list_comfyui_models", return_value={"checkpoints": ["v1-5-pruned-emaonly-fp16.safetensors"]}),
            patch.object(community, "generate_images", return_value=[{"index": 1, "prompt_id": "job1", "files": []}]) as gen_mock,
            redirect_stdout(buf),
        ):
            rc = community.main(["image", "--checkpoint", "auto", "--auto-gpu", "--prompt", "boat", "--wait"])
        self.assertEqual(rc, 0)
        self.assertEqual(gen_mock.call_args.args[0], "v1-5-pruned-emaonly-fp16.safetensors")
        self.assertTrue(gen_mock.call_args.kwargs["tiled_vae"])
        self.assertTrue(gen_mock.call_args.kwargs["free_vram_between"])

    def test_demo_gui_examples_include_web_studio_and_hardware(self):
        import demo_gui
        self.assertIn("Interface Web Studio", demo_gui.EXAMPLES)
        self.assertIn("Otimização Multi-GPU", demo_gui.EXAMPLES)
        self.assertIn("Imagens Contínuas (Img2Img)", demo_gui.EXAMPLES)

    def test_comfyui_queue_summary_and_measure_output(self):
        with patch.object(community, "read_json", return_value={"queue_running": [1], "queue_pending": [2, 3]}):
            self.assertEqual(community.comfyui_queue_summary(), {"running": 1, "pending": 2})

        fake_done = {
            "prompt_id": "job123",
            "status": "success",
            "success": True,
            "seconds": 2.5,
            "files": [{"node_id": "14", "kind": "videos", "filename": "clip.mp4", "subfolder": "", "type": "output"}],
            "error": None,
            "raw_outputs": {"14": {"videos": [{"filename": "clip.mp4"}]}},
        }
        buf = io.StringIO()
        with patch.object(community, "wait_for_job", return_value=fake_done), redirect_stdout(buf):
            rc = community.measure("job123", 0.0, 42, meta={"backend": "wan", "pack": "wan21-t2v-1.3b"})
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["success"])
        self.assertEqual(report["backend"], "wan")
        self.assertEqual(report["files"][0]["filename"], "clip.mp4")

    def test_modelpacks_cli_list_and_verify_missing(self):
        import modelpacks
        import tempfile
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(modelpacks.main(["list"]), 0)
        self.assertIn("wan21-t2v-1.3b", buf.getvalue())
        self.assertIn("ltxv-2b-distilled-fp8", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), patch.object(sys, "stderr", err):
                rc = modelpacks.main(["verify", "sd15-base", "--store", tmp])
            self.assertEqual(rc, 1)
            self.assertIn("Missing", err.getvalue())


if __name__ == "__main__":
    unittest.main()
