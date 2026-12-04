from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

import hardware
import model_registry
import modelpacks


class ModelRegistryTests(unittest.TestCase):
    def test_infer_comfyui_category_and_ollama_quant(self):
        self.assertEqual(model_registry.infer_comfyui_category("vae/wan_2.1_vae.safetensors"), "vae")
        self.assertEqual(model_registry.infer_comfyui_category("loras/style_lora.safetensors"), "loras")
        self.assertEqual(model_registry.infer_comfyui_category("text_encoders/umt5_xxl.safetensors"), "text_encoders")
        self.assertEqual(model_registry.infer_comfyui_category("split_files/diffusion_models/wan.safetensors"), "diffusion_models")
        self.assertEqual(model_registry.infer_comfyui_category("model-Q4_K_M.gguf"), "diffusion_models")
        self.assertEqual(model_registry.infer_comfyui_category("sd_xl_base_1.0.safetensors"), "checkpoints")

        self.assertEqual(model_registry._infer_ollama_quant("Qwen3-8B-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(model_registry._infer_ollama_quant("Model-IQ3_XS.gguf"), "IQ3_XS")
        self.assertEqual(model_registry._infer_ollama_quant("Model-F16.gguf"), "F16")
        self.assertIsNone(model_registry._infer_ollama_quant("generic-weights.gguf"))

    def test_search_hf_models_filters_invalid_and_validates_query(self):
        with self.assertRaises(ValueError):
            model_registry.search_hf_models("   ")

        search_payload = [
            {
                "id": "Comfy-Org/Wan-2.1",
                "downloads": 50000,
                "likes": 400,
                "pipeline_tag": "text-to-video",
                "tags": ["license:apache-2.0", "diffusers"],
                "gated": False,
            },
            {"id": "bad/repo/with/extra", "downloads": 1, "likes": 0, "tags": []},
        ]
        with patch.object(model_registry, "_hf_get_json", return_value=search_payload) as mock_get:
            items = model_registry.search_hf_models("wan 2.1", kind="video", limit=5)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].repo_id, "Comfy-Org/Wan-2.1")
        self.assertEqual(items[0].license, "apache-2.0")
        self.assertIn("pipeline_tag=text-to-video", mock_get.call_args.args[0])

    def test_hf_http_401_suggests_hf_token(self):
        err = HTTPError("https://huggingface.co/api/models/a/b", 401, "Unauthorized", {}, io.BytesIO(b"gated"))
        with patch.object(model_registry, "urlopen", side_effect=err):
            with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                model_registry._hf_get_json("/models/a/b")

    def test_inspect_hf_repo_metadata_and_validation(self):
        with self.assertRaises(ValueError):
            model_registry.inspect_hf_repo("not-a-valid-repo")

        with patch.object(model_registry, "_hf_get_json", return_value={"sha": "short"}):
            with self.assertRaisesRegex(ValueError, "40-character"):
                model_registry.inspect_hf_repo("Org/Example")

        sha = "a" * 40
        digest = hashlib.sha256(b"weights").hexdigest()
        inspect_payload = {
            "sha": sha,
            "cardData": {"license": "apache-2.0"},
            "tags": ["gguf"],
            "siblings": [
                {"rfilename": "README.md", "size": 100},
                {"rfilename": "model-Q4_K_M.gguf", "lfs": {"size": 7, "sha256": digest}},
                {"rfilename": "vae/video_vae.safetensors", "lfs": {"size": 7, "sha256": digest}},
                {"rfilename": "unhashed.safetensors", "size": 12},
            ],
        }
        with patch.object(model_registry, "_hf_get_json", return_value=inspect_payload):
            info = model_registry.inspect_hf_repo("Org/Example")
        self.assertEqual(info["revision"], sha)
        self.assertEqual(len(info["files"]), 3)
        gguf = next(f for f in info["files"] if f["rfilename"].endswith(".gguf"))
        vae = next(f for f in info["files"] if f["rfilename"].endswith("video_vae.safetensors"))
        unhashed = next(f for f in info["files"] if f["rfilename"] == "unhashed.safetensors")
        self.assertEqual(gguf["ollama_pull_hint"], "hf.co/Org/Example:Q4_K_M")
        self.assertEqual(vae["category"], "vae")
        self.assertIsNone(unhashed["sha256"])

    def test_download_hf_file_gates_and_verified_save(self):
        raw = b"verified-weight-bytes"
        digest = hashlib.sha256(raw).hexdigest()
        info = {
            "repo_id": "Org/Example",
            "revision": "b" * 40,
            "license": "apache-2.0",
            "license_url": "https://huggingface.co/Org/Example",
            "gated": False,
            "pipeline_tag": "",
            "files": [
                {
                    "repo_id": "Org/Example",
                    "revision": "b" * 40,
                    "rfilename": "demo.safetensors",
                    "size": len(raw),
                    "sha256": digest,
                    "category": "checkpoints",
                    "ollama_pull_hint": None,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            with self.assertRaisesRegex(ValueError, "license"):
                model_registry.download_hf_file("Org/Example", "demo.safetensors", store, accept_license=False)
            with self.assertRaisesRegex(ValueError, "outside this checkout"):
                model_registry.download_hf_file("Org/Example", "demo.safetensors", modelpacks.ROOT, accept_license=True)

            low_space = type("Usage", (), {"free": 100})()
            ample = type("Usage", (), {"free": 20 * 1024**3})()
            with patch.object(model_registry, "inspect_hf_repo", return_value=info):
                with self.assertRaisesRegex(ValueError, "not found"):
                    model_registry.download_hf_file("Org/Example", "other.safetensors", store, accept_license=True)
                with patch.object(model_registry.shutil, "disk_usage", return_value=low_space):
                    with self.assertRaisesRegex(ValueError, "disk space"):
                        model_registry.download_hf_file("Org/Example", "demo.safetensors", store, accept_license=True)
                with (
                    patch.object(model_registry.shutil, "disk_usage", return_value=ample),
                    patch.object(modelpacks, "urlopen", return_value=io.BytesIO(raw)),
                ):
                    saved = model_registry.download_hf_file("Org/Example", "demo.safetensors", store, accept_license=True)
                self.assertTrue(saved.is_file())
                self.assertEqual(saved.read_bytes(), raw)
                # Second call returns existing verified file without downloading again
                with patch.object(modelpacks, "download") as dl_mock:
                    again = model_registry.download_hf_file("Org/Example", "demo.safetensors", store, accept_license=True)
                self.assertEqual(again, saved)
                dl_mock.assert_not_called()

    def test_ollama_endpoint_loopback_and_crud_validation(self):
        with patch.dict(os.environ, {"IA_OLLAMA_URL": "http://192.168.1.50:11434"}):
            with self.assertRaisesRegex(ValueError, "loopback"):
                model_registry.ollama_endpoint()
        with self.assertRaises(ValueError):
            model_registry.ollama_delete("bad tag with spaces")
        with self.assertRaises(ValueError):
            model_registry.ollama_show("../evil")

        with patch.object(model_registry, "_ollama_request", return_value=b'{"models": [{"name": "qwen3:4b"}]}'):
            self.assertEqual(model_registry.ollama_list()[0]["name"], "qwen3:4b")

    def test_ollama_pull_streams_progress_and_detects_errors(self):
        lines = [
            b'{"status":"pulling manifest"}\n',
            b'{"status":"downloading","total":100,"completed":50}\n',
            b'{"status":"success"}\n',
        ]
        stream = io.BytesIO(b"".join(lines))
        events = []

        class _FakeOpener:
            def open(self, req, timeout=0):
                return stream

        with patch.object(model_registry, "build_opener", return_value=_FakeOpener()):
            final = model_registry.ollama_pull("hf.co/user/model:Q4_K_M", progress_cb=events.append)
        self.assertEqual(final["status"], "success")
        self.assertEqual(len(events), 3)

        bad_stream = io.BytesIO(b'{"error":"model not found"}\n')

        class _BadOpener:
            def open(self, req, timeout=0):
                return bad_stream

        with patch.object(model_registry, "build_opener", return_value=_BadOpener()):
            with self.assertRaisesRegex(ValueError, "model not found"):
                model_registry.ollama_pull("missing:tag")

    def test_ollama_catalog_annotates_gpu_fit_and_cli_json(self):
        gpu_6gb = hardware.GPUDevice("Test 6GB", "nvidia", "cuda", 6144)
        profile = hardware.build_profile(gpus=[gpu_6gb], ram_mib=(16384, 12000))
        cat = model_registry.catalog_for_hardware(profile)
        by_tag = {row["tag"]: row["fit"] for row in cat}
        self.assertEqual(by_tag["qwen3:1.7b"], "fits_gpu")
        self.assertEqual(by_tag["qwen2.5-coder:32b"], "heavy")

        buf = io.StringIO()
        with patch.object(model_registry, "catalog_for_hardware", return_value=cat), redirect_stdout(buf):
            rc = model_registry.main(["ollama-catalog", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(json.loads(buf.getvalue())), len(cat))


if __name__ == "__main__":
    unittest.main()
