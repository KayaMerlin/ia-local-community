from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import community
import modelpacks
from audit_release import audit


class CommunityTests(unittest.TestCase):
    def test_coding_config_requires_approval_and_disables_sharing(self):
        config = community.coding_config("model:tag")
        self.assertEqual(config["share"], "disabled")
        self.assertEqual(config["permission"], {"*": "ask", "external_directory": "deny"})
        self.assertEqual(config["model"], "community/model:tag")

    def test_held_voice_never_launches_a_subprocess(self):
        with patch.object(community.subprocess, "call") as launch, redirect_stderr(io.StringIO()):
            self.assertEqual(community.main(["narrate"]), 1)
        launch.assert_not_called()

    def test_endpoint_defaults_and_rejects_nonlocal(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(community.endpoint("images"), "http://127.0.0.1:8188")
        for url in ("https://localhost", "http://localhost.example", "http://a@127.0.0.1", "http://localhost/a"):
            with patch.dict(os.environ, {"IA_COMFYUI_URL": url}), self.assertRaises(ValueError):
                community.endpoint("images")

    def test_image_graph_is_deterministic_and_checks_inputs(self):
        first = community.image_graph("base.safetensors", "A paper boat", 42, 512)
        self.assertEqual(first, community.image_graph("base.safetensors", "A paper boat", 42, 512))
        self.assertEqual(first["5"]["inputs"]["seed"], 42)
        for checkpoint in ("../base.safetensors", r"folder\base.safetensors", "model.ckpt"):
            with self.assertRaises(ValueError):
                community.image_graph(checkpoint, "boat", 42, 512)

    def test_video_graph_has_audio_and_explicit_reference(self):
        graph = community.video_graph("A paper boat", 42, "boat.png")
        self.assertEqual(graph["13"]["inputs"]["audio"], ["12", 0])
        self.assertEqual(graph["5"]["inputs"]["ref_image_0"], ["15", 0])
        self.assertEqual(graph["7"]["inputs"]["steps"], 2)
        with self.assertRaises(ValueError):
            community.video_graph("A boat", 42, "../boat.png")

    def test_busy_queue_is_rejected_before_any_submission(self):
        with patch.object(community, "read_json", return_value={"queue_running": [1], "queue_pending": []}) as api:
            with self.assertRaisesRegex(ValueError, "busy"):
                community.submit({}, 4096)
        api.assert_called_once_with("images", "/queue")

    def test_low_vram_requires_override(self):
        queue = {"queue_running": [], "queue_pending": []}
        stats = {"devices": [{"type": "cuda", "vram_free": 256 * 1024**2}]}
        with patch.object(community, "read_json", side_effect=[queue, stats]) as api:
            with self.assertRaisesRegex(ValueError, "VRAM"):
                community.submit({}, 4096)
            self.assertEqual(api.call_count, 2)
        with patch.object(community, "read_json", side_effect=[queue, stats, {"prompt_id": "job"}]):
            self.assertEqual(community.submit({}, 4096, True), "job")

    def test_code_requires_an_installed_model_and_does_not_launch(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            community, "read_json", return_value={"models": []}
        ), patch.object(community.subprocess, "call") as launch:
            with self.assertRaisesRegex(ValueError, "unavailable locally"):
                community.coding(Path(root), "model:tag")
        launch.assert_not_called()

    def test_automation_only_sends_json_object_to_local_service(self):
        with tempfile.TemporaryDirectory() as root, patch.object(community, "request") as request:
            payload = Path(root) / "payload.json"
            payload.write_text('{"test": true}', encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(community.main(["automation", "example", str(payload)]), 0)
            request.assert_called_once_with("automation", "/webhook/example", {"test": True})

    def test_pdf_merge_real_when_optional_dependency_is_installed(self):
        try:
            from pypdf import PdfReader, PdfWriter
        except ImportError:
            self.skipTest("optional pypdf absent")
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source.pdf"
            output = Path(root) / "merged.pdf"
            writer = PdfWriter()
            writer.add_blank_page(100, 100)
            writer.write(source)
            community.merge_pdf(output, [source, source])
            self.assertEqual(len(PdfReader(output).pages), 2)
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                community.merge_pdf(output, [source])
            self.assertEqual(output.read_bytes(), before)


class ModelPackTests(unittest.TestCase):
    def setUp(self):
        self.raw = b"model placeholder"
        self.asset = modelpacks.Asset(
            "Publisher/Example", "a" * 40, "data/file.gguf", "diffusion_models",
            len(self.raw), hashlib.sha256(self.raw).hexdigest(),
        )

    def test_manifest_assets_are_pinned_and_parse(self):
        self.assertEqual(len(modelpacks.manifest()["minimax-h3-singularity-v2-q3"]["assets"]), 4)
        for pack in modelpacks.manifest().values():
            for row in pack["assets"]:
                self.assertTrue(modelpacks.Asset(*row).url.startswith("https://huggingface.co/"))

    @patch.object(modelpacks.shutil, "which", return_value=None)
    def test_byte_range_retries_incomplete_response_and_checks_offset(self, _which):
        def server(data, offset="0-4"):
            reply = io.BytesIO(data)
            reply.status = 206
            reply.headers = {"Content-Range": f"bytes {offset}/{self.asset.size}"}
            return reply

        with patch.object(modelpacks, "urlopen", side_effect=[server(b"mo"), server(b"model")]) as mocked:
            self.assertEqual(modelpacks.fetch_range(self.asset, 0, 4), b"model")
            self.assertEqual(mocked.call_args.args[0].get_header("Range"), "bytes=0-4")
        with patch.object(modelpacks, "urlopen", return_value=server(b"model", "1-5")):
            with self.assertRaisesRegex(ValueError, "unexpected byte range"):
                modelpacks.fetch_range(self.asset, 0, 4)

    def test_download_verifies_before_publish_and_preserves_existing(self):
        with tempfile.TemporaryDirectory() as root:
            target = self.asset.target(Path(root).resolve())
            with patch.object(modelpacks, "urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(ValueError, "integrity"):
                    modelpacks.download(self.asset, target)
            self.assertFalse(target.exists())
            with patch.object(modelpacks, "urlopen", return_value=io.BytesIO(self.raw)):
                modelpacks.download(self.asset, target)
            self.assertTrue(modelpacks.existing(self.asset, target))
            with patch.object(modelpacks, "urlopen", return_value=io.BytesIO(self.raw)):
                with self.assertRaises(FileExistsError):
                    modelpacks.download(self.asset, target)
            self.assertEqual(target.read_bytes(), self.raw)

    def test_space_and_experimental_gates(self):
        with tempfile.TemporaryDirectory() as root, patch.object(modelpacks, "download") as download:
            args = ["install", "minimax-h3-singularity-v2-q3", "--store", root, "--accept-license"]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                low = type("Usage", (), {"free": 100})()
                ample = type("Usage", (), {"free": 100 * 1024**3})()
                with patch.object(modelpacks.shutil, "disk_usage", return_value=low):
                    self.assertEqual(modelpacks.main(args + ["--allow-experimental"]), 1)
                with patch.object(modelpacks.shutil, "disk_usage", return_value=ample):
                    self.assertEqual(modelpacks.main(args), 1)
            download.assert_not_called()


class AuditTests(unittest.TestCase):
    def test_reports_paths_without_echoing_private_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example.md").write_text(
                "Location: " + "/ho" + "me/example/private\n"
                "Contact: " + "demo" + "@" + "example." + "org\n",
                encoding="utf-8",
            )
            (root / "files.gguf").write_bytes(b"fake")
            (root / "logs").mkdir()
            (root / "logs" / "session.txt").write_text("local output", encoding="utf-8")
            count, findings = audit(root)
            self.assertEqual(count, 2)
            self.assertEqual({item[2] for item in findings}, {
                "machine path", "personal email", "private or generated path", "extension outside source allowlist",
            })


if __name__ == "__main__":
    unittest.main()
