import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import community
import model_registry
import web_ui


class JobStoreTests(unittest.TestCase):
    def test_job_store_success_failure_and_event_cap(self):
        store = web_ui.JobStore()

        def ok_task(update):
            for i in range(70):
                update({"percent": i, "message": f"step {i}", "event": {"i": i}})
            return {"done": True}

        job = store.start("test", "OK job", ok_task)
        for _ in range(50):
            cur = store.get(job["id"])
            if cur["status"] != "running":
                break
            time.sleep(0.02)
        cur = store.get(job["id"])
        self.assertEqual(cur["status"], "completed")
        self.assertEqual(cur["result"], {"done": True})
        self.assertEqual(len(cur["events"]), 60)  # ring-buffer cap

        def bad_task(_update):
            raise RuntimeError("boom")

        bad = store.start("test", "Fail job", bad_task)
        for _ in range(50):
            cur2 = store.get(bad["id"])
            if cur2["status"] != "running":
                break
            time.sleep(0.02)
        cur2 = store.get(bad["id"])
        self.assertEqual(cur2["status"], "failed")
        self.assertIn("boom", cur2["error"])


class WebUITests(unittest.TestCase):
    def setUp(self):
        self.server, self.token, self.jobs = web_ui.create_server("127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _post(self, path, payload, signed=True):
        headers = {"Content-Type": "application/json"}
        if signed:
            headers["X-Community-Token"] = self.token
        req = Request(self.base + path, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _get_json(self, path):
        with urlopen(self.base + path, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_refuses_non_loopback_bind(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            web_ui.create_server("0.0.0.0", 0)

    def test_serves_bilingual_html_and_packs(self):
        with urlopen(self.base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn("IA-Local-Community Studio", html)
        self.assertIn(self.token, html)
        self.assertIn("const I18N =", html)

        status, data = self._get_json("/api/packs")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertIn("wan21-t2v-1.3b", data["packs"])
        self.assertIn("ltxv-2b-distilled-fp8", data["packs"])

    def test_csrf_rejected_on_unsigned_post_and_accepted_when_signed(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post("/api/comfyui/free", {"unload_models": False}, signed=False)
        self.assertEqual(ctx.exception.code, 403)

        with patch.object(community, "free_comfyui_memory") as free_mock:
            status, reply = self._post("/api/comfyui/free", {"unload_models": True})
        self.assertEqual(status, 200)
        self.assertTrue(reply["ok"])
        free_mock.assert_called_once_with(unload_models=True)

    def test_comfyui_interrupt_promote_upload_and_view_routes(self):
        with patch.object(community, "interrupt_comfyui") as intr, patch.object(community, "clear_comfyui_queue") as clr:
            status, reply = self._post("/api/comfyui/interrupt", {"clear_queue": True})
        self.assertEqual(status, 200)
        self.assertTrue(reply["ok"])
        intr.assert_called_once()
        clr.assert_called_once()

        with patch.object(community, "promote_output_to_input", return_value="promoted_out.png"):
            status, reply = self._post("/api/comfyui/promote", {"filename": "out.png"})
        self.assertEqual(reply["name"], "promoted_out.png")

        b64 = "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode("ascii")
        with patch.object(community, "upload_image_to_comfyui", return_value="ref.png"):
            status, reply = self._post("/api/comfyui/upload", {"filename": "ref.png", "data_base64": b64})
        self.assertEqual(reply["name"], "ref.png")

        with patch.object(community, "fetch_comfyui_file", return_value=b"\x89PNG"):
            with urlopen(self.base + "/api/comfyui/view?filename=out.png", timeout=5) as resp:
                self.assertEqual(resp.read(), b"\x89PNG")

    def test_video_preflight_all_backends_and_experimental_gate(self):
        with patch.object(community, "preflight_comfyui_graph", return_value={"ok": True, "missing_nodes": [], "missing_models": [], "warnings": []}):
            for backend in ("wan", "ltxv", "minimax-h3", "sequence"):
                status, reply = self._post("/api/video/preflight", {"backend": backend, "prompt": "a boat on water"})
                self.assertEqual(status, 200)
                self.assertTrue(reply["preflight"]["ok"])

        with self.assertRaises(HTTPError) as ctx:
            self._post("/api/video/generate", {"backend": "wan", "prompt": "a boat", "allow_experimental": False})
        self.assertEqual(ctx.exception.code, 400)

    def test_ollama_pull_and_pack_verify_routes(self):
        with patch.object(model_registry, "ollama_pull", return_value={"status": "success"}):
            status, reply = self._post("/api/ollama/pull", {"model": "qwen3:4b"})
        self.assertEqual(status, 202)
        jid = reply["job"]["id"]
        for _ in range(50):
            _, jdata = self._get_json(f"/api/jobs/{jid}")
            if jdata["job"]["status"] != "running":
                break
            time.sleep(0.02)
        self.assertEqual(jdata["job"]["status"], "completed")

        with tempfile.TemporaryDirectory() as tmp:
            status, reply = self._post("/api/packs/verify", {"pack": "sd15-base", "store": tmp})
        self.assertEqual(status, 200)
        self.assertFalse(reply["complete"])
        self.assertIn("v1-5-pruned-emaonly-fp16.safetensors", reply["missing"])

    def test_hf_download_requires_license_and_missing_job_returns_404(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post("/api/hf/download", {"repo": "Org/Repo", "file": "a.safetensors", "store": ".", "accept_license": False})
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx2:
            self._get_json("/api/jobs/nonexistent")
        self.assertEqual(ctx2.exception.code, 404)

    def test_image_generate_background_job_and_pdf_merge_route(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post("/api/image/generate", {"checkpoint": "a.safetensors", "prompt": "   "})
        self.assertEqual(ctx.exception.code, 400)

        fake_items = [{"index": 1, "total": 1, "prompt_id": "p1", "seed": 42, "files": [{"filename": "a.png", "subfolder": "", "type": "output"}]}]
        with (
            patch.object(community, "resolve_checkpoint", return_value="v1-5.safetensors"),
            patch.object(community, "generate_images", return_value=fake_items),
        ):
            status, reply = self._post("/api/image/generate", {"checkpoint": "auto", "prompt": "red boat", "count": 1})
        self.assertEqual(status, 202)
        jid = reply["job"]["id"]
        for _ in range(50):
            _, jdata = self._get_json(f"/api/jobs/{jid}")
            if jdata["job"]["status"] != "running":
                break
            time.sleep(0.02)
        self.assertEqual(jdata["job"]["status"], "completed")
        self.assertEqual(jdata["job"]["result"]["images"][0]["prompt_id"], "p1")

        with patch.object(community, "merge_pdf") as merge_mock:
            status, reply = self._post("/api/tools/pdf-merge", {"output": "out.pdf", "inputs": ["a.pdf", "b.pdf"]})
        self.assertEqual(status, 200)
        self.assertTrue(reply["ok"])
        merge_mock.assert_called_once()

    def test_health_and_hf_search_routes(self):
        import hardware
        fake_services = {k: {"url": "http://127.0.0.1:8000", "reachable": False} for k in community.ENDPOINTS}
        fake_profile = hardware.build_profile(gpus=[], ram_mib=(16384, 8192))
        with (
            patch.object(community, "service_statuses", return_value=fake_services),
            patch.object(hardware, "build_profile", return_value=fake_profile),
        ):
            status, health = self._get_json("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["version"], web_ui.VERSION)
        self.assertIn("hardware", health)

        fake_item = model_registry.HFRepoSummary("Comfy-Org/Wan-2.1", 100, 10, "text-to-video", "apache-2.0", False, [], "https://huggingface.co/Comfy-Org/Wan-2.1")
        with patch.object(model_registry, "search_hf_models", return_value=[fake_item]):
            status, search = self._get_json("/api/hf/search?q=wan&kind=video")
        self.assertEqual(status, 200)
        self.assertEqual(search["items"][0]["repo_id"], "Comfy-Org/Wan-2.1")

    def test_validate_ui_headless(self):
        self.assertEqual(web_ui.validate_ui(), 0)


if __name__ == "__main__":
    unittest.main()
