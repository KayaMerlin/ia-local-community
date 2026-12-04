"""Offline unit and loopback integration tests for IA-Local-Community v1.0.0 features."""
from __future__ import annotations

from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import community
import config_store
import hardware
import history_store
import llm_client
import model_registry
import modelpacks
import pipelines
import presets
import tts_local
import web_ui


class ConfigStoreTests(unittest.TestCase):
    def test_save_load_precedence_and_export_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            with patch.dict(os.environ, {"IA_CONFIG_FILE": str(cfg)}, clear=False):
                loaded = config_store.load_config()
                self.assertEqual(loaded["web_port"], 8765)
                self.assertTrue(loaded["relay_vram"])

                saved = config_store.set_setting("comfyui_url", "http://127.0.0.1:8199")
                self.assertEqual(saved["comfyui_url"], "http://127.0.0.1:8199")
                self.assertEqual(community.endpoint("images"), "http://127.0.0.1:8199")

                # Environment variable overrides config.json
                with patch.dict(os.environ, {"IA_COMFYUI_URL": "http://localhost:8200"}):
                    self.assertEqual(community.endpoint("images"), "http://localhost:8200")

                exp = Path(tmp) / "backup.json"
                config_store.export_config(exp)
                with self.assertRaises(FileExistsError):
                    config_store.export_config(exp)

                config_store.reset_config()
                self.assertEqual(config_store.load_config()["comfyui_url"], "http://127.0.0.1:8188")

                reloaded = config_store.import_config(exp)
                self.assertEqual(reloaded["comfyui_url"], "http://127.0.0.1:8199")

                after_unset = config_store.unset_setting("comfyui_url")
                self.assertEqual(after_unset["comfyui_url"], "http://127.0.0.1:8188")

    def test_rejects_secrets_repo_paths_and_non_loopback_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            with self.assertRaisesRegex(ValueError, "sensitive"):
                config_store.set_setting("hf_token", "fake_val", path=cfg)
            with self.assertRaisesRegex(ValueError, "sensitive"):
                config_store.set_setting("api_key", "fake_val", path=cfg)
            with self.assertRaisesRegex(ValueError, "loopback"):
                config_store.set_setting("comfyui_url", "http://192.168.1.10:8188", path=cfg)
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                config_store.set_setting("models_dir", str(config_store.ROOT / "models"), path=cfg)
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                config_store.save_config({"web_port": 8888}, path=config_store.ROOT / "config.json")


class PresetsTests(unittest.TestCase):
    def test_apply_preset_merges_and_respects_user_overrides(self):
        cat = presets.list_presets()
        self.assertGreaterEqual(len(cat["styles"]), 6)
        self.assertEqual({q["id"] for q in cat["qualities"]}, {"fast-draft", "balanced", "high-detail"})

        applied = presets.apply_preset("red paper boat", style="cinematic", quality="high-detail")
        self.assertIn("red paper boat", applied["prompt"])
        self.assertIn("35mm", applied["prompt"])
        self.assertEqual(applied["steps"], 32)
        self.assertTrue(applied["tiled_vae"])

        custom = presets.apply_preset("red paper boat", style="cinematic", steps=12, cfg=4.5)
        self.assertEqual(custom["steps"], 12)
        self.assertEqual(custom["cfg"], 4.5)

        with self.assertRaises(ValueError):
            presets.apply_preset("boat", style="nonexistent")


class StreamingLLMTests(unittest.TestCase):
    def test_stream_chat_ollama_ndjson_and_openai_sse(self):
        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                if self.path == "/api/chat":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    lines = [
                        {"message": {"content": "Ola "}, "done": False},
                        {"message": {"content": "mundo!"}, "done": False},
                        {"message": {"content": ""}, "done": True, "eval_count": 4},
                    ]
                    for item in lines:
                        self.wfile.write((json.dumps(item) + "\n").encode("utf-8"))
                        self.wfile.flush()
                elif self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    events = [
                        {"choices": [{"delta": {"content": "Hello "}}]},
                        {"choices": [{"delta": {"content": "local!"}}], "usage": {"completion_tokens": 3}},
                    ]
                    for item in events:
                        self.wfile.write(f"data: {json.dumps(item)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

        srv = HTTPServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"
            with patch.dict(os.environ, {"IA_OLLAMA_URL": url, "IA_OPENAI_URL": url}):
                ollama_chunks = list(llm_client.stream_chat([{"role": "user", "content": "hi"}], model="qwen3:4b", backend="ollama"))
                self.assertEqual("".join(c["delta"] for c in ollama_chunks), "Ola mundo!")
                self.assertTrue(ollama_chunks[-1]["done"])
                self.assertEqual(ollama_chunks[-1]["eval_count"], 4)

                oa_chunks = list(llm_client.stream_chat([{"role": "user", "content": "hi"}], model="local-gguf", backend="openai"))
                self.assertEqual("".join(c["delta"] for c in oa_chunks), "Hello local!")
                self.assertTrue(oa_chunks[-1]["done"])
                self.assertEqual(oa_chunks[-1]["eval_count"], 3)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_resolve_backend_auto_falls_back_to_openai(self):
        def fake_list(backend):
            if backend == "ollama":
                raise OSError("offline")
            return ["llama-3.2"]

        with patch.object(llm_client, "list_models", side_effect=fake_list):
            self.assertEqual(llm_client.resolve_backend("auto"), "openai")


class ControlNetInpaintUpscaleTests(unittest.TestCase):
    def test_controlnet_and_inpainting_graphs(self):
        g = community.image_graph(
            "v1-5.safetensors", "cyberpunk boat", 42, 512,
            init_image="base.png",
            mask_image="mask.png",
            mask_channel="alpha",
            grow_mask_by=8,
            controlnet="control_v11p_sd15_canny_fp16.safetensors",
            control_image="edges.png",
            control_strength=0.75,
        )
        self.assertEqual(g["cn_loader"]["class_type"], "ControlNetLoader")
        self.assertEqual(g["cn_apply"]["class_type"], "ControlNetApplyAdvanced")
        self.assertEqual(g["5"]["inputs"]["positive"], ["cn_apply", 0])
        self.assertEqual(g["5"]["inputs"]["negative"], ["cn_apply", 1])
        self.assertEqual(g["mask_load"]["class_type"], "LoadImageMask")
        self.assertEqual(g["mask_load"]["inputs"]["channel"], "alpha")
        self.assertEqual(g["4"]["class_type"], "VAEEncodeForInpaint")
        self.assertEqual(g["4"]["inputs"]["grow_mask_by"], 8)

        with self.assertRaisesRegex(ValueError, "requires an init_image"):
            community.image_graph("v1-5.safetensors", "boat", 1, mask_image="mask.png")
        with self.assertRaisesRegex(ValueError, "ControlNet requires both"):
            community.image_graph("v1-5.safetensors", "boat", 1, controlnet="c.safetensors")

    def test_upscale_graphs_and_model_categories(self):
        g_simple = community.upscale_graph("frame.png", scale_by=2.0, method="lanczos")
        self.assertEqual(g_simple["2"]["class_type"], "ImageScaleBy")
        self.assertEqual(g_simple["3"]["class_type"], "SaveImage")

        g_model = community.upscale_graph("frame.png", upscale_model="4x-UltraSharp.safetensors", post_scale=0.5)
        self.assertEqual(g_model["2"]["class_type"], "UpscaleModelLoader")
        self.assertEqual(g_model["3"]["class_type"], "ImageUpscaleWithModel")
        self.assertEqual(g_model["4"]["class_type"], "ImageScaleBy")
        self.assertEqual(g_model["5"]["class_type"], "SaveImage")

        self.assertEqual(model_registry.infer_comfyui_category("control_v11p_sd15_canny_fp16.safetensors"), "controlnet")
        self.assertEqual(model_registry.infer_comfyui_category("4x-UltraSharp.safetensors"), "upscale_models")

        packs = modelpacks.manifest()
        self.assertIn("sd15-controlnet-canny", packs)
        asset = modelpacks.Asset(*packs["sd15-controlnet-canny"]["assets"][0])
        self.assertEqual(asset.category, "controlnet")

        disk = model_registry.check_disk_space(tempfile.gettempdir(), needed_bytes=1024)
        self.assertGreater(disk["total_gib"], 0)
        self.assertIn("fits_disk", disk)


class HistoryV100AndPipelinesTests(unittest.TestCase):
    def test_sqlite_schema_migration_favorites_tags_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "legacy_v030.sqlite3"
            # Create a legacy v0.3.0 table without favorite/tags/notes columns
            conn = sqlite3.connect(str(db))
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE generations (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            created_at REAL NOT NULL,
                            kind TEXT NOT NULL,
                            prompt TEXT NOT NULL,
                            negative TEXT NOT NULL DEFAULT '',
                            model TEXT NOT NULL DEFAULT '',
                            backend TEXT NOT NULL DEFAULT '',
                            seed INTEGER,
                            width INTEGER,
                            height INTEGER,
                            steps INTEGER,
                            cfg REAL,
                            seconds REAL NOT NULL DEFAULT 0.0,
                            files_json TEXT NOT NULL DEFAULT '[]',
                            params_json TEXT NOT NULL DEFAULT '{}'
                        )
                        """
                    )
                    conn.execute(
                        "INSERT INTO generations (created_at, kind, prompt, model, seed) VALUES (100.0, 'image', 'legacy boat', 'v1-5.safetensors', 7)"
                    )
            finally:
                conn.close()

            store = history_store.HistoryStore(db)
            entries = store.list_entries()
            self.assertEqual(len(entries), 1)
            self.assertFalse(entries[0]["favorite"])
            self.assertEqual(entries[0]["tags"], [])

            eid = entries[0]["id"]
            self.assertTrue(store.set_favorite(eid, True))
            self.assertTrue(store.update_tags(eid, "Cinematografico, Boat, boat", notes="keep this seed"))
            favs = store.list_entries(favorites_only=True, tag="boat")
            self.assertEqual(len(favs), 1)
            self.assertEqual(favs[0]["tags"], ["cinematografico", "boat"])
            self.assertEqual(favs[0]["notes"], "keep this seed")
            self.assertEqual(store.stats()["favorites"], 1)

            out_json = Path(tmp) / "hist.json"
            out_csv = Path(tmp) / "hist.csv"
            store.export_json(out_json, favorites_only=True)
            store.export_csv(out_csv, favorites_only=True)
            self.assertEqual(len(json.loads(out_json.read_text(encoding="utf-8"))["entries"]), 1)
            self.assertIn("legacy boat", out_csv.read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                store.export_json(out_json)

    def test_storyboard_pipeline_with_narration_mux_and_upscale_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sb_out"
            fake_story = {"prompts": ["s1", "s2"], "model": "qwen3:4b", "backend": "ollama", "elapsed_seconds": 0.1}
            fake_imgs = [{"index": 1, "files": [{"filename": "a.png", "subfolder": "", "type": "output"}]}, {"index": 2, "files": [{"filename": "b.png", "subfolder": "", "type": "output"}]}]
            fake_vid = {"prompt_id": "v1", "status": "success", "success": True, "seconds": 1.0, "files": [{"filename": "sb.mp4", "subfolder": "", "type": "output"}], "error": None, "raw_outputs": {}}

            def fake_synth(text, out_wav, **_kw):
                out_wav.write_bytes(b"RIFFWAVE")
                return {"engine": "piper", "output": str(out_wav), "bytes": 8, "characters": len(text)}

            def fake_mux(vid, wav, out_mp4):
                out_mp4.write_bytes(b"MUXED")
                return out_mp4

            with (
                patch.object(llm_client, "expand_storyboard", return_value=fake_story),
                patch.object(llm_client, "unload_ollama_models", return_value=[]),
                patch.object(community, "resolve_checkpoint", return_value="v1-5.safetensors"),
                patch.object(community, "generate_images", return_value=fake_imgs),
                patch.object(community, "fetch_comfyui_file", return_value=b"BIN"),
                patch.object(community, "upload_image_to_comfyui", side_effect=["u1.png", "u2.png"]),
                patch.object(community, "submit", return_value="v1"),
                patch.object(community, "wait_for_job", return_value=fake_vid),
                patch.object(tts_local, "synthesize", side_effect=fake_synth),
                patch.object(tts_local, "mux_video_audio", side_effect=fake_mux),
                patch.object(pipelines.shutil, "which", return_value="ffmpeg"),
            ):
                res = pipelines.run_storyboard_to_video("boat", frames=2, narration_text="Hello world", output_dir=out_dir)
            self.assertTrue(res["muxed_video"].endswith("storyboard_narrated.mp4"))
            self.assertTrue(Path(res["muxed_video"]).is_file())

            with patch.object(community, "run_upscale", return_value={"prompt_id": "u1", "files": [{"filename": "up.png"}]}):
                batch = pipelines.run_upscale_batch([Path(tmp) / "a.png", Path(tmp) / "b.png"], scale_by=2.0)
            self.assertEqual(batch["count"], 2)


class DoctorCliPackagingAndWebV100Tests(unittest.TestCase):
    def test_version_100_doctor_json_presets_config_and_setup_py(self):
        self.assertTrue(community.VERSION.startswith("1."))
        setup_text = (community.ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn(f'version="{community.VERSION}"', setup_text)
        self.assertIn("ia-local=community:main", setup_text)

        fake_prof = hardware.build_profile(gpus=[], ram_mib=(16384, 10000))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            buf = io.StringIO()
            with (
                patch.dict(os.environ, {"IA_CONFIG_FILE": str(cfg)}),
                patch.object(hardware, "build_profile", return_value=fake_prof),
                patch.object(community, "service_statuses", return_value={k: {"url": "http://127.0.0.1:1", "reachable": False} for k in community.ENDPOINTS}),
                redirect_stdout(buf),
            ):
                rc = community.main(["doctor", "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["version"], community.VERSION)
            self.assertIn("readiness_score", rep)
            self.assertIn("disk", rep)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = community.main(["presets", "--json"])
            self.assertEqual(rc2, 0)
            self.assertIn("cinematic", [s["id"] for s in json.loads(buf2.getvalue())["styles"]])

            buf3 = io.StringIO()
            with patch.dict(os.environ, {"IA_CONFIG_FILE": str(cfg)}), redirect_stdout(buf3):
                rc3 = community.main(["config", "set", "web_port", "8799"])
            self.assertEqual(rc3, 0)
            self.assertEqual(json.loads(buf3.getvalue())["value"], 8799)

            buf4 = io.StringIO()
            with patch.object(community, "preflight_comfyui_graph", return_value={"ok": True, "missing_nodes": [], "missing_models": [], "warnings": []}), redirect_stdout(buf4):
                rc4 = community.main(["upscale", "boat.png", "--scale", "2.0", "--preflight-only"])
            self.assertEqual(rc4, 0)
            self.assertTrue(json.loads(buf4.getvalue())["ok"])

    def test_cli_stream_chat_image_presets_and_history_management(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "h.sqlite3"
            out_csv = Path(tmp) / "exp.csv"

            def fake_stream(*_a, **_kw):
                yield {"delta": "Stream ", "done": False, "backend": "ollama", "model": "qwen3:4b"}
                yield {"delta": "OK", "done": False, "backend": "ollama", "model": "qwen3:4b"}
                yield {"delta": "", "done": True, "backend": "ollama", "model": "qwen3:4b", "content": "Stream OK", "eval_count": 2, "elapsed_seconds": 0.1, "tokens_per_sec": 20.0}

            buf = io.StringIO()
            with patch.object(llm_client, "stream_chat", side_effect=fake_stream), redirect_stdout(buf):
                rc = community.main(["chat", "hi", "--stream"])
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "Stream OK")

            captured = {}

            def fake_gen(ckpt, prompts, **kw):
                captured["ckpt"] = ckpt
                captured["prompts"] = prompts
                captured["kw"] = kw
                return [{"index": 1, "files": [{"filename": "x.png"}]}]

            buf2 = io.StringIO()
            with (
                patch.object(community, "resolve_checkpoint", return_value="v1-5.safetensors"),
                patch.object(community, "generate_images", side_effect=fake_gen),
                redirect_stdout(buf2),
            ):
                rc2 = community.main(["image", "--prompt", "red boat", "--preset", "cinematic", "--quality", "high-detail", "--wait"])
            self.assertEqual(rc2, 0)
            self.assertIn("35mm", captured["prompts"][0])
            self.assertEqual(captured["kw"]["steps"], 32)
            self.assertTrue(captured["kw"]["tiled_vae"])

            st = history_store.HistoryStore(db)
            eid = st.record("image", "boat preset test", model="v1-5.safetensors", seed=5)
            with patch.dict(os.environ, {"IA_HISTORY_DB": str(db)}):
                self.assertEqual(community.main(["history", "favorite", "--id", str(eid)]), 0)
                self.assertEqual(community.main(["history", "tag", "--id", str(eid), "--tags", "v1,hero", "--notes", "ok"]), 0)
                self.assertEqual(community.main(["history", "export", "--format", "csv", "--favorites", "--out", str(out_csv)]), 0)
            self.assertIn("boat preset test", out_csv.read_text(encoding="utf-8"))

    def test_preflight_checks_controlnet_and_upscale_models(self):
        def fake_obj_info(_svc, path, timeout=10):
            node = path.split("/")[-1]
            if node == "ControlNetLoader":
                return {"ControlNetLoader": {"input": {"required": {"control_net_name": [["other_cn.safetensors"]]}}}}
            if node == "UpscaleModelLoader":
                return {"UpscaleModelLoader": {"input": {"required": {"model_name": [["installed_4x.safetensors"]]}}}}
            return {node: {"input": {"required": {}}}}

        with patch.object(community, "read_json", side_effect=fake_obj_info):
            cn_graph = community.image_graph(
                "v1-5.safetensors", "boat", 1,
                controlnet="missing_cn.safetensors", control_image="edge.png",
            )
            pf_cn = community.preflight_comfyui_graph(cn_graph)
            self.assertFalse(pf_cn["ok"])
            self.assertTrue(any(m["requested"] == "missing_cn.safetensors" for m in pf_cn["missing_models"]))

            up_graph = community.upscale_graph("boat.png", upscale_model="missing_4x.safetensors")
            pf_up = community.preflight_comfyui_graph(up_graph)
            self.assertFalse(pf_up["ok"])
            self.assertTrue(any(m["requested"] == "missing_4x.safetensors" for m in pf_up["missing_models"]))

    def test_web_ui_v100_routes_config_presets_stream_favorite_export_and_upscale(self):
        fake_prof = hardware.build_profile(gpus=[], ram_mib=(16384, 10000))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            db = Path(tmp) / "h.sqlite3"
            with patch.dict(os.environ, {"IA_CONFIG_FILE": str(cfg)}):
                server, token, _ = web_ui.create_server("127.0.0.1", 0, history_db=db)
                base = f"http://127.0.0.1:{server.server_address[1]}"
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                try:
                    def post(path, body):
                        req = Request(base + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", "X-Community-Token": token}, method="POST")
                        with urlopen(req, timeout=5) as r:
                            return r.status, json.loads(r.read().decode("utf-8"))

                    with (
                        patch.object(hardware, "build_profile", return_value=fake_prof),
                        patch.object(community, "service_statuses", return_value={k: {"url": "http://127.0.0.1:1", "reachable": False} for k in community.ENDPOINTS}),
                    ):
                        with urlopen(base + "/api/health", timeout=5) as r:
                            h = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(h["version"], community.VERSION)
                    self.assertIn("disk", h)
                    self.assertIn("config", h)

                    with urlopen(base + "/api/presets", timeout=5) as r:
                        pre = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(any(s["id"] == "cinematic" for s in pre["styles"]))

                    st, cfg_rep = post("/api/config", {"settings": {"language": "en", "web_port": 8777}})
                    self.assertEqual(st, 200)
                    self.assertEqual(cfg_rep["settings"]["language"], "en")
                    self.assertEqual(cfg_rep["settings"]["web_port"], 8777)

                    # Reject non-loopback URL via API
                    bad_req = Request(
                        base + "/api/config",
                        data=json.dumps({"settings": {"comfyui_url": "http://10.0.0.5:8188"}}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Community-Token": token},
                        method="POST",
                    )
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(bad_req, timeout=5)
                    self.assertEqual(ctx.exception.code, 400)

                    # SSE streaming chat route
                    def fake_stream(*_a, **_kw):
                        yield {"delta": "Hi ", "done": False, "backend": "ollama", "model": "qwen3:4b"}
                        yield {"delta": "v1!", "done": False, "backend": "ollama", "model": "qwen3:4b"}
                        yield {"delta": "", "done": True, "backend": "ollama", "model": "qwen3:4b", "content": "Hi v1!", "eval_count": 2, "elapsed_seconds": 0.1, "tokens_per_sec": 20.0}

                    with patch.object(llm_client, "stream_chat", side_effect=fake_stream):
                        sreq = Request(
                            base + "/api/llm/chat/stream",
                            data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "X-Community-Token": token},
                            method="POST",
                        )
                        with urlopen(sreq, timeout=5) as r:
                            self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                            body_txt = r.read().decode("utf-8")
                    self.assertIn("Hi v1!", body_txt)

                    # History favorite + tag + CSV/JSON export
                    st_store = history_store.HistoryStore(db)
                    eid = st_store.record("image", "test boat", model="v1-5.safetensors", seed=12)
                    st, rep = post("/api/history/favorite", {"id": eid, "favorite": True})
                    self.assertTrue(rep["updated"])
                    st, rep = post("/api/history/tag", {"id": eid, "tags": "hero,boat"})
                    self.assertTrue(rep["updated"])
                    with urlopen(base + "/api/history/export?format=csv&favorites=1", timeout=5) as r:
                        csv_body = r.read().decode("utf-8")
                    self.assertIn("test boat", csv_body)
                    self.assertIn("hero,boat", csv_body)

                    # Upscale job route
                    with patch.object(community, "run_upscale", return_value={"prompt_id": "up1", "files": [{"filename": "up.png"}], "seconds": 0.4}):
                        st, rep = post("/api/image/upscale", {"image": "boat.png", "scale_by": 2.0})
                        self.assertEqual(st, 202)
                        jid = rep["job"]["id"]
                        for _ in range(100):
                            with urlopen(base + f"/api/jobs/{jid}", timeout=5) as r:
                                jdata = json.loads(r.read().decode("utf-8"))
                            if jdata["job"]["status"] != "running":
                                break
                            time.sleep(0.02)
                        self.assertEqual(jdata["job"]["status"], "completed")
                finally:
                    server.shutdown()
                    server.server_close()


if __name__ == "__main__":
    unittest.main()
