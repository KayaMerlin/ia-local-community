from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
import unittest
from urllib.request import Request, urlopen
from unittest.mock import patch

import comfy_ws
import community
import history_store
import llm_client
import pipelines
import tts_local
import web_ui
import workflows


class LLMClientAndRelayTests(unittest.TestCase):
    def test_loopback_guards_reject_external_openai_and_ollama_urls(self):
        with patch.dict(os.environ, {"IA_OPENAI_URL": "http://192.168.1.10:8081"}):
            with self.assertRaisesRegex(ValueError, "loopback"):
                llm_client.openai_url()
        with patch.dict(os.environ, {"IA_OLLAMA_URL": "https://localhost:11434"}):
            with self.assertRaisesRegex(ValueError, "loopback"):
                llm_client.ollama_url()

    def test_vram_relay_unloads_resident_ollama_models_and_comfyui(self):
        calls = []

        def fake_http(base, path, payload=None, timeout=0):
            calls.append((path, payload))
            if path == "/api/ps":
                return {"models": [{"name": "qwen3:8b"}, {"name": "qwen2.5-coder:7b"}]}
            return {"done": True}

        with patch.object(llm_client, "_http_json", side_effect=fake_http):
            unloaded = llm_client.unload_ollama_models()
            self.assertEqual(unloaded, ["qwen3:8b", "qwen2.5-coder:7b"])
            self.assertEqual(calls[1][1]["keep_alive"], 0)
            self.assertTrue(llm_client.release_comfyui_for_llm())

    def test_chat_supports_ollama_and_openai_compatible_backends(self):
        with patch.object(llm_client, "_http_json", return_value={"message": {"content": "Hello from Ollama"}, "eval_count": 12}):
            out = llm_client.chat([{"role": "user", "content": "hi"}], model="qwen3:1.7b", backend="ollama")
        self.assertEqual(out["content"], "Hello from Ollama")
        self.assertEqual(out["eval_count"], 12)

        openai_reply = {"choices": [{"message": {"content": "Hello from llama-server"}}], "usage": {"completion_tokens": 9}}
        with (
            patch.object(llm_client, "_http_json", return_value=openai_reply),
            patch.object(llm_client, "release_comfyui_for_llm", return_value=True) as relay,
        ):
            out2 = llm_client.chat([{"role": "user", "content": "hi"}], model="local-gguf", backend="openai", relay_vram=True)
        self.assertEqual(out2["content"], "Hello from llama-server")
        self.assertTrue(out2["relayed_vram"])
        relay.assert_called_once()

    def test_enhance_prompt_and_expand_storyboard_strip_think_and_parse_json(self):
        fake_chat = {
            "backend": "ollama", "model": "qwen3:4b", "elapsed_seconds": 0.4, "eval_count": 40, "relayed_vram": False,
            "content": '<think>internal</think>{"positive": "red origami boat in rain puddle, cinematic", "negative": "blurry, watermark"}',
        }
        with patch.object(llm_client, "chat", return_value=fake_chat):
            enh = llm_client.enhance_prompt("barco de papel na chuva", mode="image", style="cinematic")
        self.assertEqual(enh["positive"], "red origami boat in rain puddle, cinematic")
        self.assertEqual(enh["negative"], "blurry, watermark")

        fake_sb = {**fake_chat, "content": '["Frame 1 wide shot", "Frame 2 close up", "Frame 3 rain ripples"]'}
        with patch.object(llm_client, "chat", return_value=fake_sb):
            sb = llm_client.expand_storyboard("boat journey", frames=3)
        self.assertEqual(len(sb["prompts"]), 3)
        self.assertEqual(sb["prompts"][0], "Frame 1 wide shot")


class HistoryAndOfflineRAGTests(unittest.TestCase):
    def test_sqlite_history_crud_search_and_repo_guard(self):
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            history_store.HistoryStore(history_store.ROOT / "bad.sqlite3")

        with tempfile.TemporaryDirectory() as tmp:
            store = history_store.HistoryStore(Path(tmp) / "hist.sqlite3")
            id1 = store.record("image", "red origami boat", model="v1-5.safetensors", seed=42, width=512, height=512, files=[{"filename": "a.png"}])
            id2 = store.record("video", "ocean waves sunset", model="wan2.1", backend="wan", seed=7)
            self.assertEqual(store.stats()["total"], 2)
            self.assertEqual(len(store.list_entries(kind="image")), 1)
            self.assertEqual(store.list_entries(query="origami")[0]["id"], id1)
            self.assertEqual(store.get_entry(id2)["backend"], "wan")
            self.assertTrue(store.delete_entry(id1))
            self.assertIsNone(store.get_entry(id1))

    def test_offline_bm25_rag_retrieves_relevant_chunks_and_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "gpu.md"
            d2 = Path(tmp) / "cooking.txt"
            d1.write_text("ComfyUI with --lowvram and VAEDecodeTiled allows 4 GB GPUs to render SD 1.5 without OOM.", encoding="utf-8")
            d2.write_text("Boil salted water for ten minutes before adding pasta and olive oil.", encoding="utf-8")

            chunks = history_store.retrieve_chunks("How to run ComfyUI on 4 GB GPU without OOM?", [Path(tmp)], top_k=2)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["source"], "gpu.md")

            with patch.object(llm_client, "chat", return_value={"content": "Use --lowvram and VAEDecodeTiled [gpu.md #1].", "model": "qwen3:4b", "backend": "ollama", "elapsed_seconds": 0.2}):
                ans = history_store.answer_documents("How to avoid OOM?", [d1, d2])
            self.assertIn("VAEDecodeTiled", ans["answer"])
            self.assertEqual(ans["chunks"][0]["source"], "gpu.md")


class ComfyWebSocketTests(unittest.TestCase):
    def test_rfc6455_frame_codec_and_nonlocal_rejection(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            comfy_ws.LoopbackComfyWS("http://192.168.1.9:8188", "cid")

        # Verify masked client frame decodes cleanly via read_server_frame for both short and 16-bit payloads
        for payload in (b'{"ok": true}', b"x" * 300):
            frame = comfy_ws.encode_client_frame(0x1, payload)
            s1, s2 = socket.socketpair()
            try:
                s1.sendall(frame)
                opcode, decoded = comfy_ws.read_server_frame(s2)
                self.assertEqual(opcode, 0x1)
                self.assertEqual(decoded, payload)
            finally:
                s1.close()
                s2.close()

    def test_live_loopback_ws_streams_steps_until_completion(self):
        def make_server_frame(text: str) -> bytes:
            data = text.encode("utf-8")
            if len(data) < 126:
                return bytes([0x81, len(data)]) + data
            return bytes([0x81, 126]) + struct.pack("!H", len(data)) + data

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def server_thread():
            conn, _ = srv.accept()
            try:
                raw_req = bytearray()
                while b"\r\n\r\n" not in raw_req:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    raw_req.extend(chunk)
                req = raw_req.decode("iso-8859-1")
                key = next(line.split(":", 1)[1].strip() for line in req.splitlines() if line.lower().startswith("sec-websocket-key:"))
                resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {comfy_ws.expected_accept(key)}\r\n\r\n"
                ).encode("ascii")
                events = [
                    {"type": "executing", "data": {"node": "5", "prompt_id": "pid-1"}},
                    {"type": "progress", "data": {"node": "5", "value": 10, "max": 20, "prompt_id": "pid-1"}},
                    {"type": "progress", "data": {"node": "5", "value": 20, "max": 20, "prompt_id": "pid-1"}},
                    {"type": "executing", "data": {"node": None, "prompt_id": "pid-1"}},
                ]
                # Coalesce handshake headers and initial frames in one send to verify zero-loss buffering.
                conn.sendall(resp + b"".join(make_server_frame(json.dumps(evt)) for evt in events))
                try:
                    conn.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=server_thread, daemon=True)
        t.start()
        seen = []
        res = comfy_ws.watch_prompt_ws(f"http://127.0.0.1:{port}", "cid-1", "pid-1", progress_cb=seen.append, timeout=5.0)
        t.join(timeout=2)
        self.assertTrue(res["finished"])
        self.assertEqual(res["last_step"], 20)
        self.assertTrue(any(e.get("event") == "progress" and e.get("percent") == 50.0 for e in seen))

    def test_ws_handles_chunked_frames_and_trailing_handshake_bytes(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def make_frame(text: str) -> bytes:
            data = text.encode("utf-8")
            hdr = bytes([0x81, len(data)]) if len(data) < 126 else bytes([0x81, 126]) + len(data).to_bytes(2, "big")
            return hdr + data

        def server_thread():
            conn, _ = srv.accept()
            try:
                raw_req = bytearray()
                while b"\r\n\r\n" not in raw_req:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    raw_req.extend(chunk)
                req = raw_req.decode("iso-8859-1")
                key = next(line.split(":", 1)[1].strip() for line in req.splitlines() if line.lower().startswith("sec-websocket-key:"))
                resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {comfy_ws.expected_accept(key)}\r\n\r\n"
                ).encode("ascii")
                f1 = make_frame(json.dumps({"type": "progress", "data": {"node": "3", "value": 1, "max": 2, "prompt_id": "p2"}}))
                f2 = make_frame(json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "p2"}}))
                # Send handshake + first half of frame 1 together, then remaining bytes after a tiny delay.
                conn.sendall(resp + f1[:7])
                time.sleep(0.02)
                conn.sendall(f1[7:] + f2)
                try:
                    conn.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=server_thread, daemon=True)
        t.start()
        seen = []
        res = comfy_ws.watch_prompt_ws(f"http://127.0.0.1:{port}", "cid-2", "p2", progress_cb=seen.append, timeout=5.0)
        t.join(timeout=2)
        self.assertTrue(res["finished"])
        self.assertEqual(res["last_step"], 1)
        self.assertEqual(res["total_steps"], 2)


class WorkflowAndLoraFluxTests(unittest.TestCase):
    def test_workflow_importer_extracts_fields_applies_overrides_and_rejects_ui_graph(self):
        with self.assertRaisesRegex(ValueError, "Export \\(API\\)"):
            workflows.validate_api_workflow({"nodes": [], "links": []})

        graph = community.image_graph("v1-5.safetensors", "original boat", 42, 512)
        fields = workflows.extract_editable_fields(graph)
        keys = {f["key"] for f in fields}
        self.assertIn("1.ckpt_name", keys)
        self.assertIn("2.text", keys)
        self.assertIn("5.seed", keys)
        self.assertNotIn("5.model", keys)  # linked socket must not be editable

        updated = workflows.apply_overrides(graph, {"2.text": "new prompt", "5.seed": "99", "5.cfg": "7.5"})
        self.assertEqual(updated["2"]["inputs"]["text"], "new prompt")
        self.assertEqual(updated["5"]["inputs"]["seed"], 99)
        self.assertEqual(updated["5"]["inputs"]["cfg"], 7.5)
        self.assertEqual(graph["2"]["inputs"]["text"], "original boat")  # original unchanged

        with self.assertRaisesRegex(ValueError, "linked socket"):
            workflows.apply_overrides(graph, {"5.model": "bad"})

    def test_lora_chaining_flux_graph_and_identity_anchor_continuity(self):
        spec = community.parse_lora_spec("watercolour.safetensors:0.75:0.6")
        self.assertEqual(spec, {"name": "watercolour.safetensors", "strength_model": 0.75, "strength_clip": 0.6})

        graph = community.image_graph("v1-5.safetensors", "boat", 1, 512, loras=["a.safetensors:0.8", "b.safetensors:0.5"])
        self.assertEqual(graph["lora_1"]["class_type"], "LoraLoader")
        self.assertEqual(graph["lora_2"]["inputs"]["model"], ["lora_1", 0])
        self.assertEqual(graph["5"]["inputs"]["model"], ["lora_2", 0])
        self.assertEqual(graph["2"]["inputs"]["clip"], ["lora_2", 1])

        flux = community.flux_image_graph("flux1-dev-Q4_K_S.gguf", "neon alley", 7, loader="gguf", loras=["detail.safetensors:0.7"])
        self.assertEqual(flux["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(flux["2"]["class_type"], "DualCLIPLoader")
        self.assertEqual(flux["5"]["class_type"], "FluxGuidance")
        self.assertEqual(flux["7"]["class_type"], "EmptySD3LatentImage")
        self.assertEqual(flux["lora_1"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(flux["8"]["inputs"]["model"], ["lora_1", 0])

        # Identity anchor continuity: frame 1 becomes anchor, frame 3 re-anchors to frame 1 (interval=2)
        submitted = []

        def fake_submit(g, min_v, allow_low=False, **kw):
            submitted.append((g, kw))
            return f"j-{len(submitted)}"

        def fake_wait(pid, **kw):
            return {"prompt_id": pid, "status": "success", "success": True, "seconds": 0.5, "files": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}], "error": None, "raw_outputs": {}}

        with (
            patch.object(community, "submit", side_effect=fake_submit),
            patch.object(community, "wait_for_job", side_effect=fake_wait),
            patch.object(community, "fetch_comfyui_file", return_value=b"\x89PNG"),
            patch.object(community, "upload_image_to_comfyui", side_effect=["f1.png", "f2.png", "f3.png"]),
        ):
            res = community.generate_images(
                "v1-5.safetensors", ["scene"], count=4, chain=True, anchor_first=True, anchor_interval=2, relay_vram=True,
            )
        self.assertTrue(submitted[0][1].get("relay_vram"))
        self.assertEqual(submitted[1][0]["8"]["inputs"]["image"], "f1.png")
        self.assertEqual(submitted[2][0]["8"]["inputs"]["image"], "f1.png")  # re-anchored at idx=2!
        self.assertEqual(res[2]["chained_from"], "anchor")


class TTSAndPipelineTests(unittest.TestCase):
    def test_tts_piper_and_no_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            voice = Path(tmp) / "pt_BR.onnx"
            voice.write_bytes(b"fake-onnx")
            out_wav = Path(tmp) / "out.wav"

            def fake_run(cmd, **kwargs):
                out_idx = cmd.index("--output_file") + 1
                Path(cmd[out_idx]).write_bytes(b"RIFF....WAVE")
                return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            with (
                patch.object(tts_local.shutil, "which", side_effect=lambda name: "piper" if "piper" in name else None),
                patch.object(tts_local.subprocess, "run", side_effect=fake_run),
            ):
                info = tts_local.synthesize("Olá mundo", out_wav, engine="piper", voice_model=voice, speed=1.0)
                self.assertEqual(info["engine"], "piper")
                self.assertTrue(out_wav.is_file())
                with self.assertRaises(FileExistsError):
                    tts_local.synthesize("Segunda vez", out_wav, engine="piper", voice_model=voice)

    def test_storyboard_to_video_pipeline_end_to_end(self):
        fake_story = {"prompts": ["shot 1", "shot 2"], "model": "qwen3:4b", "backend": "ollama", "elapsed_seconds": 0.1}
        fake_imgs = [
            {"index": 1, "files": [{"filename": "f1.png", "subfolder": "", "type": "output"}]},
            {"index": 2, "files": [{"filename": "f2.png", "subfolder": "", "type": "output"}]},
        ]
        fake_vid = {"prompt_id": "v1", "status": "success", "success": True, "seconds": 1.0, "files": [{"filename": "sb.mp4"}], "error": None, "raw_outputs": {}}
        with (
            patch.object(llm_client, "expand_storyboard", return_value=fake_story),
            patch.object(llm_client, "unload_ollama_models", return_value=["qwen3:4b"]) as relay_mock,
            patch.object(community, "resolve_checkpoint", return_value="v1-5.safetensors"),
            patch.object(community, "generate_images", return_value=fake_imgs),
            patch.object(community, "fetch_comfyui_file", return_value=b"\x89PNG"),
            patch.object(community, "upload_image_to_comfyui", side_effect=["u1.png", "u2.png"]),
            patch.object(community, "submit", return_value="v1"),
            patch.object(community, "wait_for_job", return_value=fake_vid),
        ):
            out = pipelines.run_storyboard_to_video("red boat in rain", frames=2, relay_vram=True)
        relay_mock.assert_called_once()
        self.assertEqual(out["unloaded_ollama"], ["qwen3:4b"])
        self.assertEqual(out["video"]["files"][0]["filename"], "sb.mp4")

    def test_web_ui_v030_routes_llm_workflow_history_rag_and_tts(self):
        with tempfile.TemporaryDirectory() as tmp:
            server, token, _ = web_ui.create_server("127.0.0.1", 0, history_db=Path(tmp) / "h.sqlite3")
            base = f"http://127.0.0.1:{server.server_address[1]}"
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def post(path, body):
                    req = Request(base + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", "X-Community-Token": token}, method="POST")
                    with urlopen(req, timeout=5) as r:
                        return r.status, json.loads(r.read().decode("utf-8"))

                with patch.object(llm_client, "chat", return_value={"backend": "ollama", "model": "qwen3:4b", "content": "Hi!", "eval_count": 3, "elapsed_seconds": 0.1, "relayed_vram": False}):
                    st, rep = post("/api/llm/chat", {"messages": [{"role": "user", "content": "hello"}]})
                self.assertEqual(st, 200)
                self.assertEqual(rep["reply"]["content"], "Hi!")

                with patch.object(llm_client, "enhance_prompt", return_value={"positive": "detailed boat", "negative": "blurry", "mode": "image", "style": "cinematic", "model": "qwen3:4b", "backend": "ollama", "elapsed_seconds": 0.1}):
                    st, rep = post("/api/llm/enhance", {"idea": "boat"})
                self.assertEqual(rep["enhanced"]["positive"], "detailed boat")

                wf = community.image_graph("v1-5.safetensors", "boat", 42, 512)
                st, rep = post("/api/workflow/inspect", {"workflow": wf, "preflight": False})
                self.assertEqual(st, 200)
                self.assertEqual(rep["node_count"], 7)
                self.assertTrue(any(f["key"] == "2.text" for f in rep["fields"]))

                with urlopen(base + "/api/history", timeout=5) as r:
                    hdata = json.loads(r.read().decode("utf-8"))
                self.assertTrue(hdata["ok"])
                self.assertEqual(hdata["stats"]["total"], 0)

                with patch.object(llm_client, "unload_ollama_models", return_value=["qwen3:4b"]):
                    st, rep = post("/api/llm/unload", {})
                self.assertEqual(st, 200)
                self.assertEqual(rep["unloaded"], ["qwen3:4b"])

                with patch.object(history_store, "answer_documents", return_value={"answer": "Use --lowvram", "chunks": [], "model": "qwen3:4b", "backend": "ollama"}):
                    st, rep = post("/api/tools/docs-qa", {"question": "flags?", "sources": ["a.md"]})
                self.assertEqual(st, 200)
                self.assertEqual(rep["qa"]["answer"], "Use --lowvram")

                with patch.object(tts_local, "synthesize", return_value={"engine": "piper", "output": "a.wav", "bytes": 44, "characters": 5}):
                    st, rep = post("/api/tools/speak", {"text": "hello", "output": "a.wav", "engine": "piper"})
                self.assertEqual(st, 200)
                self.assertEqual(rep["tts"]["engine"], "piper")

                with patch.object(pipelines, "run_storyboard_to_video", return_value={"pipeline": "storyboard-to-video", "prompts": ["a", "b"]}):
                    st, rep = post("/api/pipeline/storyboard", {"idea": "boat in rain", "frames": 2})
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

    def test_cli_v030_subcommands_and_recipe_validation(self):
        with self.assertRaisesRegex(ValueError, "Unsupported pipeline recipe"):
            pipelines.validate_recipe({"pipeline": "unknown"})

        with tempfile.TemporaryDirectory() as tmp:
            wf_file = Path(tmp) / "api_flow.json"
            wf_file.write_text(json.dumps(community.image_graph("v1-5.safetensors", "boat", 42, 512)), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = community.main(["workflow", str(wf_file), "--set", "2.text=updated", "--inspect"])
            self.assertEqual(rc, 0)
            fields = json.loads(buf.getvalue())
            self.assertTrue(any(f["key"] == "2.text" and f["value"] == "updated" for f in fields))

            buf2 = io.StringIO()
            with patch.object(llm_client, "enhance_prompt", return_value={"positive": "cinematic boat", "negative": "blurry"}), redirect_stdout(buf2):
                rc2 = community.main(["enhance-prompt", "boat"])
            self.assertEqual(rc2, 0)
            self.assertIn("cinematic boat", buf2.getvalue())

            buf3 = io.StringIO()
            with patch.object(community, "preflight_comfyui_graph", return_value={"ok": True, "missing_nodes": [], "missing_models": [], "warnings": []}), redirect_stdout(buf3):
                rc3 = community.main(["flux-image", "--unet", "flux.gguf", "--loader", "gguf", "--prompt", "city", "--preflight-only"])
            self.assertEqual(rc3, 0)
            self.assertTrue(json.loads(buf3.getvalue())["ok"])

            hist_db = Path(tmp) / "hist.sqlite3"
            buf4 = io.StringIO()
            with patch.dict(os.environ, {"IA_HISTORY_DB": str(hist_db)}), redirect_stdout(buf4):
                rc4 = community.main(["history", "stats"])
            self.assertEqual(rc4, 0)
            self.assertEqual(json.loads(buf4.getvalue())["total"], 0)

    def test_tts_mux_video_audio_validation_and_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "in.mp4"
            aud = Path(tmp) / "in.wav"
            out = Path(tmp) / "out.mp4"
            vid.write_bytes(b"mp4")
            aud.write_bytes(b"wav")

            def fake_ffmpeg(cmd, **kw):
                Path(cmd[-1]).write_bytes(b"muxed-mp4")
                return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            with (
                patch.object(tts_local.shutil, "which", return_value="ffmpeg"),
                patch.object(tts_local.subprocess, "run", side_effect=fake_ffmpeg),
            ):
                saved = tts_local.mux_video_audio(vid, aud, out)
            self.assertEqual(saved.read_bytes(), b"muxed-mp4")
            with self.assertRaises(FileExistsError):
                with patch.object(tts_local.shutil, "which", return_value="ffmpeg"):
                    tts_local.mux_video_audio(vid, aud, out)


if __name__ == "__main__":
    unittest.main()
