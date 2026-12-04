"""Offline unit and loopback integration tests for IA-Local-Community v1.1.0 features."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import benchmark
import cloud_client
import community
import config_store
import hardware
import history_store
import llm_client
import web_ui


class _FakeHTTPResponse:
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": content_type}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __iter__(self):
        return iter(self._buf)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class CloudClientSecurityAndProtocolsTests(unittest.TestCase):
    def test_offline_by_default_and_never_exposes_keys(self):
        with self.assertRaises(PermissionError):
            cloud_client.chat_cloud([{"role": "user", "content": "hi"}], provider="openai", allow_cloud=False)
        with self.assertRaises(PermissionError):
            list(cloud_client.stream_chat_cloud([{"role": "user", "content": "hi"}], provider="gemini", allow_cloud=False))
        with self.assertRaises(PermissionError):
            cloud_client.generate_image_cloud("boat", provider="huggingface", allow_cloud=False)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit_val", "GEMINI_API_KEY": ""}, clear=False):
            provs = {p["id"]: p for p in cloud_client.list_providers()}
            self.assertTrue(provs["openai"]["configured"])
            self.assertFalse(provs["gemini"]["configured"])
            self.assertNotIn("unit_val", json.dumps(provs))

        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                cloud_client.chat_cloud([{"role": "user", "content": "hi"}], provider="groq", allow_cloud=True)

    def test_openai_gemini_anthropic_and_hf_image_protocols(self):
        # OpenAI chat + streaming
        oa_resp = json.dumps({"choices": [{"message": {"content": "Hello OpenAI"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}),
            patch.object(cloud_client, "_open_https", return_value=_FakeHTTPResponse(oa_resp)),
        ):
            r = cloud_client.chat_cloud([{"role": "user", "content": "hi"}], provider="openai", allow_cloud=True)
        self.assertEqual(r["content"], "Hello OpenAI")
        self.assertTrue(r["used_cloud"])
        self.assertGreaterEqual(r["estimated_usd"], 0.0)

        # Gemini SSE streaming + vision chat
        gem_sse = (
            b'data: {"candidates":[{"content":{"parts":[{"text":"Ola "}]}}]}\n\n'
            b'data: {"candidates":[{"content":{"parts":[{"text":"Gemini!"}]}}],"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":4}}\n\n'
        )
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "dummy"}),
            patch.object(cloud_client, "_open_https", return_value=_FakeHTTPResponse(gem_sse, "text/event-stream")),
        ):
            chunks = list(cloud_client.stream_chat_cloud([{"role": "user", "content": "oi"}], provider="gemini", allow_cloud=True))
        self.assertEqual("".join(c["delta"] for c in chunks), "Ola Gemini!")
        self.assertTrue(chunks[-1]["done"])
        self.assertEqual(chunks[-1]["eval_count"], 4)

        # Anthropic SSE streaming
        ant_sse = (
            b'data: {"type":"content_block_delta","delta":{"text":"Hi "}}\n\n'
            b'data: {"type":"content_block_delta","delta":{"text":"Claude"}}\n\n'
            b'data: {"type":"message_delta","usage":{"output_tokens":3}}\n\n'
        )
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy"}),
            patch.object(cloud_client, "_open_https", return_value=_FakeHTTPResponse(ant_sse, "text/event-stream")),
        ):
            achunks = list(cloud_client.stream_chat_cloud([{"role": "user", "content": "hi"}], provider="anthropic", allow_cloud=True))
        self.assertEqual("".join(c["delta"] for c in achunks), "Hi Claude")
        self.assertEqual(achunks[-1]["eval_count"], 3)

        # Hugging Face Inference Image + no-overwrite guard
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "flux_out.png"
            with (
                patch.dict(os.environ, {"HF_TOKEN": "dummy"}),
                patch.object(cloud_client, "_open_https", return_value=_FakeHTTPResponse(b"\x89PNG\r\n\x1a\nFAKE", "image/png")),
            ):
                img = cloud_client.generate_image_cloud("paper boat", provider="huggingface", allow_cloud=True, output_path=out_png)
            self.assertTrue(out_png.is_file())
            self.assertEqual(img["provider"], "huggingface")
            with (
                patch.dict(os.environ, {"HF_TOKEN": "dummy"}),
                patch.object(cloud_client, "_open_https", return_value=_FakeHTTPResponse(b"\x89PNG\r\n\x1a\nFAKE", "image/png")),
                self.assertRaises(FileExistsError),
            ):
                cloud_client.generate_image_cloud("paper boat", provider="huggingface", allow_cloud=True, output_path=out_png)


class HybridRoutingVisionAndEmbeddingsTests(unittest.TestCase):
    def test_local_first_falls_back_to_cloud_only_when_allowed(self):
        fake_cloud = {"backend": "cloud:gemini", "provider": "gemini", "model": "gemini-2.5-flash", "content": "Cloud reply", "eval_count": 3, "elapsed_seconds": 0.2, "tokens_per_sec": 15.0, "used_cloud": True, "relayed_vram": False}
        with (
            patch.object(llm_client, "resolve_backend", side_effect=OSError("local offline")),
            patch.object(cloud_client, "chat_cloud", return_value=fake_cloud),
        ):
            with self.assertRaises(OSError):
                llm_client.chat([{"role": "user", "content": "hi"}], routing_mode="local-first", cloud_provider="gemini", allow_cloud=False)

            res = llm_client.chat([{"role": "user", "content": "hi"}], routing_mode="local-first", cloud_provider="gemini", allow_cloud=True)
            self.assertEqual(res["content"], "Cloud reply")
            self.assertTrue(res["used_cloud"])
            self.assertTrue(res.get("fallback_from_local"))

    def test_multimodal_vision_reverse_prompt_local_and_ocr_cloud(self):
        tiny_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        ollama_reply = {"message": {"content": '{"positive": "a red paper boat on wet asphalt, neon lights", "negative": "blurry, text"}'}}
        with (
            patch.object(llm_client, "resolve_backend", return_value="ollama"),
            patch.object(llm_client, "pick_default_model", return_value="qwen2.5vl:7b"),
            patch.object(llm_client, "_http_json", return_value=ollama_reply) as mock_http,
        ):
            vis = llm_client.describe_image(f"data:image/png;base64,{tiny_b64}", task="reverse-prompt")
        self.assertEqual(vis["positive"], "a red paper boat on wet asphalt, neon lights")
        self.assertEqual(vis["negative"], "blurry, text")
        sent_payload = mock_http.call_args[0][2]
        self.assertEqual(sent_payload["messages"][0]["images"], [tiny_b64])

        # Local embeddings via Ollama /api/embed
        with patch.object(llm_client, "_http_json", return_value={"embeddings": [[1.0, 0.0], [0.0, 1.0]]}):
            vecs = llm_client.embed_texts(["a", "b"], model="nomic-embed-text")
        self.assertEqual(vecs, [[1.0, 0.0], [0.0, 1.0]])


class HybridRagCloudUsageAndBenchmarkTests(unittest.TestCase):
    def test_hybrid_bm25_plus_embeddings_and_cloud_privacy_shield(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc1 = Path(tmp) / "hardware.md"
            doc2 = Path(tmp) / "colors.md"
            doc1.write_text("Graphics card memory management reduces out of memory crashes during video rendering.", encoding="utf-8")
            doc2.write_text("Watercolor paper texture with crimson pigment and soft pastel brush strokes.", encoding="utf-8")

            # Query uses synonym "VRAM OOM" (no exact overlap), semantic vector matches doc1
            with patch.object(llm_client, "embed_texts", return_value=[[1.0, 0.0], [0.98, 0.05], [0.0, 1.0]]):
                chunks = history_store.retrieve_chunks("VRAM OOM", [doc1, doc2], top_k=2, use_embeddings=True)
            self.assertEqual(chunks[0]["source"], "hardware.md")
            self.assertEqual(chunks[0]["retrieval_mode"], "hybrid_bm25_embeddings")

            # Fallback to BM25 cleanly when Ollama embeddings are unavailable
            with patch.object(llm_client, "embed_texts", side_effect=OSError("ollama offline")):
                fb = history_store.retrieve_chunks("Watercolor pigment", [doc1, doc2], top_k=1, use_embeddings=True)
            self.assertEqual(fb[0]["source"], "colors.md")
            self.assertEqual(fb[0]["retrieval_mode"], "bm25_fallback")

            # Privacy shield: blocks sending local docs to cloud unless BOTH flags are True
            with self.assertRaisesRegex(PermissionError, "Privacy shield"):
                history_store.answer_documents("VRAM?", [doc1], cloud_provider="gemini", allow_cloud=True, allow_cloud_docs=False)

    def test_cloud_usage_sqlite_and_benchmark_dry_run_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "hist.sqlite3"
            store = history_store.HistoryStore(db)
            store.record_cloud_usage("gemini", "gemini-2.5-flash", "chat", prompt_tokens=100, completion_tokens=50, estimated_usd=0.0001)
            store.record_cloud_usage("openai", "gpt-4o-mini", "vision", prompt_tokens=200, completion_tokens=80, estimated_usd=0.0002)
            summary = store.cloud_usage_summary()
            self.assertEqual(summary["total_calls"], 2)
            self.assertAlmostEqual(summary["total_estimated_usd"], 0.0003, places=6)

            fake_prof = hardware.build_profile(gpus=[], ram_mib=(16384, 10000))
            with patch.object(hardware, "build_profile", return_value=fake_prof):
                rep = benchmark.run_benchmark(mode="all", dry_run=True)
            self.assertEqual(rep["llm"]["status"], "dry_run")
            self.assertIn("Community Benchmark", rep["markdown"])

            out_md = Path(tmp) / "bench.md"
            benchmark.save_report(rep, out_md)
            self.assertTrue(out_md.is_file())
            with self.assertRaises(FileExistsError):
                benchmark.save_report(rep, out_md)
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                benchmark.save_report(rep, benchmark.ROOT / "bench.md")


class CliAndWebStudioV110GatewayTests(unittest.TestCase):
    def test_version_110_and_new_cli_subcommands(self):
        self.assertEqual(community.VERSION, "1.1.0")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = community.main(["cloud", "providers"])
        self.assertEqual(rc, 0)
        provs = json.loads(buf.getvalue())["providers"]
        self.assertTrue(any(p["id"] == "gemini" for p in provs))
        self.assertTrue(any(p["id"] == "openrouter" for p in provs))

        fake_prof = hardware.build_profile(gpus=[], ram_mib=(16384, 10000))
        buf2 = io.StringIO()
        with patch.object(hardware, "build_profile", return_value=fake_prof), redirect_stdout(buf2):
            rc2 = community.main(["benchmark", "--dry-run", "--json"])
        self.assertEqual(rc2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["dry_run"])

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "shot.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            buf3 = io.StringIO()
            with patch.object(llm_client, "describe_image", return_value={"task": "ocr", "content": "HELLO 123", "backend": "ollama", "model": "qwen2.5vl", "elapsed_seconds": 0.2, "used_cloud": False}), redirect_stdout(buf3):
                rc3 = community.main(["vision", str(img_path), "--task", "ocr"])
            self.assertEqual(rc3, 0)
            self.assertIn("HELLO 123", buf3.getvalue())

    def test_web_ui_v110_routes_openai_gateway_vision_cloud_image_and_html_controls(self):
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
                    # Verify v1.1 visual studio elements exist in HTML
                    with urlopen(base + "/", timeout=5) as r:
                        html = r.read().decode("utf-8")
                    for marker in ("maskCanvas", "compareSliderBox", "chatCloudProv", "visFile", "ragHybrid", "cloudImgProv"):
                        self.assertIn(marker, html)

                    with urlopen(base + "/api/cloud/providers", timeout=5) as r:
                        cp = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(cp["ok"])
                    self.assertGreaterEqual(len(cp["providers"]), 6)

                    # OpenAI-compatible local gateway: GET /v1/models & POST /v1/chat/completions with Bearer token
                    with patch.object(llm_client, "list_models", side_effect=lambda b: ["qwen3:4b"] if b == "ollama" else []):
                        with urlopen(base + "/v1/models", timeout=5) as r:
                            mlist = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(mlist["object"], "list")
                    self.assertTrue(any(m["id"] == "qwen3:4b" for m in mlist["data"]))

                    with patch.object(llm_client, "chat", return_value={"backend": "ollama", "model": "qwen3:4b", "content": "Gateway OK", "prompt_tokens": 5, "eval_count": 2, "elapsed_seconds": 0.1, "used_cloud": False}):
                        gw_req = Request(
                            base + "/v1/chat/completions",
                            data=json.dumps({"model": "qwen3:4b", "messages": [{"role": "user", "content": "ping"}]}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
                            method="POST",
                        )
                        with urlopen(gw_req, timeout=5) as r:
                            gw_rep = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(gw_rep["object"], "chat.completion")
                    self.assertEqual(gw_rep["choices"][0]["message"]["content"], "Gateway OK")

                    # Vision route
                    with patch.object(llm_client, "describe_image", return_value={"task": "reverse-prompt", "content": "boat", "positive": "detailed red boat", "negative": "blurry", "backend": "ollama", "model": "qwen2.5vl", "elapsed_seconds": 0.2, "used_cloud": False}):
                        vreq = Request(
                            base + "/api/llm/vision",
                            data=json.dumps({"data_base64": "data:image/png;base64,iVBORw0KGgo=", "task": "reverse-prompt"}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "X-Community-Token": token},
                            method="POST",
                        )
                        with urlopen(vreq, timeout=5) as r:
                            vrep = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(vrep["vision"]["positive"], "detailed red boat")

                    # Cloud image route blocks without allow_cloud, succeeds with opt-in
                    bad_cimg = Request(
                        base + "/api/image/cloud",
                        data=json.dumps({"prompt": "boat", "provider": "huggingface", "allow_cloud": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Community-Token": token},
                        method="POST",
                    )
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(bad_cimg, timeout=5)
                    self.assertEqual(ctx.exception.code, 403)

                    with patch.object(cloud_client, "generate_image_cloud", return_value={"provider": "huggingface", "model": "FLUX.1-schnell", "content_type": "image/png", "bytes_len": 8, "data_base64": "iVBORw0KGgo=", "saved_local": None, "estimated_usd": 0.0, "elapsed_seconds": 1.2, "used_cloud": True}):
                        ok_cimg = Request(
                            base + "/api/image/cloud",
                            data=json.dumps({"prompt": "boat", "provider": "huggingface", "allow_cloud": True}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "X-Community-Token": token},
                            method="POST",
                        )
                        with urlopen(ok_cimg, timeout=5) as r:
                            crep = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(crep["ok"])
                    self.assertEqual(crep["cloud_image"]["provider"], "huggingface")

                    # Benchmark dry-run route
                    with patch.object(hardware, "build_profile", return_value=fake_prof):
                        breq = Request(
                            base + "/api/tools/benchmark",
                            data=json.dumps({"mode": "all", "dry_run": True}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "X-Community-Token": token},
                            method="POST",
                        )
                        with urlopen(breq, timeout=5) as r:
                            brep = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(brep["ok"])
                    self.assertIn("Community Benchmark", brep["benchmark"]["markdown"])
                finally:
                    server.shutdown()
                    server.server_close()


if __name__ == "__main__":
    unittest.main()
