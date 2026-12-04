from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

from audit_release import audit
import community
import hardware
import modelpacks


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

    def test_http_error_formatter_extracts_comfyui_error_and_node_errors(self):
        payload = json.dumps({
            "error": {"message": "Prompt outputs failed validation", "details": "CheckpointLoaderSimple"},
            "node_errors": {
                "1": {
                    "class_type": "CheckpointLoaderSimple",
                    "errors": [{"message": "Value not in list", "details": "ckpt_name: 'missing.safetensors'"}],
                }
            },
        }).encode("utf-8")
        err = HTTPError("http://127.0.0.1:8188/prompt", 400, "Bad Request", {}, io.BytesIO(payload))
        msg = community._format_http_error("images", "/prompt", err)
        self.assertIn("HTTP 400", msg)
        self.assertIn("Prompt outputs failed validation", msg)
        self.assertIn("CheckpointLoaderSimple", msg)
        self.assertIn("Value not in list", msg)

    def test_http_error_formatter_handles_plain_text_body(self):
        err = HTTPError("http://127.0.0.1:8188/prompt", 500, "Server Error", {}, io.BytesIO(b"internal crash"))
        msg = community._format_http_error("images", "/prompt", err)
        self.assertIn("HTTP 500", msg)
        self.assertIn("internal crash", msg)

    def test_image_graph_is_deterministic_and_checks_inputs(self):
        first = community.image_graph("base.safetensors", "A paper boat", 42, 512)
        self.assertEqual(first, community.image_graph("base.safetensors", "A paper boat", 42, 512))
        self.assertEqual(first["5"]["inputs"]["seed"], 42)
        for checkpoint in ("../base.safetensors", r"folder\base.safetensors", "model.ckpt", "/abs.safetensors"):
            with self.assertRaises(ValueError):
                community.image_graph(checkpoint, "boat", 42, 512)

    def test_image_graph_validates_bounds_sampler_scheduler_and_prefix(self):
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "   ", 1, 512)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", -1, 512)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, width=513, height=512)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, steps=0)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, cfg=50.0)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, sampler="invalid_sampler")
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, scheduler="invalid_scheduler")
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, batch_size=99)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, denoise=0.0)
        with self.assertRaises(ValueError):
            community.image_graph("a.safetensors", "boat", 1, filename_prefix="../escape")

    def test_image_graph_supports_tiled_vae_custom_aspect_and_img2img(self):
        graph = community.image_graph(
            "sd15/base.safetensors", "A boat", 7, width=768, height=512,
            negative="blurry", steps=25, cfg=7.5, tiled_vae=True, tile_size=390,
            init_image="start.png", denoise=0.55,
        )
        self.assertEqual(graph["6"]["class_type"], "VAEDecodeTiled")
        self.assertEqual(graph["6"]["inputs"]["tile_size"], 384)
        self.assertEqual(graph["8"]["class_type"], "LoadImage")
        self.assertEqual(graph["9"]["class_type"], "ImageScale")
        self.assertEqual(graph["4"]["class_type"], "VAEEncode")
        self.assertEqual(graph["5"]["inputs"]["denoise"], 0.55)
        self.assertEqual(graph["3"]["inputs"]["text"], "blurry")

    def test_video_graph_has_audio_sigma_shift_and_autogrow_reference(self):
        graph = community.video_graph("A paper boat", 42, "boat.png")
        self.assertEqual(graph["13"]["inputs"]["audio"], ["12", 0])
        self.assertEqual(graph["5"]["inputs"]["ref_images.ref_image_0"], ["15", 0])
        self.assertIn("<Picture 1>", graph["5"]["inputs"]["prompt"])
        self.assertEqual(graph["16"]["class_type"], "MiniMaxH3SigmaShift")
        self.assertEqual(graph["6"]["inputs"]["model"], ["16", 0])
        self.assertEqual(graph["7"]["inputs"]["steps"], 2)
        with self.assertRaises(ValueError):
            community.video_graph("A boat", 42, "../boat.png")

    def test_video_graph_supports_native_unet_loader_tiled_vae_and_frame_alignment(self):
        graph = community.video_graph(
            "<Picture 1> Drifting boat", 9, "boat.png",
            loader="unet", unet_name="minimax_h3_ref2va.safetensors",
            clip_device="cpu", tiled_vae=True, length=30, width=330, height=200, steps=4,
        )
        self.assertEqual(graph["1"]["class_type"], "UNETLoader")
        self.assertEqual(graph["2"]["inputs"]["device"], "cpu")
        self.assertEqual(graph["11"]["class_type"], "VAEDecodeTiled")
        self.assertEqual(graph["5"]["inputs"]["length"], 39)  # 17*2 + 5
        self.assertEqual(graph["5"]["inputs"]["width"], 320)
        self.assertEqual(graph["5"]["inputs"]["height"], 192)
        self.assertEqual(graph["5"]["inputs"]["prompt"].count("<Picture 1>"), 1)

    def test_wan_ltxv_and_sequence_video_graphs(self):
        wan = community.wan_video_graph("A drifting paper boat", 11, length=30, width=645, height=385)
        self.assertEqual(wan["7"]["class_type"], "EmptyHunyuanLatentVideo")
        self.assertEqual(wan["7"]["inputs"]["length"], 33)  # aligned to 4k + 1
        self.assertEqual(wan["7"]["inputs"]["width"], 640)  # multiple of 16
        self.assertEqual(wan["9"]["class_type"], "VAEDecodeTiled")

        wan_gguf = community.wan_video_graph(
            "Boat moves", 12, reference="boat.png", loader="gguf", unet_name="wan2.1-i2v-Q4_K_M.gguf",
        )
        self.assertEqual(wan_gguf["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wan_gguf["7"]["class_type"], "WanImageToVideo")
        self.assertEqual(wan_gguf["7"]["inputs"]["start_image"], ["15", 0])

        ltxv = community.ltxv_video_graph("Waves at sunrise", 13, length=20, reference="wave.png")
        self.assertEqual(ltxv["6"]["class_type"], "LTXVImgToVideo")
        self.assertEqual(ltxv["6"]["inputs"]["length"], 25)  # aligned to 8k + 1

        ltxv_t2v = community.ltxv_video_graph("Waves at sunset", 14, length=10, tiled_vae=False)
        self.assertEqual(ltxv_t2v["6"]["class_type"], "EmptyLTXVLatentVideo")
        self.assertEqual(ltxv_t2v["12"]["class_type"], "VAEDecode")

        seq = community.stitch_frames_video_graph(["f1.png", "f2.png", "f3.png"], fps=8)
        self.assertEqual(seq["create_video"]["class_type"], "CreateVideo")
        self.assertEqual(seq["14"]["class_type"], "SaveVideo")
        with self.assertRaises(ValueError):
            community.stitch_frames_video_graph(["only_one.png"], fps=8)
        with self.assertRaises(ValueError):
            community.stitch_frames_video_graph(["f1.png", "f2.png"], fps=0)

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

    def test_reclaimable_torch_vram_and_offload_flags_unblock_continuous_runs(self):
        queue = {"queue_running": [], "queue_pending": []}
        stats_cached = {
            "system": {"argv": ["main.py"]},
            "devices": [{"type": "cuda", "vram_total": 8192 * 1024**2, "vram_free": 2000 * 1024**2, "torch_vram_free": 2400 * 1024**2}],
        }
        with patch.object(community, "read_json", side_effect=[queue, stats_cached, {"prompt_id": "job2"}]):
            self.assertEqual(community.submit({}, 4096), "job2")

        stats_lowvram = {
            "system": {"argv": ["main.py", "--lowvram"]},
            "devices": [{"type": "cuda", "vram_total": 4096 * 1024**2, "vram_free": 1200 * 1024**2}],
        }
        with patch.object(community, "read_json", side_effect=[queue, stats_lowvram, {"prompt_id": "job3"}]):
            self.assertEqual(community.submit({}, 4096), "job3")

    def test_continuous_chained_image_generation_increments_seed_saves_and_reuploads(self):
        submitted_graphs = []

        def fake_submit(graph, minimum_free_mib, allow_low_memory=False, **kwargs):
            submitted_graphs.append(graph)
            return f"job-{len(submitted_graphs)}"

        def fake_wait(prompt_id, **kwargs):
            return {
                "prompt_id": prompt_id,
                "status": "success",
                "success": True,
                "seconds": 1.2,
                "files": [{"node_id": "7", "kind": "images", "filename": f"{prompt_id}.png", "subfolder": "", "type": "output"}],
                "error": None,
                "raw_outputs": {},
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(community, "submit", side_effect=fake_submit),
            patch.object(community, "wait_for_job", side_effect=fake_wait),
            patch.object(community, "fetch_comfyui_file", return_value=b"\x89PNGfake"),
            patch.object(community, "upload_image_to_comfyui", side_effect=["uploaded_1.png", "uploaded_2.png"]) as uploader,
        ):
            save_dir = Path(tmp) / "out"
            out = community.generate_images(
                "v1-5.safetensors",
                ["scene one", "scene two", "scene three"],
                count=3,
                seed=100,
                seed_step=5,
                chain=True,
                denoise=0.5,
                save_dir=save_dir,
            )
            self.assertEqual(len(out), 3)
            self.assertEqual([g["5"]["inputs"]["seed"] for g in submitted_graphs], [100, 105, 110])
            self.assertNotIn("8", submitted_graphs[0])
            self.assertEqual(submitted_graphs[1]["8"]["inputs"]["image"], "uploaded_1.png")
            self.assertEqual(submitted_graphs[1]["5"]["inputs"]["denoise"], 0.5)
            self.assertEqual(submitted_graphs[2]["8"]["inputs"]["image"], "uploaded_2.png")
            self.assertEqual(uploader.call_count, 2)
            self.assertEqual(len(list(save_dir.glob("*.png"))), 3)

    def test_preflight_detects_missing_nodes_weights_and_wan_t2v_i2v_mismatch(self):
        graph = community.video_graph("A boat", 42)

        def fake_obj_info(service, path, **kwargs):
            if path.endswith("/UnetLoaderGGUF"):
                return {}
            if path.endswith("/CLIPLoader"):
                return {"CLIPLoader": {"input": {"required": {"clip_name": [["other_clip.safetensors"]]}}}}
            node_name = path.rsplit("/", 1)[-1]
            return {node_name: {"input": {"required": {}}}}

        with patch.object(community, "read_json", side_effect=fake_obj_info):
            pf = community.preflight_comfyui_graph(graph)
        self.assertFalse(pf["ok"])
        self.assertIn("UnetLoaderGGUF", pf["missing_nodes"])
        self.assertTrue(any(m["field"] == "clip_name" for m in pf["missing_models"]))

        wan_mismatch = community.wan_video_graph(
            "Boat", 1, reference="boat.png", unet_name="wan2.1_t2v_1.3B_fp16.safetensors",
        )
        with patch.object(community, "read_json", side_effect=lambda s, p, **kw: {p.rsplit("/", 1)[-1]: {"input": {}}}):
            pf2 = community.preflight_comfyui_graph(wan_mismatch)
        self.assertTrue(any("Wan I2V" in w for w in pf2["warnings"]))

    def test_wait_for_job_extracts_execution_error_and_media_outputs(self):
        error_history = {
            "job-err": {
                "status": {
                    "status_str": "error",
                    "messages": [
                        ["execution_start", {}],
                        ["execution_error", {"node_id": "1", "node_type": "UnetLoaderGGUF", "exception_type": "ValueError", "exception_message": "Unexpected architecture 'minimax'"}],
                    ],
                },
                "outputs": {},
            }
        }
        with patch.object(community, "read_json", return_value=error_history):
            res = community.wait_for_job("job-err", poll_interval=0.01)
        self.assertFalse(res["success"])
        self.assertIn("Unexpected architecture 'minimax'", res["error"])

        ok_history = {
            "job-ok": {
                "status": {"status_str": "success", "messages": []},
                "outputs": {"14": {"videos": [{"filename": "clip.mp4", "subfolder": "", "type": "output"}]}},
            }
        }
        with patch.object(community, "read_json", return_value=ok_history):
            res2 = community.wait_for_job("job-ok", poll_interval=0.01)
        self.assertTrue(res2["success"])
        self.assertEqual(res2["files"][0]["filename"], "clip.mp4")

    def test_upload_and_fetch_comfyui_media_validation_and_promote(self):
        with self.assertRaises(ValueError):
            community.fetch_comfyui_file("../secret.png")
        with self.assertRaises(ValueError):
            community.fetch_comfyui_file("a.png", folder_type="invalid")
        with self.assertRaises(ValueError):
            community.upload_image_to_comfyui(b"raw", filename="script.exe")

        class _Resp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self, n=-1):
                return b'{"name": "promoted_boat.png"}'

        class _Opener:
            def __init__(self):
                self.last_req = None
            def open(self, req, timeout=0):
                self.last_req = req
                return _Resp()

        opener = _Opener()
        with (
            patch.object(community, "fetch_comfyui_file", return_value=b"\x89PNGDATA"),
            patch.object(community, "build_opener", return_value=opener),
        ):
            name = community.promote_output_to_input("boat.png")
        self.assertEqual(name, "promoted_boat.png")
        self.assertIn(b"promoted_boat.png", opener.last_req.data)
        self.assertIn(b"\x89PNGDATA", opener.last_req.data)

    def test_resolve_checkpoint_auto_matches_gpu_tier(self):
        p_8gb = hardware.build_profile(
            gpus=[hardware.GPUDevice("RTX 3060 Ti", "nvidia", "cuda", 8192)],
            ram_mib=(16384, 8192),
        )
        p_16gb = hardware.build_profile(
            gpus=[hardware.GPUDevice("RTX 4090", "nvidia", "cuda", 24576)],
            ram_mib=(32768, 24000),
        )
        models = {"checkpoints": ["sd_xl_base_1.0.safetensors", "v1-5-pruned-emaonly-fp16.safetensors"]}
        with patch.object(community, "list_comfyui_models", return_value=models):
            self.assertEqual(community.resolve_checkpoint("auto", profile=p_8gb), "v1-5-pruned-emaonly-fp16.safetensors")
            self.assertEqual(community.resolve_checkpoint("auto", profile=p_16gb), "sd_xl_base_1.0.safetensors")
        with patch.object(community, "list_comfyui_models", return_value={"checkpoints": []}):
            with self.assertRaisesRegex(ValueError, "No .safetensors"):
                community.resolve_checkpoint("auto", profile=p_8gb)

    def test_interrupt_and_clear_queue_helpers(self):
        with patch.object(community, "request") as req:
            community.interrupt_comfyui()
            community.clear_comfyui_queue()
        self.assertEqual(req.call_args_list[0].args, ("images", "/interrupt", {}))
        self.assertEqual(req.call_args_list[1].args, ("images", "/queue", {"clear": True}))

    def test_stale_lock_reclaimed_and_active_lock_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = hashlib.sha256(community.endpoint("images").encode()).hexdigest()[:16]
            lock = Path(tmp) / f"ia-local-community-{key}.lock"
            lock.write_text("99999999", encoding="utf-8")
            with patch.object(community.tempfile, "TemporaryDirectory") as td:
                td.return_value.__enter__.return_value = str(Path(tmp) / "owner")
                td.return_value.__exit__.return_value = False
                with patch.object(community, "_pid_alive", return_value=True):
                    with self.assertRaisesRegex(ValueError, "active"):
                        with community.submission_lock():
                            pass
                with patch.object(community, "_pid_alive", return_value=False):
                    with community.submission_lock():
                        self.assertTrue(lock.exists())
                    self.assertFalse(lock.exists())

    def test_cli_version_and_video_experimental_gate(self):
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
            community.main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn(community.VERSION, buf.getvalue())

        err = io.StringIO()
        with redirect_stderr(err):
            rc = community.main(["video", "--backend", "wan", "--prompt", "waves"])
        self.assertEqual(rc, 1)
        self.assertIn("--allow-experimental", err.getvalue())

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
        packs = modelpacks.manifest()
        self.assertEqual(len(packs["minimax-h3-singularity-v2-q3"]["assets"]), 4)
        self.assertEqual(len(packs["wan21-t2v-1.3b"]["assets"]), 3)
        self.assertEqual(len(packs["ltxv-2b-distilled-fp8"]["assets"]), 2)
        for pack in packs.values():
            for row in pack["assets"]:
                self.assertTrue(modelpacks.Asset(*row).url.startswith("https://huggingface.co/"))

    def test_asset_supports_loras_and_rejects_traversal(self):
        lora = modelpacks.Asset("Org/Repo", "b" * 40, "style.safetensors", "loras", 10, "c" * 64)
        self.assertEqual(lora.category, "loras")
        with self.assertRaises(ValueError):
            modelpacks.Asset("Org/Repo", "b" * 40, "../bad.safetensors", "loras", 10, "c" * 64)
        with self.assertRaises(ValueError):
            modelpacks.Asset("Org/Repo", "not-a-sha", "ok.safetensors", "loras", 10, "c" * 64)

    @patch.object(modelpacks.shutil, "which", return_value=None)
    def test_byte_range_retries_incomplete_response_and_checks_offset(self, _which):
        def server(data, offset="0-4"):
            reply = io.BytesIO(data)
            reply.status = 206
            reply.headers = {"Content-Range": f"bytes {offset}/{self.asset.size}"}
            return reply

        with (
            patch.object(modelpacks.time, "sleep"),
            patch.object(modelpacks, "urlopen", side_effect=[server(b"mo"), server(b"model")]) as mocked,
        ):
            self.assertEqual(modelpacks.fetch_range(self.asset, 0, 4), b"model")
            self.assertEqual(mocked.call_args.args[0].get_header("Range"), "bytes=0-4")
        with patch.object(modelpacks, "urlopen", return_value=server(b"model", "1-5")):
            with self.assertRaisesRegex(ValueError, "unexpected byte range"):
                modelpacks.fetch_range(self.asset, 0, 4)

    def test_hf_token_bypasses_curl_and_sends_authorization_header(self):
        reply = io.BytesIO(b"model")
        reply.status = 206
        reply.headers = {"Content-Range": f"bytes 0-4/{self.asset.size}"}
        with (
            patch.dict(os.environ, {"HF_TOKEN": "token-value-test"}, clear=False),
            patch.object(modelpacks.shutil, "which", return_value="curl.exe"),
            patch.object(modelpacks.subprocess, "run") as curl_run,
            patch.object(modelpacks, "urlopen", return_value=reply) as url_mock,
        ):
            self.assertEqual(modelpacks.fetch_range(self.asset, 0, 4), b"model")
        curl_run.assert_not_called()
        req = url_mock.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer token-value-test")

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

    def test_resumable_download_skips_written_chunks_and_cleans_corrupt_parts(self):
        payload = b"ABCD" * 16  # 64 bytes across 2 chunks of 32 bytes
        asset = modelpacks.Asset(
            "Publisher/Example", "a" * 40, "data/resumable.gguf", "diffusion_models",
            len(payload), hashlib.sha256(payload).hexdigest(),
        )
        with tempfile.TemporaryDirectory() as root:
            target = asset.target(Path(root).resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            part, meta = modelpacks._resume_paths(target, asset)
            part.write_bytes(payload[:32])
            meta.write_text('{"sha256": "' + asset.sha256 + '", "size": 64}', encoding="utf-8")
            fetched_ranges = []

            def fake_fetch(a, start, end):
                fetched_ranges.append((start, end))
                return payload[start:end + 1]

            with (
                patch.object(modelpacks, "RANGE_BYTES", 32),
                patch.object(modelpacks, "RESUME_MIN_BYTES", 32),
                patch.object(modelpacks, "fetch_range", side_effect=fake_fetch),
            ):
                modelpacks.download(asset, target, resume=True)
            self.assertEqual(fetched_ranges, [(32, 63)])
            self.assertEqual(target.read_bytes(), payload)
            self.assertFalse(part.exists())
            self.assertFalse(meta.exists())

            # Corrupt part must be purged and raise integrity error
            target.unlink()
            part.write_bytes(b"Z" * 32)
            meta.write_text('{"sha256": "' + asset.sha256 + '", "size": 64}', encoding="utf-8")
            with (
                patch.object(modelpacks, "RANGE_BYTES", 32),
                patch.object(modelpacks, "RESUME_MIN_BYTES", 32),
                patch.object(modelpacks, "fetch_range", side_effect=fake_fetch),
            ):
                with self.assertRaisesRegex(ValueError, "integrity"):
                    modelpacks.download(asset, target, resume=True)
            self.assertFalse(target.exists())
            self.assertFalse(part.exists())
            self.assertFalse(meta.exists())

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
