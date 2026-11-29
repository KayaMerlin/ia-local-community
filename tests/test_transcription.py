import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "apps" / "faster-whisper" / "transcribe.py"


def module():
    spec = importlib.util.spec_from_file_location("community_transcribe", PATH)
    app = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=object)}), patch.dict("os.environ"):
        spec.loader.exec_module(app)
    return app


class TranscriptionFallback(unittest.TestCase):
    def test_cuda_iteration_failure_restarts_only_in_auto_mode(self):
        app = module()

        def broken_segments():
            raise RuntimeError("CUDA runtime unavailable")
            yield

        cuda = SimpleNamespace(transcribe=lambda *args, **kwargs: (broken_segments(), "cuda info"))
        cpu = SimpleNamespace(transcribe=lambda *args, **kwargs: (iter(["segment"]), "cpu info"))
        args = argparse.Namespace(model="tiny.en", language="en", device="auto")
        with patch.object(app, "load_model", side_effect=[(cuda, "cuda"), (cpu, "cpu")]) as loader:
            self.assertEqual(app.transcribe_source(args, Path("fixture.wav")), (["segment"], "cpu info", "cpu"))
            self.assertEqual([call.args[1] for call in loader.call_args_list], ["auto", "cpu"])
        args.device = "cuda"
        with patch.object(app, "load_model", return_value=(cuda, "cuda")) as loader:
            with self.assertRaisesRegex(RuntimeError, "CUDA runtime"):
                app.transcribe_source(args, Path("fixture.wav"))
            loader.assert_called_once()
