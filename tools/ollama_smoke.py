"""Run a tiny local Ollama smoke in an independent temporary model store (NVIDIA/AMD/Apple/CPU)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, Request, build_opener

from measure import gpu

MODEL = "qwen2.5:0.5b"


def main(argv=None):
    import psutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running the isolated smoke without a discrete GPU.")
    parser.add_argument("--min-free-vram-mib", type=int, default=2048, help="Minimum free GPU memory headroom in MiB.")
    args = parser.parse_args(argv)
    executable = shutil.which("ollama")
    if not executable:
        raise RuntimeError("Install the upstream Ollama CLI before this optional smoke.")
    adapters = gpu() or {}
    if psutil.virtual_memory().available < 3 * 1024**3:
        raise RuntimeError("Smoke requires at least 3 GiB free system RAM.")
    if not adapters and not args.allow_cpu:
        raise RuntimeError("No supported GPU telemetry adapter detected. Re-run with --allow-cpu for CPU smoke.")
    if adapters:
        adapter = next(iter(adapters.values()))
        if adapter["total_mib"] - adapter["used_mib"] < args.min_free_vram_mib and not args.allow_cpu:
            raise RuntimeError("Insufficient GPU memory headroom.")
        if adapter.get("vendor", "nvidia") == "nvidia" and shutil.which("nvidia-smi"):
            activity = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True,
            )
            if int(activity.splitlines()[0].strip()) > 15:
                raise RuntimeError("The GPU is active. Retry when it is idle.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host = f"127.0.0.1:{sock.getsockname()[1]}"

    with tempfile.TemporaryDirectory(prefix="community-ollama-") as directory:
        if shutil.disk_usage(directory).free < 2 * 1024**3:
            raise RuntimeError("Need at least 2 GiB free for the isolated smoke.")
        env = os.environ | {
            "OLLAMA_HOST": host, "OLLAMA_MODELS": str(Path(directory) / "models"),
            "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
        }
        opener = build_opener(ProxyHandler({}))

        def api(path, body=None, timeout=10):
            data = None if body is None else json.dumps(body).encode()
            request = Request(f"http://{host}{path}", data, {"Content-Type": "application/json"})
            with opener.open(request, timeout=timeout) as response:
                return json.load(response)

        with (Path(directory) / "serve.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen([executable, "serve"], env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                for _ in range(40):
                    if server.poll() is not None:
                        raise RuntimeError("Isolated Ollama did not start.")
                    try:
                        version = api("/api/version")["version"]
                        break
                    except OSError:
                        time.sleep(0.5)
                else:
                    raise RuntimeError("Isolated Ollama did not become ready.")
                api("/api/pull", {"model": MODEL, "stream": False}, timeout=400)
                result = api("/api/generate", {
                    "model": MODEL, "stream": False, "keep_alive": "15s",
                    "prompt": "Write one short sentence about a red boat.",
                    "options": {"num_ctx": 1024, "num_predict": 32, "seed": 42, "temperature": 0},
                }, timeout=120)
                loaded = api("/api/ps")["models"]
                model = next(item for item in loaded if item["name"] == MODEL)
                vram_ok = args.allow_cpu or model["size_vram"] > 0
                success = result.get("done") and bool(result.get("response", "").strip()) and vram_ok
                print(json.dumps({
                    "success": success, "version": version, "model": MODEL,
                    "model_digest": model["digest"], "size_bytes": model["size"],
                    "size_vram_bytes": model["size_vram"], "eval_count": result.get("eval_count"),
                    "total_duration_ns": result.get("total_duration"), "load_duration_ns": result.get("load_duration"),
                }))
                return 0 if success else 1
            finally:
                if server.poll() is None:
                    try:
                        api("/api/generate", {"model": MODEL, "keep_alive": 0, "stream": False}, timeout=10)
                    except (OSError, ValueError):
                        pass
                    try:
                        runners = psutil.Process(server.pid).children(recursive=True)
                    except psutil.NoSuchProcess:
                        runners = []
                    server.terminate()
                    server.wait(timeout=15)
                    for runner in runners:
                        try:
                            runner.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    psutil.wait_procs(runners, timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
