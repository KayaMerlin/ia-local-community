"""Explicit install of revision-pinned, checksummed assets outside this checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RESERVE = 2 * 1024**3
RANGE_BYTES = 32 * 1024**2
RANGE_WORKERS = 4


@dataclass(frozen=True)
class Asset:
    repo: str
    revision: str
    remote: str
    category: str
    size: int
    sha256: str

    def __post_init__(self):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo, re.ASCII):
            raise ValueError("Invalid source repository.")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Unpinned source revision.")
        if not re.fullmatch(r"(?:[\w.-]+/)*[\w.-]+\.(?:safetensors|gguf)", self.remote, re.ASCII) or any(
            part in {".", ".."} for part in self.remote.split("/")
        ):
            raise ValueError("Invalid weight path.")
        if self.category not in {"checkpoints", "diffusion_models", "text_encoders", "vae"}:
            raise ValueError("Unknown model directory.")
        if type(self.size) is not int or self.size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Invalid integrity metadata.")

    def target(self, destination):
        target = destination / self.category / PurePosixPath(self.remote).name
        if not target.resolve().is_relative_to(destination):
            raise ValueError("Model path escapes the selected store.")
        return target

    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{quote(self.remote)}"


def manifest():
    content = json.loads((ROOT / "modelpacks.json").read_text(encoding="utf-8"))
    if content["schema_version"] != 1:
        raise ValueError("Unsupported model manifest.")
    return content["packs"]


def existing(asset, path):
    if not path.exists():
        return False
    if not path.is_file() or path.stat().st_size != asset.size:
        raise ValueError(f"Existing file has an unexpected size: {path.name}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != asset.sha256:
            raise ValueError(f"Existing file failed checksum: {path.name}")
    return True


def fetch_range(asset, start, end):
    expected = f"bytes {start}-{end}/{asset.size}"
    length = end - start + 1
    request = Request(asset.url + "?download=true", headers={"Range": f"bytes={start}-{end}"})
    curl = shutil.which("curl.exe" if sys.platform == "win32" else "curl")
    for attempt in range(3):
        try:
            if curl:
                with tempfile.TemporaryDirectory(prefix="community-model-block-") as scratch:
                    part = Path(scratch) / "block"
                    reply = subprocess.run([
                        curl, "--fail", "--silent", "--show-error", "--location",
                        "--connect-timeout", "15", "--max-time", "45",
                        "--max-filesize", str(length), "--range", f"{start}-{end}",
                        "--write-out", "%{response_code} %header{content-range}",
                        "--output", str(part), request.full_url,
                    ], capture_output=True, text=True)
                    if reply.returncode:
                        raise OSError(f"Model transfer failed (curl {reply.returncode}).")
                    if reply.stdout != f"206 {expected}" or part.stat().st_size != length:
                        raise ValueError("Model host returned an unexpected byte range.")
                    return part.read_bytes()
            with urlopen(request, timeout=45) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Model host returned an unexpected byte range.")
                data = response.read(length + 1)
            if len(data) != length:
                raise OSError("Incomplete model byte range.")
            return data
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise


def download_blocks(asset):
    if asset.size < 128 * 1024**2:
        with urlopen(asset.url, timeout=60) as response:
            while data := response.read(1024 * 1024):
                yield data
        return
    with ThreadPoolExecutor(max_workers=RANGE_WORKERS) as executor:
        for batch in range(0, asset.size, RANGE_BYTES * RANGE_WORKERS):
            futures = [
                executor.submit(fetch_range, asset, start, min(start + RANGE_BYTES, asset.size) - 1)
                for start in range(batch, min(batch + RANGE_BYTES * RANGE_WORKERS, asset.size), RANGE_BYTES)
            ]
            for future in futures:
                yield future.result()


def download(asset, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    with tempfile.TemporaryDirectory(prefix=".incoming-", dir=target.parent) as scratch:
        staged = Path(scratch) / "asset.part"
        with staged.open("wb") as out:
            for block in download_blocks(asset):
                total += len(block)
                if total > asset.size:
                    raise ValueError(f"Unexpected download size: {target.name}")
                digest.update(block)
                out.write(block)
        if total != asset.size or digest.hexdigest() != asset.sha256:
            raise ValueError(f"Downloaded file failed integrity verification: {target.name}")
        staged.rename(target) if sys.platform == "win32" else publish_posix(staged, target)


def publish_posix(staged, target):
    import os
    os.link(staged, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    packs = manifest()
    parser.add_argument("action", choices=["list", "plan", "install", "verify"])
    parser.add_argument("pack", nargs="?", choices=packs)
    parser.add_argument("--store", type=Path, help="Existing external ComfyUI models directory")
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--allow-experimental", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "list":
        for name, pack in packs.items():
            print(f"{name}: {sum(row[4] for row in pack['assets']) / 1024**3:.2f} GiB")
        return 0
    if not args.pack:
        parser.error("provide a pack name")
    pack = packs[args.pack]
    assets = [Asset(*row) for row in pack["assets"]]
    print(pack["license_url"])
    print(f"Recommended: {pack['recommended_vram_mib']} MiB VRAM, {pack['recommended_ram_mib']} MiB RAM")
    print("Requires: " + ", ".join(pack["components"]))
    print(f"Full pack: {sum(asset.size for asset in assets) / 1024**3:.2f} GiB")
    if args.action == "plan" and args.store is None:
        return 0
    if args.store is None:
        parser.error("provide an existing external --store")
    store = args.store.resolve()
    if not store.is_dir() or store.is_relative_to(ROOT):
        parser.error("--store must be an existing directory outside this checkout")
    try:
        targets = [(asset, asset.target(store)) for asset in assets]
        if len({path for _, path in targets}) != len(targets):
            raise ValueError("Duplicate model paths in manifest.")
        pending = [(asset, path) for asset, path in targets if not existing(asset, path)]
        if args.action == "verify":
            if pending:
                raise ValueError("Missing: " + ", ".join(path.name for _, path in pending))
            print("All weights verified.")
            return 0
        needed = sum(asset.size for asset, _ in pending)
        free = shutil.disk_usage(store).free
        print(f"Free: {free / 1024**3:.2f} GiB. Pending: {needed / 1024**3:.2f} GiB.")
        if needed and free < needed + RESERVE:
            raise ValueError("Insufficient disk space including 2 GiB reserve.")
        if args.action == "install" and pending:
            if not args.accept_license or (pack["experimental"] and not args.allow_experimental):
                raise ValueError("Review the license and pass the required explicit flags.")
            for asset, target in pending:
                if shutil.disk_usage(target.parent if target.parent.exists() else store).free < asset.size + RESERVE:
                    raise ValueError("Insufficient free space on model volume.")
                print(f"Downloading {target.name}", flush=True)
                download(asset, target)
                print(f"Verified {target.name}", flush=True)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
