"""Official API clients for Hugging Face Hub (REST v2) and local Ollama Registry."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen

import config_store
import hardware
import modelpacks

HF_API_BASE = "https://huggingface.co/api"
REPO_ID_RE = re.compile(r"[\w.-]+/[\w.-]+\Z", re.ASCII)
OLLAMA_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*\Z")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class HFRepoSummary:
    repo_id: str
    downloads: int
    likes: int
    pipeline_tag: str
    license: str
    gated: bool
    tags: list[str]
    url: str


@dataclass(frozen=True)
class HFWeightFile:
    repo_id: str
    revision: str
    rfilename: str
    size: int
    sha256: str | None
    category: str
    ollama_pull_hint: str | None = None

    @property
    def size_gib(self) -> float:
        return round(self.size / 1024**3, 3)

    def to_asset(self, category: str | None = None) -> modelpacks.Asset:
        if not self.sha256:
            raise ValueError(
                f"File {self.rfilename} has no LFS SHA-256 digest in Hugging Face metadata; cannot verify integrity."
            )
        return modelpacks.Asset(
            repo=self.repo_id,
            revision=self.revision,
            remote=self.rfilename,
            category=category or self.category,
            size=self.size,
            sha256=self.sha256,
        )


OLLAMA_CATALOG: list[dict[str, Any]] = [
    {
        "tag": "qwen2.5:0.5b",
        "size_gib": 0.4,
        "min_vram_mib": 1024,
        "roles": ["chat", "smoke"],
        "license": "Apache-2.0",
        "note_pt": "Ultra-leve para CPU, notebooks básicos e teste rápido.",
        "note_en": "Ultra-light for CPU, entry laptops, and quick smoke tests.",
    },
    {
        "tag": "qwen3:1.7b",
        "size_gib": 1.4,
        "min_vram_mib": 2500,
        "roles": ["coding", "chat", "tools"],
        "license": "Apache-2.0",
        "note_pt": "Validado com OpenCode; ótimo para CPU e GPUs de 4 GB.",
        "note_en": "Validated with OpenCode; great for CPU and 4 GB GPUs.",
    },
    {
        "tag": "llama3.2:3b",
        "size_gib": 2.0,
        "min_vram_mib": 3200,
        "roles": ["chat", "general"],
        "license": "Llama 3.2 Community",
        "note_pt": "Rápido para chat diário em GPUs de 4–6 GB.",
        "note_en": "Fast daily assistant for 4–6 GB GPUs.",
    },
    {
        "tag": "qwen2.5-coder:3b",
        "size_gib": 1.9,
        "min_vram_mib": 3200,
        "roles": ["coding"],
        "license": "Apache-2.0",
        "note_pt": "Focado em programação para GPUs de 4–6 GB.",
        "note_en": "Coding-focused model for 4–6 GB GPUs.",
    },
    {
        "tag": "qwen3:4b",
        "size_gib": 2.6,
        "min_vram_mib": 4096,
        "roles": ["coding", "chat", "reasoning"],
        "license": "Apache-2.0",
        "note_pt": "Excelente equilíbrio para GPUs de 6 GB e 8 GB.",
        "note_en": "Strong balance for 6 GB and 8 GB GPUs.",
    },
    {
        "tag": "qwen2.5-coder:7b",
        "size_gib": 4.7,
        "min_vram_mib": 6144,
        "roles": ["coding", "tools"],
        "license": "Apache-2.0",
        "note_pt": "Forte em código para GPUs de 8 GB (RTX 3060 Ti / 4060 / RX 7600).",
        "note_en": "Strong coding model for 8 GB GPUs.",
    },
    {
        "tag": "qwen3:8b",
        "size_gib": 5.2,
        "min_vram_mib": 7000,
        "roles": ["coding", "chat", "reasoning", "tools"],
        "license": "Apache-2.0",
        "note_pt": "Uso geral e código de alta qualidade em 8–12 GB VRAM.",
        "note_en": "High-quality general and coding model for 8–12 GB VRAM.",
    },
    {
        "tag": "qwen2.5-coder:14b",
        "size_gib": 9.0,
        "min_vram_mib": 11500,
        "roles": ["coding", "tools"],
        "license": "Apache-2.0",
        "note_pt": "Alto desempenho em código para GPUs de 12–16 GB VRAM.",
        "note_en": "High-performance coding model for 12–16 GB GPUs.",
    },
    {
        "tag": "qwen3:14b",
        "size_gib": 9.3,
        "min_vram_mib": 12000,
        "roles": ["coding", "chat", "reasoning", "tools"],
        "license": "Apache-2.0",
        "note_pt": "Raciocínio e programação avançada em 12–16+ GB VRAM.",
        "note_en": "Advanced reasoning and coding for 12–16+ GB VRAM.",
    },
    {
        "tag": "qwen2.5-coder:32b",
        "size_gib": 19.8,
        "min_vram_mib": 22000,
        "roles": ["coding", "tools"],
        "license": "Apache-2.0",
        "note_pt": "Nível estação de trabalho para 24+ GB VRAM ou Apple Silicon 32+ GB.",
        "note_en": "Workstation tier for 24+ GB VRAM or 32+ GB Apple Silicon.",
    },
]


def ollama_endpoint() -> str:
    raw = os.environ.get("IA_OLLAMA_URL", "").strip()
    url = (raw or str(config_store.get_setting("ollama_url", default="http://127.0.0.1:11434"))).rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("IA_OLLAMA_URL: expected a loopback HTTP URL with no path or credentials.")
    _ = parsed.port
    return url


def _ollama_request(path: str, payload: dict[str, Any] | None = None, method: str | None = None, timeout: int = 15) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(
        ollama_endpoint() + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method or ("POST" if data is not None else "GET"),
    )
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(req, timeout=timeout) as response:
            return response.read(2_000_000)
    except HTTPError as exc:
        body = exc.read(16_384).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Ollama API HTTP {exc.code}: {body or exc.reason}") from exc


def ollama_list() -> list[dict[str, Any]]:
    raw = json.loads(_ollama_request("/api/tags"))
    return list(raw.get("models", []))


def ollama_running() -> list[dict[str, Any]]:
    raw = json.loads(_ollama_request("/api/ps"))
    return list(raw.get("models", []))


def ollama_show(model: str) -> dict[str, Any]:
    if not OLLAMA_TAG_RE.fullmatch(model):
        raise ValueError("Invalid Ollama model tag.")
    return json.loads(_ollama_request("/api/show", {"model": model}))


def ollama_delete(model: str) -> None:
    if not OLLAMA_TAG_RE.fullmatch(model):
        raise ValueError("Invalid Ollama model tag.")
    _ollama_request("/api/delete", {"model": model}, method="DELETE")


def ollama_pull(
    model: str,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    timeout: int = 3600,
) -> dict[str, Any]:
    """Pull an Ollama registry tag or Hugging Face GGUF (hf.co/user/repo:quant) with streaming progress."""
    if not OLLAMA_TAG_RE.fullmatch(model):
        raise ValueError("Invalid Ollama model tag. Examples: qwen3:4b or hf.co/owner/repo:Q4_K_M")
    req = Request(
        ollama_endpoint() + "/api/pull",
        data=json.dumps({"model": model, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_event: dict[str, Any] = {"status": "starting"}
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(req, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise ValueError(f"Ollama pull failed: {event['error']}")
                last_event = event
                if progress_cb:
                    progress_cb(event)
    except HTTPError as exc:
        body = exc.read(16_384).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Ollama pull HTTP {exc.code}: {body or exc.reason}") from exc
    if last_event.get("status") != "success":
        raise ValueError(f"Ollama pull did not finish cleanly: {last_event}")
    return last_event


def catalog_for_hardware(profile: hardware.HardwareProfile | None = None) -> list[dict[str, Any]]:
    prof = profile or hardware.build_profile()
    vram = prof.primary_gpu.vram_total_mib if prof.primary_gpu else 0
    ram = prof.ram_total_mib
    annotated = []
    for entry in OLLAMA_CATALOG:
        need = entry["min_vram_mib"]
        if vram >= need * 1.15:
            fit = "fits_gpu"
        elif vram >= need * 0.85:
            fit = "tight_gpu"
        elif ram >= need * 1.5:
            fit = "cpu_or_offload"
        else:
            fit = "heavy"
        annotated.append({**entry, "fit": fit})
    return annotated


def _hf_get_json(path_and_query: str, timeout: int = 20) -> Any:
    url = HF_API_BASE + path_and_query
    req = Request(url, headers=modelpacks.hf_auth_headers())
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read(4_000_000)
        return json.loads(raw.decode("utf-8"))
    except HTTPError as exc:
        body = exc.read(4096).decode("utf-8", errors="replace").strip()
        hint = " Set HF_TOKEN if this repository is gated or rate-limited." if exc.code in {401, 403, 429} else ""
        raise ValueError(f"Hugging Face API HTTP {exc.code}: {body or exc.reason}.{hint}") from exc


def check_disk_space(target_dir: Path | str | None, needed_bytes: int = 0) -> dict[str, Any]:
    """Inspect free disk space on the target store before large model downloads."""
    raw = str(target_dir or "").strip()
    candidate = Path(raw).expanduser() if raw else Path.cwd()
    probe = candidate
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    reserve = modelpacks.RESERVE
    required_total = max(0, int(needed_bytes)) + reserve
    return {
        "path": str(candidate),
        "probe_path": str(probe),
        "total_bytes": usage.total,
        "free_bytes": usage.free,
        "total_gib": round(usage.total / 1024**3, 2),
        "free_gib": round(usage.free / 1024**3, 2),
        "needed_bytes": max(0, int(needed_bytes)),
        "needed_gib": round(max(0, int(needed_bytes)) / 1024**3, 2),
        "reserve_gib": round(reserve / 1024**3, 2),
        "fits_disk": usage.free >= required_total,
    }


def infer_comfyui_category(rfilename: str, tags: list[str] | None = None) -> str:
    lowered = rfilename.casefold()
    name = PurePosixPath(lowered).name
    tag_set = {t.casefold() for t in (tags or [])}
    if "/controlnet/" in f"/{lowered}" or "controlnet" in name or name.startswith("control_") or "controlnet" in tag_set:
        return "controlnet"
    if "/upscale" in f"/{lowered}" or any(k in name for k in ("upscale", "esrgan", "ultrasharp", "swinir", "4x-")):
        return "upscale_models"
    if "/vae/" in f"/{lowered}" or "vae" in name:
        return "vae"
    if "/lora" in f"/{lowered}" or "lora" in name or "lora" in tag_set:
        return "loras"
    if any(k in lowered for k in ("text_encoder", "clip", "t5xxl", "umt5", "qwen3vl", "gemma")):
        return "text_encoders"
    if "/diffusion_models/" in f"/{lowered}" or "/unet/" in f"/{lowered}" or lowered.endswith(".gguf"):
        return "diffusion_models"
    return "checkpoints"


def _infer_ollama_quant(rfilename: str) -> str | None:
    match = re.search(r"((?:I?Q[1-8]_[A-Z0-9_]+)|(?:F16|BF16|Q8_0))\.gguf\Z", rfilename, re.IGNORECASE)
    return match.group(1).upper() if match else None


def search_hf_models(
    query: str,
    *,
    kind: str = "all",
    limit: int = 12,
) -> list[HFRepoSummary]:
    """Search Hugging Face Hub REST API v2 for GGUF, image, video, or general models."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Provide a search query.")
    limit = max(1, min(int(limit), 30))
    params: dict[str, Any] = {
        "search": cleaned,
        "sort": "downloads",
        "direction": "-1",
        "limit": str(limit),
    }
    if kind == "gguf":
        params["filter"] = "gguf"
    elif kind == "image":
        params["pipeline_tag"] = "text-to-image"
    elif kind == "video":
        params["pipeline_tag"] = "text-to-video"

    rows = _hf_get_json("/models?" + urlencode(params))
    results: list[HFRepoSummary] = []
    for row in rows:
        repo_id = row.get("id") or row.get("modelId") or ""
        if not REPO_ID_RE.fullmatch(repo_id):
            continue
        tags = list(row.get("tags") or [])
        lic = ""
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("license:"):
                lic = tag.split(":", 1)[1]
                break
        results.append(
            HFRepoSummary(
                repo_id=repo_id,
                downloads=int(row.get("downloads") or 0),
                likes=int(row.get("likes") or 0),
                pipeline_tag=str(row.get("pipeline_tag") or ""),
                license=lic or "see repo card",
                gated=bool(row.get("gated")),
                tags=tags[:10],
                url=f"https://huggingface.co/{repo_id}",
            )
        )
    return results


def inspect_hf_repo(repo_id: str, revision: str | None = None) -> dict[str, Any]:
    """Fetch pinned commit SHA, license, and checksummed weight files via Hugging Face Hub API."""
    if not REPO_ID_RE.fullmatch(repo_id):
        raise ValueError("Repository must be in 'owner/name' format.")
    rev_path = f"/revision/{quote(revision, safe='')}" if revision else ""
    data = _hf_get_json(f"/models/{repo_id}{rev_path}?blobs=true")
    sha = str(data.get("sha") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Hugging Face API did not return a 40-character commit revision.")
    tags = list(data.get("tags") or [])
    card = data.get("cardData") or {}
    lic = str(card.get("license") or "")
    if not lic:
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("license:"):
                lic = tag.split(":", 1)[1]
                break
    files: list[HFWeightFile] = []
    for sibling in data.get("siblings") or []:
        rfilename = str(sibling.get("rfilename") or "")
        if not rfilename.endswith((".safetensors", ".gguf")):
            continue
        lfs = sibling.get("lfs") or {}
        size = int(lfs.get("size") or sibling.get("size") or 0)
        digest = lfs.get("sha256")
        if size <= 0:
            continue
        category = infer_comfyui_category(rfilename, tags)
        pull_hint = None
        if rfilename.endswith(".gguf"):
            quant = _infer_ollama_quant(rfilename)
            pull_hint = f"hf.co/{repo_id}:{quant}" if quant else f"hf.co/{repo_id}"
        files.append(
            HFWeightFile(
                repo_id=repo_id,
                revision=sha,
                rfilename=rfilename,
                size=size,
                sha256=digest if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) else None,
                category=category,
                ollama_pull_hint=pull_hint,
            )
        )
    files.sort(key=lambda item: item.size)
    return {
        "repo_id": repo_id,
        "revision": sha,
        "license": lic or "see repository license",
        "license_url": f"https://huggingface.co/{repo_id}",
        "gated": bool(data.get("gated")),
        "pipeline_tag": str(data.get("pipeline_tag") or ""),
        "files": [asdict(item) | {"size_gib": item.size_gib} for item in files],
    }


def download_hf_file(
    repo_id: str,
    remote_path: str,
    store: Path,
    *,
    category: str | None = None,
    revision: str | None = None,
    accept_license: bool = False,
    resume: bool = True,
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> Path:
    """Resolve exact revision + SHA-256 via Hugging Face API and download with full verification."""
    if not accept_license:
        raise ValueError("Review the repository license and pass --accept-license before downloading.")
    resolved_store = store.resolve()
    if not resolved_store.is_dir() or resolved_store.is_relative_to(modelpacks.ROOT):
        raise ValueError("--store must be an existing directory outside this checkout.")
    info = inspect_hf_repo(repo_id, revision=revision)
    matched = next((f for f in info["files"] if f["rfilename"] == remote_path), None)
    if matched is None:
        raise ValueError(f"Weight file '{remote_path}' was not found in {repo_id}.")
    weight = HFWeightFile(
        repo_id=matched["repo_id"],
        revision=matched["revision"],
        rfilename=matched["rfilename"],
        size=matched["size"],
        sha256=matched["sha256"],
        category=matched["category"],
        ollama_pull_hint=matched["ollama_pull_hint"],
    )
    asset = weight.to_asset(category=category)
    target = asset.target(resolved_store)
    if modelpacks.existing(asset, target):
        return target
    free = shutil.disk_usage(resolved_store).free
    if free < asset.size + modelpacks.RESERVE:
        raise ValueError("Insufficient disk space including 2 GiB reserve.")
    modelpacks.download(asset, target, progress_cb=progress_cb, resume=resume)
    return target


def _ollama_cli_progress(event: dict[str, Any]) -> None:
    status = str(event.get("status") or "")
    total = int(event.get("total") or 0)
    completed = int(event.get("completed") or 0)
    if total > 0:
        pct = min(100.0, (completed / total) * 100.0)
        end = "\n" if completed >= total else "\r"
        print(f"  {status}: {pct:5.1f}% ({completed / 1024**3:.2f}/{total / 1024**3:.2f} GiB)", end=end, flush=True)
    else:
        print(f"  {status}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search and download local AI models via Hugging Face Hub API and Ollama API.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search-hf", help="Search models on Hugging Face Hub REST API.")
    p_search.add_argument("query", help="Search keywords, e.g. 'wan 2.1' or 'qwen3 gguf'.")
    p_search.add_argument("--kind", choices=["all", "gguf", "image", "video"], default="all")
    p_search.add_argument("--limit", type=int, default=10)
    p_search.add_argument("--json", action="store_true")

    p_inspect = sub.add_parser("inspect-hf", help="List verifiable .safetensors / .gguf files in a Hugging Face repo.")
    p_inspect.add_argument("repo", help="owner/repo")
    p_inspect.add_argument("--revision", help="Optional commit SHA or branch.")
    p_inspect.add_argument("--json", action="store_true")

    p_dl = sub.add_parser("download-hf", help="Download a checksum-verified weight from Hugging Face Hub.")
    p_dl.add_argument("repo", help="owner/repo")
    p_dl.add_argument("file", help="Relative weight path from inspect-hf.")
    p_dl.add_argument("--store", type=Path, required=True, help="Existing external ComfyUI models directory.")
    p_dl.add_argument("--category", choices=sorted(modelpacks.ALLOWED_CATEGORIES))
    p_dl.add_argument("--revision")
    p_dl.add_argument("--accept-license", action="store_true")

    p_cat = sub.add_parser("ollama-catalog", help="Show recommended Ollama models matched to your GPU/RAM.")
    p_cat.add_argument("--json", action="store_true")

    p_olist = sub.add_parser("ollama-list", help="List locally installed Ollama models via /api/tags.")
    p_olist.add_argument("--json", action="store_true")

    p_opull = sub.add_parser("ollama-pull", help="Download a model via Ollama /api/pull (supports hf.co/owner/repo:quant).")
    p_opull.add_argument("model", help="Ollama tag (e.g. qwen3:4b) or hf.co/owner/repo:Q4_K_M")

    p_odel = sub.add_parser("ollama-delete", help="Remove a locally installed Ollama model via /api/delete.")
    p_odel.add_argument("model")

    args = parser.parse_args(argv)
    try:
        if args.command == "search-hf":
            items = search_hf_models(args.query, kind=args.kind, limit=args.limit)
            if args.json:
                print(json.dumps([asdict(i) for i in items], indent=2, ensure_ascii=False))
            else:
                for i in items:
                    gated = " [gated]" if i.gated else ""
                    print(f"{i.repo_id} | dl={i.downloads:,} | likes={i.likes} | lic={i.license}{gated}")
        elif args.command == "inspect-hf":
            info = inspect_hf_repo(args.repo, revision=args.revision)
            if args.json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                print(f"Repo: {info['repo_id']} @ {info['revision']}")
                print(f"License: {info['license']} ({info['license_url']})")
                for f in info["files"]:
                    sha_ok = "sha256:OK" if f["sha256"] else "no-lfs-sha256"
                    hint = f" | Ollama: {f['ollama_pull_hint']}" if f["ollama_pull_hint"] else ""
                    print(f"  [{f['category']}] {f['rfilename']} ({f['size_gib']:.2f} GiB, {sha_ok}){hint}")
        elif args.command == "download-hf":
            target = download_hf_file(
                args.repo,
                args.file,
                args.store,
                category=args.category,
                revision=args.revision,
                accept_license=args.accept_license,
                progress_cb=modelpacks._cli_progress(PurePosixPath(args.file).name),
            )
            print(f"Verified and saved: {target}")
        elif args.command == "ollama-catalog":
            catalog = catalog_for_hardware()
            if args.json:
                print(json.dumps(catalog, indent=2, ensure_ascii=False))
            else:
                for row in catalog:
                    print(f"[{row['fit']:14}] {row['tag']:20} {row['size_gib']:4.1f} GiB | {row['note_pt']}")
        elif args.command == "ollama-list":
            models = ollama_list()
            if args.json:
                print(json.dumps(models, indent=2, ensure_ascii=False))
            else:
                if not models:
                    print("No Ollama models installed locally.")
                for m in models:
                    size_gib = int(m.get("size") or 0) / 1024**3
                    print(f"{m.get('name')} ({size_gib:.2f} GiB)")
        elif args.command == "ollama-pull":
            print(f"Pulling {args.model} via local Ollama API...")
            ollama_pull(args.model, progress_cb=_ollama_cli_progress)
            print(f"Ready: {args.model}")
        elif args.command == "ollama-delete":
            ollama_delete(args.model)
            print(f"Removed: {args.model}")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
