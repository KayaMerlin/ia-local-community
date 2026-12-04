"""Persistent local SQLite generation history and zero-dependency offline document Q&A (RAG)."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import csv
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from typing import Any

import config_store
import llm_client

ROOT = Path(__file__).resolve().parent
SUPPORTED_DOC_EXTS = {".txt", ".md", ".csv", ".json", ".py", ".pdf"}
TOKEN_RE = re.compile(r"[a-zA-Z0-9À-ÿ]{2,}")


def default_history_db() -> Path:
    configured = str(config_store.get_setting("history_db", env_var="IA_HISTORY_DB", default="") or "").strip()
    if configured:
        path = Path(configured).expanduser().resolve()
        if path.is_relative_to(ROOT):
            raise ValueError("IA_HISTORY_DB must point outside the repository checkout.")
        return path
    return Path(tempfile.gettempdir()) / "ia-local-community-history.sqlite3"


class HistoryStore:
    """Thread-safe local SQLite store for image, video, and prompt history (kept outside repo)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.path = (db_path or default_history_db()).resolve()
        if self.path.is_relative_to(ROOT):
            raise ValueError("History database must live outside the repository checkout.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generations (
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
            conn.execute("CREATE INDEX IF NOT EXISTS idx_generations_kind_time ON generations(kind, created_at DESC)")
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(generations)").fetchall()}
            if "favorite" not in cols:
                conn.execute("ALTER TABLE generations ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
            if "tags" not in cols:
                conn.execute("ALTER TABLE generations ADD COLUMN tags TEXT NOT NULL DEFAULT ''")
            if "notes" not in cols:
                conn.execute("ALTER TABLE generations ADD COLUMN notes TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cloud_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    task TEXT NOT NULL DEFAULT 'chat',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_usd REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cloud_usage_time ON cloud_usage(created_at DESC)")

    def record_cloud_usage(
        self,
        provider: str,
        model: str,
        task: str = "chat",
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_usd: float = 0.0,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO cloud_usage (created_at, provider, model, task, prompt_tokens, completion_tokens, estimated_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), str(provider), str(model), str(task), int(prompt_tokens), int(completion_tokens), float(estimated_usd)),
            )
            return int(cur.lastrowid)

    def cloud_usage_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT provider, COUNT(*) AS calls,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(estimated_usd), 0.0) AS estimated_usd
                FROM cloud_usage GROUP BY provider
                """
            ).fetchall()
        by_provider = {
            r["provider"]: {
                "calls": int(r["calls"]),
                "prompt_tokens": int(r["prompt_tokens"]),
                "completion_tokens": int(r["completion_tokens"]),
                "estimated_usd": round(float(r["estimated_usd"]), 6),
            }
            for r in rows
        }
        return {
            "total_calls": sum(v["calls"] for v in by_provider.values()),
            "total_estimated_usd": round(sum(v["estimated_usd"] for v in by_provider.values()), 6),
            "by_provider": by_provider,
            "budget_warn_usd": float(config_store.get_setting("cloud_budget_warn_usd", default=1.0) or 1.0),
        }

    def record(
        self,
        kind: str,
        prompt: str,
        *,
        negative: str = "",
        model: str = "",
        backend: str = "",
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seconds: float = 0.0,
        files: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO generations
                (created_at, kind, prompt, negative, model, backend, seed, width, height, steps, cfg, seconds, files_json, params_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    str(kind),
                    str(prompt),
                    str(negative),
                    str(model),
                    str(backend),
                    seed,
                    width,
                    height,
                    steps,
                    cfg,
                    float(seconds),
                    json.dumps(files or [], ensure_ascii=False),
                    json.dumps(params or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "kind": row["kind"],
            "prompt": row["prompt"],
            "negative": row["negative"],
            "model": row["model"],
            "backend": row["backend"],
            "seed": row["seed"],
            "width": row["width"],
            "height": row["height"],
            "steps": row["steps"],
            "cfg": row["cfg"],
            "seconds": row["seconds"],
            "files": json.loads(row["files_json"]),
            "params": json.loads(row["params_json"]),
            "favorite": bool(row["favorite"]) if "favorite" in keys else False,
            "tags": [t for t in str(row["tags"]).split(",") if t] if "tags" in keys else [],
            "notes": str(row["notes"]) if "notes" in keys else "",
        }

    def list_entries(
        self,
        *,
        kind: str | None = None,
        query: str | None = None,
        favorites_only: bool = False,
        tag: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        clauses: list[str] = []
        args: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if favorites_only:
            clauses.append("favorite = 1")
        if tag and tag.strip():
            clauses.append("(',' || tags || ',') LIKE ?")
            args.append(f"%,{tag.strip().lower()},%")
        if query and query.strip():
            clauses.append("(prompt LIKE ? OR model LIKE ? OR backend LIKE ? OR tags LIKE ? OR notes LIKE ?)")
            pattern = f"%{query.strip()}%"
            args.extend([pattern, pattern, pattern, pattern, pattern])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM generations {where} ORDER BY created_at DESC, id DESC LIMIT ?",
                (*args, limit),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def set_favorite(self, entry_id: int, favorite: bool = True) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE generations SET favorite = ? WHERE id = ?",
                (1 if favorite else 0, int(entry_id)),
            )
            return cur.rowcount > 0

    def update_tags(self, entry_id: int, tags: list[str] | str, notes: str | None = None) -> bool:
        if isinstance(tags, str):
            raw_list = [part.strip().lower() for part in tags.split(",") if part.strip()]
        else:
            raw_list = [str(part).strip().lower() for part in tags if str(part).strip()]
        deduped = list(dict.fromkeys(t[:40] for t in raw_list))[:20]
        joined = ",".join(deduped)
        with self._connect() as conn:
            if notes is None:
                cur = conn.execute("UPDATE generations SET tags = ? WHERE id = ?", (joined, int(entry_id)))
            else:
                cur = conn.execute(
                    "UPDATE generations SET tags = ?, notes = ? WHERE id = ?",
                    (joined, str(notes)[:1000], int(entry_id)),
                )
            return cur.rowcount > 0

    def get_entry(self, entry_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM generations WHERE id = ?", (int(entry_id),)).fetchone()
        return self._row_to_dict(row) if row else None

    def delete_entry(self, entry_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM generations WHERE id = ?", (int(entry_id),))
            return cur.rowcount > 0

    def export_json(self, out_path: Path | str, *, kind: str | None = None, favorites_only: bool = False) -> Path:
        target = Path(out_path).expanduser().resolve()
        if target == ROOT or target.is_relative_to(ROOT):
            raise ValueError("Export destination must stay outside the repository checkout.")
        if target.exists():
            raise FileExistsError(f"Export destination already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_entries(kind=kind, favorites_only=favorites_only, limit=500)
        target.write_text(json.dumps({"schema_version": 1, "entries": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    def export_csv(self, out_path: Path | str, *, kind: str | None = None, favorites_only: bool = False) -> Path:
        target = Path(out_path).expanduser().resolve()
        if target == ROOT or target.is_relative_to(ROOT):
            raise ValueError("Export destination must stay outside the repository checkout.")
        if target.exists():
            raise FileExistsError(f"Export destination already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_entries(kind=kind, favorites_only=favorites_only, limit=500)
        fields = ["id", "created_at", "kind", "favorite", "tags", "model", "backend", "seed", "width", "height", "steps", "cfg", "seconds", "prompt"]
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for item in rows:
                writer.writerow({
                    "id": item["id"],
                    "created_at": item["created_at"],
                    "kind": item["kind"],
                    "favorite": int(item["favorite"]),
                    "tags": ",".join(item["tags"]),
                    "model": item["model"],
                    "backend": item["backend"],
                    "seed": item["seed"],
                    "width": item["width"],
                    "height": item["height"],
                    "steps": item["steps"],
                    "cfg": item["cfg"],
                    "seconds": item["seconds"],
                    "prompt": item["prompt"],
                })
        return target

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT kind, COUNT(*) AS cnt FROM generations GROUP BY kind").fetchall()
            fav_row = conn.execute("SELECT COUNT(*) AS cnt FROM generations WHERE favorite = 1").fetchone()
        counts = {row["kind"]: int(row["cnt"]) for row in rows}
        return {
            "db_path": str(self.path),
            "total": sum(counts.values()),
            "favorites": int(fav_row["cnt"]) if fav_row else 0,
            "by_kind": counts,
        }


# ---------------------------------------------------------------------------
# Offline Document Q&A (Lightweight BM25 RAG, 100% stdlib + optional pypdf)
# ---------------------------------------------------------------------------

def load_document_text(path: Path) -> str:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Document not found: {resolved}")
    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_DOC_EXTS:
        raise ValueError(f"Unsupported document extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_DOC_EXTS))}")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("Install optional PDF support first: python -m pip install --require-hashes -r locks/pdf.txt") from exc
        reader = PdfReader(str(resolved))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages if (page.extract_text() or "").strip())
    return resolved.read_text(encoding="utf-8", errors="replace")


def expand_document_paths(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = item.expanduser().resolve()
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_DOC_EXTS:
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            raise ValueError(f"Source path not found: {item}")
    if not files:
        raise ValueError("No supported documents (.txt, .md, .pdf, .csv, .json, .py) found.")
    return files[:200]


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    step = max(100, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def _tokenize(text: str) -> list[str]:
    return [tok.casefold() for tok in TOKEN_RE.findall(text)]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def retrieve_chunks(
    query: str,
    sources: list[Path],
    *,
    top_k: int = 4,
    chunk_size: int = 900,
    use_embeddings: bool = False,
    embed_model: str | None = None,
) -> list[dict[str, Any]]:
    """Rank local document chunks with BM25 or hybrid BM25 + local Ollama embeddings (RRF)."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        raise ValueError("Provide a non-empty question.")
    files = expand_document_paths(sources)
    corpus: list[dict[str, Any]] = []
    for path in files:
        text = load_document_text(path)
        for idx, piece in enumerate(chunk_text(text, chunk_size=chunk_size), start=1):
            tokens = _tokenize(piece)
            if tokens:
                corpus.append({
                    "source": path.name,
                    "chunk_index": idx,
                    "text": piece,
                    "tokens": tokens,
                    "tf": Counter(tokens),
                })
    if not corpus:
        return []

    n_docs = len(corpus)
    avg_dl = sum(len(doc["tokens"]) for doc in corpus) / max(1, n_docs)
    df: Counter[str] = Counter()
    for doc in corpus:
        for term in set(doc["tokens"]):
            df[term] += 1

    k1, b = 1.5, 0.75
    bm25_scores: list[float] = []
    for doc in corpus:
        dl = len(doc["tokens"])
        score = 0.0
        for term in q_tokens:
            freq = doc["tf"].get(term, 0)
            if freq <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        bm25_scores.append(score)

    embed_scores: list[float] | None = None
    retrieval_mode = "bm25"
    if use_embeddings:
        try:
            # Cap embedding calls for responsiveness on CPU/small GPUs
            vectors = llm_client.embed_texts([query] + [d["text"] for d in corpus[:120]], model=embed_model)
            q_vec = vectors[0]
            doc_vecs = vectors[1:]
            embed_scores = [_cosine_similarity(q_vec, v) for v in doc_vecs] + [0.0] * max(0, len(corpus) - len(doc_vecs))
            retrieval_mode = "hybrid_bm25_embeddings"
        except (OSError, ValueError):
            embed_scores = None
            retrieval_mode = "bm25_fallback"

    max_bm25 = max(bm25_scores) if bm25_scores else 0.0
    scored: list[dict[str, Any]] = []
    for idx, doc in enumerate(corpus):
        b_score = bm25_scores[idx]
        if embed_scores is not None:
            b_norm = (b_score / max_bm25) if max_bm25 > 0 else 0.0
            e_norm = max(0.0, embed_scores[idx])
            combined = 0.45 * b_norm + 0.55 * e_norm
        else:
            combined = b_score
        if combined > 0:
            scored.append({
                "source": doc["source"],
                "chunk_index": doc["chunk_index"],
                "score": round(combined, 4),
                "bm25": round(b_score, 4),
                "semantic": round(embed_scores[idx], 4) if embed_scores is not None else None,
                "retrieval_mode": retrieval_mode,
                "text": doc["text"],
            })

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: max(1, min(int(top_k), 12))]


def answer_documents(
    question: str,
    sources: list[Path],
    *,
    model: str | None = None,
    backend: str = "ollama",
    top_k: int = 4,
    relay_vram: bool = False,
    use_embeddings: bool = False,
    embed_model: str | None = None,
    cloud_provider: str | None = None,
    allow_cloud: bool = False,
    allow_cloud_docs: bool = False,
) -> dict[str, Any]:
    """Answer a question strictly grounded in retrieved chunks from local documents."""
    if cloud_provider and (not allow_cloud or not allow_cloud_docs):
        raise PermissionError(
            "Privacy shield: sending local document excerpts to a cloud provider requires BOTH "
            "allow_cloud=True (--allow-cloud) AND allow_cloud_docs=True (--allow-cloud-docs)."
        )
    chunks = retrieve_chunks(question, sources, top_k=top_k, use_embeddings=use_embeddings, embed_model=embed_model)
    if not chunks:
        return {
            "answer": "No relevant passages were found in the selected local documents.",
            "chunks": [],
            "retrieval_mode": "hybrid_bm25_embeddings" if use_embeddings else "bm25",
            "model": model or "",
            "backend": backend,
        }
    context = "\n\n".join(f"[{c['source']} #{c['chunk_index']}]\n{c['text']}" for c in chunks)
    system = (
        "Answer the user's question using ONLY the local document excerpts provided below. "
        "Cite the source filename in brackets (e.g. [notes.md #1]). If the answer is not in the excerpts, say so clearly."
    )
    user = f"Local excerpts:\n{context}\n\nQuestion: {question.strip()}"
    reply = llm_client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        backend=backend,
        temperature=0.2,
        relay_vram=relay_vram,
        cloud_provider=cloud_provider,
        allow_cloud=allow_cloud,
    )
    return {
        "answer": reply["content"],
        "chunks": chunks,
        "retrieval_mode": chunks[0].get("retrieval_mode", "bm25"),
        "model": reply["model"],
        "backend": reply["backend"],
        "used_cloud": bool(reply.get("used_cloud")),
        "elapsed_seconds": reply["elapsed_seconds"],
    }
