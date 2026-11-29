#!/usr/bin/env python3
"""Executa o benchmark de chat Qwen3.5 pela API local do Ollama."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ALLOWED_MODELS = ("qwen3.5:4b", "qwen3.5:9b")
HEADING_RE = re.compile(r"(?m)^## (\d{2}) — (.+?)\s*$")
TURN_RE = re.compile(
    r"(?ms)^\*\*Turno (\d+):\*\*\s*(.*?)(?=^\*\*Turno \d+:\*\*|^Resultado esperado:|\Z)"
)


def parse_prompts(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    matches = list(HEADING_RE.finditer(text))
    tests: list[dict] = []

    for index, match in enumerate(matches):
        test_id, category = match.groups()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        if test_id in {"15", "16"}:
            turns = [turn.group(2).strip() for turn in TURN_RE.finditer(body)]
        else:
            prompt = re.sub(
                r"(?ms)\n+Resposta esperada para avaliação:.*\Z", "", body
            ).strip()
            turns = [prompt]

        tests.append(
            {
                "test_id": test_id,
                "category": category,
                "turns": turns,
            }
        )

    validate_structure(tests)
    return tests


def validate_structure(tests: list[dict]) -> None:
    expected_ids = [f"{number:02d}" for number in range(1, 17)]
    actual_ids = [test["test_id"] for test in tests]
    if actual_ids != expected_ids:
        raise ValueError(f"IDs esperados {expected_ids}; encontrados {actual_ids}")

    for test in tests:
        expected_turns = 3 if test["test_id"] in {"15", "16"} else 1
        if len(test["turns"]) != expected_turns:
            raise ValueError(
                f"Teste {test['test_id']} deveria ter {expected_turns} turno(s), "
                f"mas tem {len(test['turns'])}."
            )
        if any(not turn.strip() for turn in test["turns"]):
            raise ValueError(f"Teste {test['test_id']} contém turno vazio.")


def ollama_chat(base_url: str, model: str, messages: list[dict]) -> tuple[dict, float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "5m",
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama retornou HTTP {error.code}: {details}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Não foi possível acessar o Ollama: {error.reason}") from error

    wall_seconds = time.perf_counter() - started
    return json.loads(raw), wall_seconds


def seconds_from_ns(value: int | float | None) -> float:
    return round((value or 0) / 1_000_000_000, 6)


def metric_summary(raw: dict, wall_seconds: float) -> dict:
    eval_count = int(raw.get("eval_count") or 0)
    eval_seconds = seconds_from_ns(raw.get("eval_duration"))
    tokens_per_second = round(eval_count / eval_seconds, 3) if eval_seconds > 0 else 0.0
    return {
        "wall_duration_seconds": round(wall_seconds, 3),
        "ollama_total_duration_seconds": seconds_from_ns(raw.get("total_duration")),
        "load_duration_seconds": seconds_from_ns(raw.get("load_duration")),
        "prompt_tokens": int(raw.get("prompt_eval_count") or 0),
        "output_tokens": eval_count,
        "eval_duration_seconds": eval_seconds,
        "tokens_per_second": tokens_per_second,
    }


def unique_result_path(output_dir: Path, model: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = output_dir / f"chat-{safe_model}-{stamp}.json"
    suffix = 1
    while candidate.exists():
        candidate = output_dir / f"chat-{safe_model}-{stamp}-{suffix}.json"
        suffix += 1
    return candidate


def write_json_atomic(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def run_benchmark(args: argparse.Namespace, tests: list[dict]) -> Path:
    result_path = unique_result_path(args.output_dir, args.model)
    run = {
        "schema_version": 1,
        "status": "running",
        "model": args.model,
        "thinking": False,
        "stream": False,
        "ollama_url": args.ollama_url,
        "prompts_file": str(args.prompts.resolve()),
        "started_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "finished_at": None,
        "tests": [],
    }
    write_json_atomic(result_path, run)

    try:
        for test in tests:
            print(f"[{test['test_id']}/16] {test['category']}", flush=True)
            messages: list[dict] = []
            turn_results: list[dict] = []

            for turn_number, prompt in enumerate(test["turns"], start=1):
                messages.append({"role": "user", "content": prompt})
                raw, wall_seconds = ollama_chat(args.ollama_url, args.model, messages)
                assistant_message = raw.get("message") or {}
                response_text = str(assistant_message.get("content") or "")

                turn_results.append(
                    {
                        "turn": turn_number,
                        "prompt": prompt,
                        "response": response_text,
                        "metrics": metric_summary(raw, wall_seconds),
                        "ollama_raw": raw,
                    }
                )
                messages.append({"role": "assistant", "content": response_text})

            prompt_tokens = sum(turn["metrics"]["prompt_tokens"] for turn in turn_results)
            output_tokens = sum(turn["metrics"]["output_tokens"] for turn in turn_results)
            eval_seconds = sum(
                turn["metrics"]["eval_duration_seconds"] for turn in turn_results
            )
            total_wall = sum(
                turn["metrics"]["wall_duration_seconds"] for turn in turn_results
            )
            total_ollama = sum(
                turn["metrics"]["ollama_total_duration_seconds"] for turn in turn_results
            )

            run["tests"].append(
                {
                    "test_id": test["test_id"],
                    "category": test["category"],
                    "turn_count": len(turn_results),
                    "responses": [turn["response"] for turn in turn_results],
                    "metrics": {
                        "wall_duration_seconds": round(total_wall, 3),
                        "ollama_total_duration_seconds": round(total_ollama, 6),
                        "prompt_tokens": prompt_tokens,
                        "output_tokens": output_tokens,
                        "eval_duration_seconds": round(eval_seconds, 6),
                        "tokens_per_second": (
                            round(output_tokens / eval_seconds, 3)
                            if eval_seconds > 0
                            else 0.0
                        ),
                    },
                    "turns": turn_results,
                }
            )
            write_json_atomic(result_path, run)

        run["status"] = "completed"
        run["finished_at"] = datetime.now(timezone.utc).astimezone().isoformat()
        write_json_atomic(result_path, run)
        return result_path
    except Exception as error:
        run["status"] = "error"
        run["finished_at"] = datetime.now(timezone.utc).astimezone().isoformat()
        run["error"] = f"{type(error).__name__}: {error}"
        write_json_atomic(result_path, run)
        raise


def build_parser(script_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Executa o benchmark de chat Qwen3.5 pela API do Ollama."
    )
    parser.add_argument("--model", choices=ALLOWED_MODELS)
    parser.add_argument(
        "--prompts", type=Path, default=script_dir / "prompts.md"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir / "results"
    )
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Valida a estrutura dos prompts sem chamar o Ollama.",
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    script_dir = Path(__file__).resolve().parent
    parser = build_parser(script_dir)
    args = parser.parse_args()
    tests = parse_prompts(args.prompts)

    if args.validate_only:
        print("VALIDAÇÃO_OK")
        print(f"Testes: {len(tests)}")
        print("Turnos: " + ", ".join(
            f"{test['test_id']}={len(test['turns'])}" for test in tests
        ))
        return 0

    if not args.model:
        parser.error("--model é obrigatório, exceto com --validate-only")

    result_path = run_benchmark(args, tests)
    print(f"Concluído: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
