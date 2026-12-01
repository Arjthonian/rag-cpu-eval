"""Execute the four RAG pipelines with resumable, per-query result checkpoints."""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from google import genai
from google.genai.errors import APIError

from config import CORPUS_PATH, EVAL_DATASET_PATH, LOGS_DIR
from pipelines import RAGPipeline, build_pipelines

T = TypeVar("T")


def _read_json(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array in {path}.")
    return value


def _atomic_json_write(path: Path, payload: list[dict[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(payload, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def _with_retry(operation: Callable[[], T], max_retries: int) -> T:
    base = float(os.getenv("GEMINI_BACKOFF_BASE_SECONDS", "2.0"))
    for attempt in range(max_retries + 1):
        try:
            return operation()
        except APIError as error:
            status_code = int(error.code or 0)
            if status_code not in (408, 429) and not 500 <= status_code <= 599:
                raise
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Gemini request failed with HTTP {status_code} after "
                    f"{max_retries + 1} attempts."
                ) from error
            delay = base * (2**attempt) + random.uniform(0, min(base, 1.0))
            print(f"Gemini request failed ({error}); retrying in {delay:.1f}s.")
            time.sleep(delay)
    raise AssertionError("Retry loop exited unexpectedly.")


def _checkpoint_path(pipeline: RAGPipeline) -> Path:
    return LOGS_DIR / f"{pipeline.name}_results.json"


def run_benchmark() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and set the key."
        )
    corpus = _read_json(CORPUS_PATH)
    evaluation = _read_json(EVAL_DATASET_PATH)
    pipelines = build_pipelines(corpus)
    client = genai.Client(api_key=api_key)
    max_retries = max(0, int(os.getenv("GEMINI_MAX_RETRIES", "5")))
    pacing_seconds = max(0.0, float(os.getenv("GEMINI_REQUEST_PACING_SECONDS", "1.0")))

    for pipeline in pipelines:
        output_path = _checkpoint_path(pipeline)
        records = _read_json(output_path) if output_path.exists() else []
        completed_ids = {str(record["query_id"]) for record in records}
        for query in evaluation:
            query_id = str(query["query_id"])
            if query_id in completed_ids:
                continue

            retrieval = pipeline.retrieve(str(query["question"]))
            generation_started = time.perf_counter()
            generated_answer = _with_retry(
                lambda: pipeline.generate_answer(
                    str(query["question"]), retrieval["retrieved_chunks"], client
                ),
                max_retries,
            )
            generation_latency_ms = (time.perf_counter() - generation_started) * 1000
            records.append(
                {
                    "query_id": query_id,
                    "source_doc_id": query["source_doc_id"],
                    "question": query["question"],
                    "ground_truth_answer": query["ground_truth_answer"],
                    "ground_truth_contexts": query["ground_truth_contexts"],
                    "retrieval_latency_ms": retrieval["retrieval_latency_ms"],
                    "reranking_latency_ms": retrieval["reranking_latency_ms"],
                    "generation_latency_ms": generation_latency_ms,
                    "total_latency_ms": retrieval["retrieval_latency_ms"]
                    + generation_latency_ms,
                    "ram_usage_mb": retrieval["peak_ram_mb"],
                    "retrieved_doc_ids": [
                        chunk["doc_id"] for chunk in retrieval["retrieved_chunks"]
                    ],
                    "retrieved_contexts": [
                        chunk["text"] for chunk in retrieval["retrieved_chunks"]
                    ],
                    "retrieved_chunks": retrieval["retrieved_chunks"],
                    "generated_answer": generated_answer,
                }
            )
            _atomic_json_write(output_path, records)
            completed_ids.add(query_id)
            print(f"{pipeline.name}: checkpointed {query_id} ({len(records)}/{len(evaluation)}).")
            if pacing_seconds:
                time.sleep(pacing_seconds)


if __name__ == "__main__":
    run_benchmark()
