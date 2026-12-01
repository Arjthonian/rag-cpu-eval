"""Compute deterministic retrieval metrics and Gemini-judged RAG quality scores."""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import pandas as pd
from google import genai
from google.genai.errors import APIError
from google.genai import types

from config import GEMINI_MODEL, LOGS_DIR, METRICS_DIR

T = TypeVar("T")
QUALITY_FIELDS = ("Context_Precision", "Faithfulness", "Answer_Relevance")
ALL_METRICS = ("HitRate@3", "MRR@3", *QUALITY_FIELDS)


def _load_array(path: Path) -> list[dict[str, Any]]:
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


def _retry(operation: Callable[[], T], retries: int) -> T:
    base = float(os.getenv("GEMINI_BACKOFF_BASE_SECONDS", "2.0"))
    for attempt in range(retries + 1):
        try:
            return operation()
        except APIError as error:
            status_code = int(error.code or 0)
            if status_code not in (408, 429) and not 500 <= status_code <= 599:
                raise
            if attempt >= retries:
                raise RuntimeError(
                    f"Gemini judge failed with HTTP {status_code} after "
                    f"{retries + 1} attempts."
                ) from error
            delay = base * (2**attempt) + random.uniform(0, min(base, 1.0))
            print(f"Gemini judge failed ({error}); retrying in {delay:.1f}s.")
            time.sleep(delay)
    raise AssertionError("Retry loop exited unexpectedly.")


def _ir_metrics(record: dict[str, Any]) -> dict[str, float]:
    source_id = str(record["source_doc_id"])
    retrieved_ids = [str(value) for value in record.get("retrieved_doc_ids", [])[:3]]
    ranks = [rank for rank, doc_id in enumerate(retrieved_ids, 1) if doc_id == source_id]
    return {
        "HitRate@3": float(bool(ranks)),
        "MRR@3": 1.0 / min(ranks) if ranks else 0.0,
    }


def _judge_schema() -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            field: {"type": "NUMBER"} for field in QUALITY_FIELDS
        },
        "required": list(QUALITY_FIELDS),
        "propertyOrdering": list(QUALITY_FIELDS),
    }


def _quality_metrics(record: dict[str, Any], client: genai.Client) -> dict[str, float]:
    prompt = f"""You are a strict, consistent RAG evaluation judge. Score the output
from 0.0 to 1.0 using these definitions:
- Context_Precision: relevance of retrieved contexts to the question, with higher
  rank more valuable; score the useful-context fraction and penalize irrelevant
  contexts appearing ahead of relevant ones.
- Faithfulness: fraction of factual claims in the generated answer that are
  directly supported by the retrieved contexts. Unsupported claims lower the score.
- Answer_Relevance: how directly and correctly the answer addresses the question,
  considering the reference answer for expected coverage; do not reward verbosity.
Return only the requested structured JSON.

Question: {record["question"]}
Reference answer: {record.get("ground_truth_answer", "")}
Retrieved contexts: {json.dumps(record.get("retrieved_contexts", []), ensure_ascii=False)}
Ground-truth contexts: {json.dumps(record.get("ground_truth_contexts", []), ensure_ascii=False)}
Generated answer: {record.get("generated_answer", "")}
"""

    def request() -> dict[str, float]:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_schema=_judge_schema(),
            ),
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty structured evaluation.")
        parsed = json.loads(response.text)
        scores: dict[str, float] = {}
        for field in QUALITY_FIELDS:
            value = parsed.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Gemini judge returned invalid {field}: {value!r}")
            score = float(value)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"Gemini judge score {field} is outside [0, 1].")
            scores[field] = score
        return scores

    return _retry(request, max(0, int(os.getenv("GEMINI_MAX_RETRIES", "5"))))


def _write_summaries(rows: list[dict[str, Any]], pipeline_name: str) -> None:
    frame = pd.DataFrame(rows)
    output_rows: list[dict[str, Any]] = []
    for metric in ALL_METRICS:
        values = pd.to_numeric(frame[metric], errors="raise")
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        output_rows.append(
            {
                "pipeline": pipeline_name,
                "metric": metric,
                "mean": mean,
                "std": std,
                "mean ± std": f"{mean:.4f} ± {std:.4f}",
            }
        )
    summary = pd.DataFrame(output_rows)
    summary_csv = METRICS_DIR / "summary_table.csv"
    summary_md = METRICS_DIR / "summary_table.md"
    if summary_csv.exists():
        existing = pd.read_csv(summary_csv)
        summary = pd.concat(
            [existing[existing["pipeline"] != pipeline_name], summary],
            ignore_index=True,
        )
    summary.to_csv(summary_csv, index=False)
    summary.sort_values(["pipeline", "metric"]).to_markdown(
        summary_md, index=False, floatfmt=".4f"
    )


def evaluate_results() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and set the key."
        )
    client = genai.Client(api_key=api_key)
    pacing_seconds = max(0.0, float(os.getenv("GEMINI_REQUEST_PACING_SECONDS", "1.0")))

    for pipeline_number in range(1, 5):
        pipeline_name = f"P{pipeline_number}"
        input_path = LOGS_DIR / f"{pipeline_name}_results.json"
        if not input_path.exists():
            raise FileNotFoundError(f"Benchmark results not found: {input_path}")
        records = _load_array(input_path)
        score_path = METRICS_DIR / f"{pipeline_name}_evaluation.json"
        scores = _load_array(score_path) if score_path.exists() else []
        completed_ids = {str(item["query_id"]) for item in scores}
        for record in records:
            query_id = str(record["query_id"])
            if query_id in completed_ids:
                continue
            metrics = _ir_metrics(record)
            metrics.update(_quality_metrics(record, client))
            scores.append(
                {"query_id": query_id, "pipeline": pipeline_name, **metrics}
            )
            _atomic_json_write(score_path, scores)
            completed_ids.add(query_id)
            print(f"{pipeline_name}: evaluated {query_id} ({len(scores)}/{len(records)}).")
            if pacing_seconds:
                time.sleep(pacing_seconds)

        score_by_id = {str(item["query_id"]): item for item in scores}
        merged: list[dict[str, Any]] = []
        for record in records:
            score = score_by_id.get(str(record["query_id"]))
            if score is None:
                raise ValueError(f"Missing evaluation score for {record['query_id']}.")
            merged.append({**record, **score})
        per_query_path = METRICS_DIR / f"{pipeline_name}_metrics.json"
        _atomic_json_write(per_query_path, merged)
        _write_summaries(merged, pipeline_name)


if __name__ == "__main__":
    evaluate_results()
