"""Download PubMedQA and create the fixed corpus and evaluation split."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from config import (
    CORPUS_PATH,
    DATASET_CONFIG,
    DATASET_NAME,
    DATASET_SPLIT,
    EVAL_DATASET_PATH,
    EVAL_SAMPLE_SIZE,
    RANDOM_SEED,
    TOTAL_CORPUS_DOCS,
)
from datasets import load_dataset


def _atomic_json_write(path: Path, payload: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(payload, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(str(item) for item in value if item is not None)
    return str(value)


def _record_to_document(record: dict[str, Any], index: int) -> dict[str, Any]:
    pubid = _as_text(record.get("pubid")).strip()
    doc_id = pubid or f"record-{index:04d}"
    question = _as_text(record.get("question")).strip()
    context_obj = record.get("context") or {}
    if not isinstance(context_obj, dict):
        context_obj = {}

    context_text = _as_text(context_obj.get("contexts")).strip()
    labels = _as_text(context_obj.get("labels")).strip()
    long_answer = _as_text(record.get("long_answer")).strip()
    sections = [
        ("QUESTION", question),
        ("CONTEXT", context_text),
        ("LABEL", labels),
        ("LONG_ANSWER", long_answer),
    ]
    text = "\n\n".join(f"[{label}]\n{content}" for label, content in sections if content)
    return {
        "doc_id": doc_id,
        "pubid": pubid,
        "text": text,
    }


def prepare_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)
    if len(dataset) < TOTAL_CORPUS_DOCS:
        raise ValueError(
            f"Dataset contains {len(dataset)} records; "
            f"{TOTAL_CORPUS_DOCS} are required."
        )

    selected = dataset.shuffle(seed=RANDOM_SEED).select(range(TOTAL_CORPUS_DOCS))
    corpus = [_record_to_document(record, i + 1) for i, record in enumerate(selected)]
    evaluation: list[dict[str, Any]] = []
    for index, record in enumerate(selected.select(range(EVAL_SAMPLE_SIZE)), start=1):
        document = corpus[index - 1]
        context_obj = record.get("context") or {}
        if not isinstance(context_obj, dict):
            context_obj = {}
        raw_contexts = context_obj.get("contexts") or []
        if isinstance(raw_contexts, str):
            contexts = [raw_contexts] if raw_contexts.strip() else []
        else:
            contexts = [str(item) for item in raw_contexts if item is not None]

        evaluation.append(
            {
                "query_id": f"query-{index:04d}",
                "source_doc_id": document["doc_id"],
                "question": _as_text(record.get("question")).strip(),
                "ground_truth_answer": _as_text(record.get("long_answer")).strip(),
                "ground_truth_contexts": contexts,
            }
        )

    _atomic_json_write(CORPUS_PATH, corpus)
    _atomic_json_write(EVAL_DATASET_PATH, evaluation)
    print(
        f"Saved {len(corpus)} corpus documents to {CORPUS_PATH}\n"
        f"Saved {len(evaluation)} evaluation queries to {EVAL_DATASET_PATH}"
    )
    return corpus, evaluation


if __name__ == "__main__":
    prepare_dataset()
