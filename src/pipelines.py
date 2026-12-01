"""CPU-only retrieval and generation components for four RAG ablations."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from config import (
    EMBEDDING_MODEL,
    FIXED_CHUNK_OVERLAP,
    FIXED_CHUNK_SIZE,
    GEMINI_MODEL,
    RECURSIVE_CHUNK_OVERLAP,
    RECURSIVE_CHUNK_SIZE,
    RERANKER_MODEL,
    RRF_K,
    TOP_K_CANDIDATES,
    TOP_K_FINAL,
)
import faiss
import numpy as np
import psutil
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

torch.set_num_threads(max(1, int(os.getenv("RAG_TORCH_THREADS", "4"))))

GENERATOR_SYSTEM_PROMPT = """Answer the user's biomedical question using only the supplied
retrieved context. Be concise, directly answer the question, and do not invent facts.
If the context does not support an answer, say that the provided context is insufficient.

Retrieved context:
{context}

Question:
{question}

Answer:"""


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str


def _fixed_chunks(documents: list[dict[str, Any]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = FIXED_CHUNK_SIZE - FIXED_CHUNK_OVERLAP
    for document in documents:
        text = str(document.get("text", "")).strip()
        for start in range(0, len(text), step):
            chunk_text = text[start : start + FIXED_CHUNK_SIZE].strip()
            if chunk_text:
                chunks.append(Chunk(str(document["doc_id"]), chunk_text))
    return chunks


def _recursive_chunks(documents: list[dict[str, Any]]) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RECURSIVE_CHUNK_SIZE,
        chunk_overlap=RECURSIVE_CHUNK_OVERLAP,
        separators=["\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: list[Chunk] = []
    for document in documents:
        for text in splitter.split_text(str(document.get("text", "")).strip()):
            if text.strip():
                chunks.append(Chunk(str(document["doc_id"]), text.strip()))
    return chunks


class RetrievalIndex:
    """Precomputed chunking, normalized dense vectors, and optional BM25 index."""

    def __init__(self, documents: list[dict[str, Any]], chunking: str) -> None:
        if chunking == "fixed":
            self.chunks = _fixed_chunks(documents)
        elif chunking == "recursive":
            self.chunks = _recursive_chunks(documents)
        else:
            raise ValueError(f"Unknown chunking strategy: {chunking}")
        if not self.chunks:
            raise ValueError("The corpus produced no non-empty chunks.")

        self.encoder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        vectors = self.encoder.encode(
            [chunk.text for chunk in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=64,
        )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.dense_index = faiss.IndexFlatIP(vectors.shape[1])
        self.dense_index.add(vectors)
        self.bm25: BM25Okapi | None = None

    def enable_bm25(self) -> None:
        if self.bm25 is None:
            tokenized = [chunk.text.lower().split() for chunk in self.chunks]
            self.bm25 = BM25Okapi(tokenized)

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        query_vector = self.encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        scores, indices = self.dense_index.search(
            np.ascontiguousarray(query_vector, dtype=np.float32), min(k, len(self.chunks))
        )
        return [
            (int(index), float(score))
            for index, score in zip(indices[0], scores[0])
            if index >= 0
        ]

    def sparse_search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.bm25 is None:
            raise RuntimeError("BM25 index has not been initialized.")
        scores = self.bm25.get_scores(query.lower().split())
        indices = np.argsort(scores)[::-1][: min(k, len(self.chunks))]
        return [(int(index), float(scores[index])) for index in indices]

    def hybrid_search(self, query: str, candidate_k: int) -> list[tuple[int, float]]:
        self.enable_bm25()
        dense = self.dense_search(query, candidate_k)
        sparse = self.sparse_search(query, candidate_k)
        fused: dict[int, float] = {}
        for ranked_results in (dense, sparse):
            for rank, (index, _) in enumerate(ranked_results, start=1):
                fused[index] = fused.get(index, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:candidate_k]


class RAGPipeline:
    """One retrieval ablation, optionally followed by cross-encoder reranking."""

    def __init__(
        self,
        name: str,
        index: RetrievalIndex,
        retrieval_mode: str,
        rerank: bool = False,
    ) -> None:
        self.name = name
        self.index = index
        self.retrieval_mode = retrieval_mode
        self.rerank = rerank
        self.cross_encoder = (
            CrossEncoder(RERANKER_MODEL, device="cpu") if rerank else None
        )

    def retrieve(self, query: str) -> dict[str, Any]:
        process = psutil.Process()
        rss_before_mb = process.memory_info().rss / (1024 * 1024)
        started = time.perf_counter()
        reranking_latency_ms = 0.0
        if self.retrieval_mode == "dense_final":
            ranked = self.index.dense_search(query, TOP_K_FINAL)
        elif self.retrieval_mode == "hybrid":
            ranked = self.index.hybrid_search(query, TOP_K_CANDIDATES)[:TOP_K_FINAL]
        elif self.retrieval_mode == "hybrid_rerank":
            candidates = self.index.hybrid_search(query, TOP_K_CANDIDATES)
            assert self.cross_encoder is not None
            pairs = [
                (query, self.index.chunks[index].text) for index, _ in candidates
            ]
            reranking_started = time.perf_counter()
            rerank_scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
            reranking_latency_ms = (time.perf_counter() - reranking_started) * 1000
            ranked = sorted(
                [
                    (index, float(score))
                    for (index, _), score in zip(candidates, rerank_scores)
                ],
                key=lambda item: item[1],
                reverse=True,
            )[:TOP_K_FINAL]
        else:
            raise ValueError(f"Unknown retrieval mode: {self.retrieval_mode}")

        retrieval_latency_ms = (time.perf_counter() - started) * 1000
        rss_after_mb = process.memory_info().rss / (1024 * 1024)
        retrieved_chunks = [
            {
                "text": self.index.chunks[index].text,
                "doc_id": self.index.chunks[index].doc_id,
                "score": score,
            }
            for index, score in ranked
        ]
        return {
            "retrieval_latency_ms": retrieval_latency_ms,
            "reranking_latency_ms": reranking_latency_ms,
            "peak_ram_mb": max(rss_before_mb, rss_after_mb),
            "retrieved_chunks": retrieved_chunks,
        }

    @staticmethod
    def generate_answer(query: str, retrieved_chunks: list[dict[str, Any]], client: Any) -> str:
        from google.genai import types

        context = "\n\n".join(chunk["text"] for chunk in retrieved_chunks)
        prompt = GENERATOR_SYSTEM_PROMPT.format(context=context, question=query)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty generated answer.")
        return response.text.strip()


def build_pipelines(documents: list[dict[str, Any]]) -> list[RAGPipeline]:
    """Build all ablations while sharing the two chunk-specific embedding indexes."""
    fixed_index = RetrievalIndex(documents, "fixed")
    recursive_index = RetrievalIndex(documents, "recursive")
    recursive_index.enable_bm25()
    return [
        RAGPipeline("P1", fixed_index, "dense_final"),
        RAGPipeline("P2", recursive_index, "dense_final"),
        RAGPipeline("P3", recursive_index, "hybrid"),
        RAGPipeline("P4", recursive_index, "hybrid_rerank", rerank=True),
    ]
