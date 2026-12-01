"""Shared configuration for the CPU-constrained RAG benchmark."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = RESULTS_DIR / "logs"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
ENV_FILE = ROOT_DIR / ".env"

CORPUS_PATH = PROCESSED_DATA_DIR / "corpus.json"
EVAL_DATASET_PATH = PROCESSED_DATA_DIR / "eval_dataset.json"

TOTAL_CORPUS_DOCS = 500
EVAL_SAMPLE_SIZE = 150
RANDOM_SEED = 42

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

FIXED_CHUNK_SIZE = 512
FIXED_CHUNK_OVERLAP = 50
RECURSIVE_CHUNK_SIZE = 400
RECURSIVE_CHUNK_OVERLAP = 60
TOP_K_CANDIDATES = 10
TOP_K_FINAL = 3
RRF_K = 60

DATASET_NAME = "qiaojin/PubMedQA"
DATASET_CONFIG = "pqa_labeled"
DATASET_SPLIT = "train"

for directory in (PROCESSED_DATA_DIR, LOGS_DIR, METRICS_DIR, PLOTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

load_dotenv(ENV_FILE)
os.environ.setdefault("HF_HOME", str(ROOT_DIR / ".cache" / "huggingface"))
