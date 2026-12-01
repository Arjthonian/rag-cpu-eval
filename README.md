# Accuracy–Latency Trade-offs in CPU-Only Retrieval for Biomedical Retrieval-Augmented Generation

Reproducible research artifact for a systematic ablation of chunking, hybrid
search, and neural reranking in resource-constrained biomedical
retrieval-augmented generation (RAG).

## Benchmark overview

The benchmark uses 500 records from the PubMedQA `pqa_labeled` training split.
The first 150 records from the deterministically shuffled sample are paired
evaluation queries, each associated with its source document. The same corpus,
queries, and Gemini generation prompt are used across all four pipelines.

| Pipeline | Chunking | Retrieval and reranking |
|---|---|---|
| P1 | Fixed chunks, 512 characters / 50 overlap | FAISS dense retrieval, top 3 |
| P2 | Recursive chunks, 400 characters / 60 overlap | FAISS dense retrieval, top 3 |
| P3 | Recursive chunks, 400 / 60 | Dense + BM25, reciprocal rank fusion (RRF, k=60), top 3 |
| P4 | Recursive chunks, 400 / 60 | Hybrid RRF top 10 candidates, then CPU cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 3 |

Dense vectors use `sentence-transformers/all-MiniLM-L6-v2`, L2 normalization,
and FAISS inner-product search. Gemini is used for answer generation and
structured automated quality judgments. The local embedding and reranking
models run on CPU.

## Hardware and software environment

The benchmark target is an HP EliteBook 745 G6 with an AMD Ryzen 5 PRO 3500U
CPU and 16 GB RAM. Execution is CPU-only; no dedicated NVIDIA GPU is required.
The project has been configured for Python 3.11. PyTorch must be installed
from the official CPU wheel index before the remaining requirements, as shown
below. Model files are cached locally under `.cache/huggingface`.

## Repository structure

```text
rag-cpu-eval/
├── .env.example
├── requirements.txt
├── data/
│   └── processed/                 # Generated locally; excluded from Git
├── results/
│   ├── logs/                      # Per-query benchmark outputs
│   ├── metrics/                   # Per-query and aggregate evaluation
│   └── plots/                     # 300 DPI publication figures
└── src/
    ├── config.py
    ├── prepare_dataset.py
    ├── pipelines.py
    ├── run_benchmark.py
    ├── evaluate_results.py
    ├── statistical_audit.py
    └── plot_results.py
```

## Reproduction

The commands below are for Windows PowerShell, run from the repository root.
Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to a Google AI Studio API key. Do not commit the
`.env` file. The dataset preparation step downloads PubMedQA from Hugging Face
and does not require the Gemini API key:

```powershell
python src/prepare_dataset.py
```

This creates `data/processed/corpus.json` and
`data/processed/eval_dataset.json`. Run the benchmark and judge evaluation:

```powershell
python src/run_benchmark.py
python src/evaluate_results.py
```

Benchmark and evaluation outputs checkpoint after each query and resume by
skipping completed query IDs. For the paired statistical audit (bootstrap
confidence intervals and paired Wilcoxon signed-rank tests), then generate the
figures:

```powershell
python src/statistical_audit.py
python src/plot_results.py
```

The figures are saved at 300 DPI under `results/plots/`. Per-query logs,
evaluation metrics, and aggregate CSV/Markdown tables are stored under
`results/logs/` and `results/metrics/`.

## Metrics and reproducibility notes

Information retrieval metrics are deterministic: `HitRate@3` and `MRR@3`.
Gemini provides structured 0–1 estimates for `Context_Precision`,
`Faithfulness`, and `Answer_Relevance`; these model-based judgments are not
human annotations. Summary tables report mean and sample standard deviation.
The statistical audit uses a fixed random seed for bootstrap resampling.

Dataset selection uses seed 42. Retrieval latency includes query embedding and
search, as well as reranking for P4; model/index initialization is excluded.
RAM is sampled as process RSS around retrieval. First-run dataset/model
downloads and Gemini API access require network connectivity.
