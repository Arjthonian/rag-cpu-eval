"""Compute paired statistical tests, bootstrap CIs, token stats, and latency/RAM SDs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from config import EVAL_DATASET_PATH, LOGS_DIR, METRICS_DIR

PIPELINES = ["P1", "P2", "P3", "P4"]
METRICS = ["Context_Precision", "Faithfulness", "Answer_Relevance"]
RNG = np.random.default_rng(42)


def load_json(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def bootstrap_ci(data: np.ndarray, n_boot: int = 5000) -> tuple[float, float]:
    means = RNG.choice(data, size=(n_boot, len(data)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def extract_yes_no_maybe(text: str) -> str:
    tokens = re.findall(r"\b(yes|no|maybe)\b", text.lower())
    return tokens[0] if tokens else "unknown"


def main() -> None:
    metrics_data = {p: load_json(METRICS_DIR / f"{p}_metrics.json") for p in PIPELINES}
    logs_data = {p: load_json(LOGS_DIR / f"{p}_results.json") for p in PIPELINES}

    print("=== 1. LATENCY, RAM & CONTEXT LENGTH (MEAN ± SD) ===")
    for p in PIPELINES:
        rows = logs_data[p]
        ret = np.array([float(r["retrieval_latency_ms"]) for r in rows])
        gen = np.array([float(r["generation_latency_ms"]) for r in rows])
        e2e = ret + gen
        ram = np.array([float(r.get("ram_usage_mb", 0.0)) for r in rows])

        # Estimate retrieved context character & word counts
        ctx_chars, ctx_words = [], []
        for r in rows:
            chunks = r.get("retrieved_chunks") or r.get("contexts") or r.get("retrieved_docs") or []
            joined = " ".join(c["text"] if isinstance(c, dict) and "text" in c else str(c) for c in chunks)
            ctx_chars.append(len(joined))
            ctx_words.append(len(joined.split()))

        print(
            f"{p}: CPU_Ret={ret.mean():.1f}±{ret.std(ddof=1):.1f}ms | "
            f"Gen={gen.mean():.1f}±{gen.std(ddof=1):.1f}ms | "
            f"E2E={e2e.mean():.1f}±{e2e.std(ddof=1):.1f}ms | "
            f"RAM={ram.mean():.1f}±{ram.std(ddof=1):.1f}MB | "
            f"Ctx={np.mean(ctx_chars):.0f} chars (~{np.mean(ctx_words):.0f} words)"
        )

    print("\n=== 2. 95% BOOTSTRAP CONFIDENCE INTERVALS ===")
    for p in PIPELINES:
        for m in METRICS:
            arr = np.array([float(r[m]) for r in metrics_data[p]])
            lo, hi = bootstrap_ci(arr)
            print(f"{p} {m:18s}: mean={arr.mean():.4f}, 95% CI=[{lo:.4f}, {hi:.4f}]")

    print("\n=== 3. PAIRED WILCOXON SIGNED-RANK TESTS ===")
    pairs = [("P1", "P2"), ("P1", "P3"), ("P1", "P4"), ("P2", "P3"), ("P2", "P4"), ("P3", "P4")]
    for a, b in pairs:
        for m in METRICS:
            xa = np.array([float(r[m]) for r in metrics_data[a]])
            xb = np.array([float(r[m]) for r in metrics_data[b]])
            diff = xb - xa
            if np.allclose(diff, 0):
                pval = 1.0
            else:
                _, pval = wilcoxon(xa, xb)
            sig = "SIGNIFICANT (p<0.05)" if pval < 0.05 else "not significant"
            print(f"{a} vs {b} | {m:18s}: delta={diff.mean():+.4f}, p={pval:.4e} ({sig})")

    if EVAL_DATASET_PATH.exists():
        eval_ds = load_json(EVAL_DATASET_PATH)
        gold_map = {}
        for idx, item in enumerate(eval_ds):
            qid = item.get("query_id") or item.get("id") or f"query-{idx+1:04d}"
            gold = item.get("final_decision") or item.get("gold_label") or item.get("label")
            if gold:
                gold_map[qid] = str(gold).lower().strip()
        if gold_map:
            print("\n=== 4. PUBMEDQA GOLD LABEL (YES/NO/MAYBE) MATCH CHECK ===")
            for p in PIPELINES:
                matches, total = 0, 0
                for idx, r in enumerate(logs_data[p]):
                    qid = r.get("query_id") or f"query-{idx+1:04d}"
                    ans = str(r.get("answer") or r.get("generated_answer") or "")
                    if qid in gold_map:
                        pred = extract_yes_no_maybe(ans)
                        if pred != "unknown":
                            total += 1
                            if pred == gold_map[qid]:
                                matches += 1
                if total:
                    print(f"{p}: {matches}/{total} ({matches/total*100:.1f}%) explicit yes/no/maybe match")


if __name__ == "__main__":
    main()