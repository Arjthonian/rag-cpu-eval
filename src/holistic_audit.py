"""Complete statistical audit (18 Holm-corrected tests, paired delta CIs, E2E p95) & code metadata."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from config import LOGS_DIR, METRICS_DIR, ROOT_DIR

PIPELINES = ["P1", "P2", "P3", "P4"]
METRICS = ["Context_Precision", "Faithfulness", "Answer_Relevance"]
PAIRS = [("P1", "P2"), ("P1", "P3"), ("P1", "P4"), ("P2", "P3"), ("P2", "P4"), ("P3", "P4")]
RNG = np.random.default_rng(42)


def load_json(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def bootstrap_diff_ci(diff: np.ndarray, n_boot: int = 10000) -> tuple[float, float]:
    boot_means = RNG.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def main() -> None:
    metrics_data = {p: load_json(METRICS_DIR / f"{p}_metrics.json") for p in PIPELINES}
    logs_data = {p: load_json(LOGS_DIR / f"{p}_results.json") for p in PIPELINES}

    print("=== 1. FULL 6x3 PAIRWISE WILCOXON + PAIRED DELTA 95% CI + HOLM-BONFERRONI ===")
    records = []
    for a, b in PAIRS:
        for m in METRICS:
            xa = np.array([float(r[m]) for r in metrics_data[a]])
            xb = np.array([float(r[m]) for r in metrics_data[b]])
            diff = xb - xa
            lo, hi = bootstrap_diff_ci(diff)
            zero_frac = float(np.mean(np.isclose(diff, 0.0)))
            if np.allclose(diff, 0.0):
                pval = 1.0
            else:
                _, pval = wilcoxon(xa, xb)
            records.append(
                {
                    "pair": f"{a} vs {b}",
                    "metric": m,
                    "delta": float(diff.mean()),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "zero_frac": zero_frac,
                    "p_raw": float(pval),
                }
            )

    adj_pvals = holm_bonferroni([r["p_raw"] for r in records])
    for r, p_adj in zip(records, adj_pvals):
        sig_raw = "*" if r["p_raw"] < 0.05 else "ns"
        sig_holm = "*HOLM*" if p_adj < 0.05 else "ns"
        print(
            f"{r['pair']:8s} | {r['metric']:18s} | delta={r['delta']:+.4f} "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | ties={r['zero_frac']*100:4.1f}% | "
            f"p_raw={r['p_raw']:.4e} ({sig_raw}) | p_holm={p_adj:.4e} ({sig_holm})"
        )

    print("\n=== 2. LATENCY DISTRIBUTION (MEAN±SD, MEDIAN, IQR, P95) ===")
    e2e_arrays = {}
    for p in PIPELINES:
        rows = logs_data[p]
        ret = np.array([float(r["retrieval_latency_ms"]) for r in rows])
        gen = np.array([float(r["generation_latency_ms"]) for r in rows])
        e2e = ret + gen
        e2e_arrays[p] = e2e
        print(
            f"{p} CPU_Ret: mean={ret.mean():.1f}±{ret.std(ddof=1):.1f}, "
            f"med={np.median(ret):.1f}, p95={np.percentile(ret, 95):.1f} ms"
        )
        print(
            f"{p} E2E    : mean={e2e.mean():.1f}±{e2e.std(ddof=1):.1f}, "
            f"med={np.median(e2e):.1f}, IQR={np.percentile(e2e,75)-np.percentile(e2e,25):.1f}, "
            f"p95={np.percentile(e2e, 95):.1f} ms"
        )

    print("\n=== 3. PAIRED WILCOXON ON END-TO-END LATENCY ===")
    for a, b in PAIRS:
        _, pval = wilcoxon(e2e_arrays[a], e2e_arrays[b])
        diff = e2e_arrays[b] - e2e_arrays[a]
        print(f"{a} vs {b} E2E: mean_diff={diff.mean():+.1f} ms, med_diff={np.median(diff):+.1f} ms, p={pval:.4e}")

    print("\n=== 4. PACKAGE VERSIONS & CODE IMPLEMENTATION DETAILS ===")
    for pkg in ["torch", "sentence-transformers", "transformers", "rank-bm25", "datasets", "google-genai", "psutil", "scipy"]:
        try:
            print(f"pkg {pkg}: {importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"pkg {pkg}: not installed")

    for src_file in sorted((ROOT_DIR / "src").glob("*.py")):
        if src_file.name in {"holistic_audit.py", "statistical_audit.py", "plot_results.py"}:
            continue
        print(f"\n--- FILE: {src_file.name} ---")
        print(src_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()