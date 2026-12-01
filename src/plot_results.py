"""Create publication-quality accuracy, latency, and Pareto figures with 95% CIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import seaborn as sns

from config import LOGS_DIR, METRICS_DIR, PLOTS_DIR

PIPELINES = ["P1", "P2", "P3", "P4"]
ACCURACY_METRICS = [
    "HitRate@3",
    "MRR@3",
    "Context_Precision",
    "Faithfulness",
    "Answer_Relevance",
]


def _read_json(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array in {path}.")
    return value


def _load_metric_data() -> pd.DataFrame:
    frames = []
    for name in PIPELINES:
        path = METRICS_DIR / f"{name}_metrics.json"
        frame = pd.DataFrame(_read_json(path))
        frame["pipeline"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _save_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_results() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    metrics = _load_metric_data()

    # Figure 1: Accuracy Comparison with bounded 95% Bootstrap CIs
    accuracy = metrics.melt(
        id_vars="pipeline",
        value_vars=ACCURACY_METRICS,
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(12, 5.8))
    sns.barplot(
        data=accuracy,
        x="Metric",
        y="Score",
        hue="pipeline",
        hue_order=PIPELINES,
        errorbar=("ci", 95),
        n_boot=2000,
        seed=42,
        capsize=0.05,
        palette="colorblind",
    )
    plt.ylim(0, 1.14)
    plt.yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    plt.ylabel("Score (Mean with 95% Bootstrap CI)")
    plt.xlabel("")
    plt.title("Retrieval Ranking and RAG Answer Quality Across Ablations")
    plt.legend(title="Pipeline", frameon=True, loc="upper center", ncol=4)
    _save_figure("fig1_accuracy_comparison.png")

    # Figure 2: Two-panel Latency Breakdown
    rows: list[dict[str, Any]] = []
    for name in PIPELINES:
        for record in _read_json(LOGS_DIR / f"{name}_results.json"):
            retrieval = float(record["retrieval_latency_ms"])
            reranking = float(record.get("reranking_latency_ms", 0.0))
            generation = float(record["generation_latency_ms"])
            rows.append(
                {
                    "pipeline": name,
                    "Base Retrieval (CPU)": max(0.0, retrieval - reranking),
                    "Neural Reranking (CPU)": reranking,
                    "LLM Generation (Cloud API)": generation,
                }
            )
    lat_df = pd.DataFrame(rows).groupby("pipeline", as_index=False).mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    palette = sns.color_palette("deep", 3)

    ax1.bar(lat_df["pipeline"], lat_df["Base Retrieval (CPU)"], label="Base Retrieval (CPU)", color=palette[0])
    ax1.bar(
        lat_df["pipeline"],
        lat_df["Neural Reranking (CPU)"],
        bottom=lat_df["Base Retrieval (CPU)"],
        label="Neural Reranking (CPU)",
        color=palette[2],
    )
    for idx, row in lat_df.iterrows():
        total_cpu = row["Base Retrieval (CPU)"] + row["Neural Reranking (CPU)"]
        ax1.text(idx, total_cpu + 16, f"{total_cpu:.1f} ms", ha="center", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, lat_df["Base Retrieval (CPU)"].add(lat_df["Neural Reranking (CPU)"]).max() * 1.16)
    ax1.set_xlabel("Pipeline")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("(a) Local CPU Retrieval & Reranking Latency")
    ax1.legend(frameon=True, loc="upper left")

    cpu_total = lat_df["Base Retrieval (CPU)"] + lat_df["Neural Reranking (CPU)"]
    ax2.bar(lat_df["pipeline"], cpu_total, label="Total CPU (Retrieval + Reranking)", color=palette[0])
    ax2.bar(
        lat_df["pipeline"],
        lat_df["LLM Generation (Cloud API)"],
        bottom=cpu_total,
        label="LLM Generation (Cloud API)",
        color=palette[1],
    )
    for idx, row in lat_df.iterrows():
        e2e = cpu_total.iloc[idx] + row["LLM Generation (Cloud API)"]
        ax2.text(idx, e2e + 55, f"{e2e:.0f} ms", ha="center", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, (cpu_total + lat_df["LLM Generation (Cloud API)"]).max() * 1.18)
    ax2.set_xlabel("Pipeline")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("(b) End-to-End Pipeline Latency")
    ax2.legend(frameon=True, loc="upper left")

    plt.suptitle("Mean Latency Breakdown Across RAG Ablation Pipelines", fontsize=13, y=1.02)
    _save_figure("fig2_latency_breakdown.png")

    # Figure 3: Clean Pareto Trade-off Plot (Context Precision & Answer Relevance vs CPU Latency)
    quality = metrics.groupby("pipeline", as_index=False).agg(
        precision=("Context_Precision", "mean"),
        relevance=("Answer_Relevance", "mean"),
        retrieval_latency=("retrieval_latency_ms", "mean"),
        ram=("ram_usage_mb", "mean"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
    c_palette = sns.color_palette("colorblind", len(PIPELINES))
    color_map = dict(zip(PIPELINES, c_palette))

    offsets = {
        "P1": (-6, 12),
        "P2": (18, -22),
        "P3": (12, 12),
        "P4": (-10, 12),
    }

    for ax, metric, title in [
        (ax1, "precision", "Context Precision vs. CPU Retrieval Latency"),
        (ax2, "relevance", "Answer Relevance vs. CPU Retrieval Latency"),
    ]:
        for _, row in quality.iterrows():
            p = row["pipeline"]
            ax.scatter(
                row["retrieval_latency"],
                row[metric],
                s=row["ram"] * 0.35,
                color=color_map[p],
                alpha=0.88,
                edgecolors="black",
                linewidth=1.2,
                label=f"{p} ({row['ram']:.0f} MB)",
                zorder=3,
            )
            dx, dy = offsets[p]
            ax.annotate(
                f"{p} ({row['retrieval_latency']:.1f} ms, {row[metric]:.3f})",
                (row["retrieval_latency"], row[metric]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

        ordered = quality.sort_values("retrieval_latency")
        best_so_far = -float("inf")
        fx, fy = [], []
        for _, row in ordered.iterrows():
            if float(row[metric]) > best_so_far:
                best_so_far = float(row[metric])
                fx.append(float(row["retrieval_latency"]))
                fy.append(float(row[metric]))
        ax.plot(fx, fy, linestyle="--", color="gray", linewidth=1.3, label="Pareto frontier", zorder=2)

        ax.set_xscale("log")
        ax.set_xlim(18, 950)
        ticks = [20, 30, 50, 100, 200, 500, 800]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())

        min_y = max(0.0, quality[metric].min() - 0.05)
        max_y = min(1.0, quality[metric].max() + 0.06)
        ax.set_ylim(min_y, max_y)
        ax.set_xlabel("CPU Retrieval Latency (ms, log scale)")
        ax.set_ylabel(title.split(" vs.")[0])
        ax.set_title(title)
        ax.grid(True, which="major", linestyle=":", alpha=0.6)
        ax.legend(title="Pipeline (Mean RSS)", frameon=True, loc="lower right", fontsize=8.5)

    plt.suptitle("Quality–CPU Latency Trade-off (Marker Area = Process RSS Memory)", fontsize=13, y=1.02)
    _save_figure("fig3_pareto_tradeoff.png")
    print(f"Saved updated 300 DPI figures to {PLOTS_DIR}")


if __name__ == "__main__":
    plot_results()