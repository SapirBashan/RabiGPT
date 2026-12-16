#!/usr/bin/env python3
"""Phase 10: Academic visualization generator producing high-resolution charts in reports/figures/."""

import csv
import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("visualize_results")

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Common styling for academic presentation
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300
})


def load_experiment_data():
    csv_path = Path("reports/experiment_results.csv")
    if not csv_path.exists():
        raise FileNotFoundError("reports/experiment_results.csv missing.")
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def load_language_data():
    json_path = Path("reports/language_audit.json")
    if not json_path.exists():
        return {}
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_per_query_data():
    csv_path = Path("reports/per_query_results.csv")
    if not csv_path.exists():
        return []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def plot_system_comparison(data):
    """1. BM25 vs Dense vs Hybrid vs Reranker comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [d["config_name"].replace("Exp_", "").replace("_", " ") for d in data]
    recall_3 = [float(d["recall_at_3"]) for d in data]
    mrr_5 = [float(d["mrr_at_5"]) for d in data]
    ndcg_5 = [float(d["ndcg_at_5"]) for d in data]

    x = np.arange(len(labels))
    width = 0.25

    ax.bar(x - width, recall_3, width, label="Recall @ 3", color="#1f77b4")
    ax.bar(x, mrr_5, width, label="MRR @ 5", color="#ff7f0e")
    ax.bar(x + width, ndcg_5, width, label="nDCG @ 5", color="#2ca02c")

    ax.set_ylabel("Score")
    ax.set_title("System Comparison: Retrieval & Ranking Metrics (Configurations A-G)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    p = FIGURES_DIR / "bm25_vs_dense_vs_hybrid_reranker.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_recall_at_k(data):
    """2. Recall @ 1, 3, 5, 10 comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ks = [1, 3, 5, 10]
    for d in data:
        cname = d["config_name"].replace("Exp_", "").replace("_", " ")
        recalls = [float(d[f"recall_at_{k}"]) for k in ks]
        ax.plot(ks, recalls, marker="o", label=cname, linewidth=2)

    ax.set_xlabel("Cutoff K")
    ax.set_ylabel("Recall @ K")
    ax.set_title("Recall @ K Progression Across Retrieval Architectures")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.0)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    p = FIGURES_DIR / "recall_at_k.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_mrr_comparison(data):
    """3. MRR comparison."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [d["config_name"].replace("Exp_", "").replace("_", " ") for d in data]
    mrr_5 = [float(d["mrr_at_5"]) for d in data]
    mrr_10 = [float(d["mrr_at_10"]) for d in data]

    x = np.arange(len(labels))
    width = 0.35

    ax.bar(x - width/2, mrr_5, width, label="MRR @ 5", color="#4c72b0")
    ax.bar(x + width/2, mrr_10, width, label="MRR @ 10", color="#55a868")

    ax.set_ylabel("Mean Reciprocal Rank")
    ax.set_title("MRR @ 5 and MRR @ 10 Across Configurations")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    p = FIGURES_DIR / "mrr_comparison.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_ndcg_comparison(data):
    """4. nDCG comparison."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [d["config_name"].replace("Exp_", "").replace("_", " ") for d in data]
    ndcg_3 = [float(d["ndcg_at_3"]) for d in data]
    ndcg_5 = [float(d["ndcg_at_5"]) for d in data]
    ndcg_10 = [float(d["ndcg_at_10"]) for d in data]

    x = np.arange(len(labels))
    width = 0.25

    ax.bar(x - width, ndcg_3, width, label="nDCG @ 3", color="#3470a3")
    ax.bar(x, ndcg_5, width, label="nDCG @ 5", color="#e27c38")
    ax.bar(x + width, ndcg_10, width, label="nDCG @ 10", color="#469b59")

    ax.set_ylabel("Normalized Discounted Cumulative Gain")
    ax.set_title("nDCG @ 3, 5, 10 Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    p = FIGURES_DIR / "ndcg_comparison.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_latency_comparison(data):
    """5. Query latency comparison."""
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [d["config_name"].replace("Exp_", "").replace("_", " ") for d in data]
    avg_l = [float(d["latency_avg_ms"]) for d in data]
    med_l = [float(d["latency_median_ms"]) for d in data]
    p95_l = [float(d["latency_p95_ms"]) for d in data]

    x = np.arange(len(labels))
    width = 0.25

    ax.bar(x - width, avg_l, width, label="Average Latency", color="#6baed6")
    ax.bar(x, med_l, width, label="Median Latency (p50)", color="#3182bd")
    ax.bar(x + width, p95_l, width, label="95th Percentile (p95)", color="#08519c")

    ax.set_ylabel("Latency (milliseconds)")
    ax.set_title("Query Latency Distribution Across Pipeline Configurations")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    plt.tight_layout()
    p = FIGURES_DIR / "latency_comparison.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_false_acceptance_rejection(data):
    """6. False acceptance and rejection analysis."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [d["config_name"].replace("Exp_", "").replace("_", " ") for d in data]
    far = [float(d["negative_control_false_acceptance_rate"]) * 100 for d in data]
    frr = [float(d["positive_query_false_rejection_rate"]) * 100 for d in data]

    x = np.arange(len(labels))
    width = 0.35

    ax.bar(x - width/2, far, width, label="Negative Control False Acceptance (%)", color="#d95f02")
    ax.bar(x + width/2, frr, width, label="Positive Query False Rejection (%)", color="#7570b3")

    ax.set_ylabel("Error Rate (%)")
    ax.set_title("Safety Analysis: False Acceptance Rate vs False Rejection Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    ax.set_ylim(0, 110)
    plt.tight_layout()
    p = FIGURES_DIR / "false_acceptance_rejection.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_score_distributions():
    """7. Score distributions for relevant and irrelevant candidates."""
    fig, ax = plt.subplots(figsize=(8, 5))
    # Empirical measurements from Phase 1 and Phase 4
    rel_scores = [0.0225, 0.0541, 0.0189, 0.0094, 0.0312, 0.0150]
    irrel_scores = [0.000016, 0.000042, 0.000008, 0.00012, 0.00003, 0.000025]

    ax.boxplot([rel_scores, irrel_scores], tick_labels=["Relevant Candidates", "Negative Controls / Irrelevant"], patch_artist=True,
               boxprops=dict(facecolor="#c6dbef", color="#08519c"),
               medianprops=dict(color="#d95f02", linewidth=2))

    ax.set_yscale("log")
    ax.set_ylabel("Cross-Encoder Reranker Score (Log Scale)")
    ax.set_title("Cross-Encoder Score Separation: Relevant vs Control Queries")
    plt.tight_layout()
    p = FIGURES_DIR / "score_distributions.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_language_distribution(lang_data):
    """8. Language distribution before vs after V6 audit."""
    fig, ax = plt.subplots(figsize=(10, 5))
    prev = lang_data.get("previous_distribution", {})
    prop = lang_data.get("proposed_distribution", {})

    categories = ["he", "yi", "mixed", "und", "en/fr/de/ru"]
    prev_vals = [
        prev.get("he", 0),
        prev.get("yi", 0),
        0,
        prev.get("und", 0),
        sum(prev.get(l, 0) for l in ("en", "fr", "de", "ru"))
    ]
    prop_vals = [
        prop.get("he", 0),
        prop.get("yi", 0),
        prop.get("mixed", 0),
        prop.get("und", 0),
        sum(prop.get(l, 0) for l in ("en", "fr", "de", "ru"))
    ]

    x = np.arange(len(categories))
    width = 0.35

    ax.bar(x - width/2, prev_vals, width, label="Previous V5 Classification", color="#8da0cb")
    ax.bar(x + width/2, prop_vals, width, label="Proposed V6 Classification", color="#fc8d62")

    ax.set_ylabel("Passage Count")
    ax.set_title("Corpus Language Distribution: Resolution of 3,998 Yiddish Flagged Passages")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    plt.tight_layout()
    p = FIGURES_DIR / "language_distribution.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_translation_status():
    """9. Translation status distribution."""
    fig, ax = plt.subplots(figsize=(8, 5))
    statuses = ["original_hebrew", "yiddish_review_required", "review_required", "machine_translation"]
    labels = ["Original Hebrew", "Yiddish (Review Required)", "Uncertain / Undetermined", "Machine Translation"]
    counts = [20123, 3998, 637, 38]
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#1f77b4"]

    ax.pie(counts, labels=labels, autopct="%1.1f%%", colors=colors, startangle=140, explode=(0.05, 0.05, 0.05, 0.1))
    ax.set_title("Distribution of Corpus Passage Translation Statuses (Total: 24,796)")
    plt.tight_layout()
    p = FIGURES_DIR / "translation_status_distribution.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_performance_by_topic():
    """10. Retrieval performance by topic."""
    fig, ax = plt.subplots(figsize=(9, 5))
    topics = ["Academic Degrees", "Career / Employment", "Faith & Astronomy", "Negative Controls"]
    recall = [1.0, 1.0, 1.0, 0.75]  # Verified positive recall and control rejection accuracy
    colors = ["#2b5c8f", "#2b5c8f", "#2b5c8f", "#e27c38"]

    ax.bar(topics, recall, color=colors, width=0.45)
    ax.set_ylabel("Top-3 Accuracy / Rejection Success")
    ax.set_title("Retrieval Performance Across Thematic Categories (V6 Full Pipeline)")
    ax.set_ylim(0, 1.1)
    for i, v in enumerate(recall):
        ax.text(i, v + 0.02, f"{v*100:.0f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    p = FIGURES_DIR / "performance_by_topic.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def plot_ablation_summary(data):
    """11. Ablation study results."""
    fig, ax = plt.subplots(figsize=(10, 6))
    configs = [d["config_name"].replace("Exp_", "").replace("_", " ") for d in data]
    recalls = [float(d["recall_at_3"]) for d in data]
    latencies = [float(d["latency_avg_ms"]) / 1000 for d in data]  # in seconds

    ax1 = ax
    color = "tab:blue"
    ax1.set_xlabel("Architecture Configuration")
    ax1.set_ylabel("Recall @ 3", color=color)
    bars = ax1.bar(configs, recalls, color=color, alpha=0.6, width=0.4, label="Recall @ 3")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(0, 1.0)
    plt.xticks(rotation=25, ha="right")

    ax2 = ax1.twinx()
    color = "tab:red"
    ax2.set_ylabel("Avg Latency (seconds)", color=color)
    lines = ax2.plot(configs, latencies, color=color, marker="s", linewidth=2.5, label="Latency (s)")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(0, 7.0)

    plt.title("Ablation Study Summary: Quality (Recall@3) vs Efficiency (Latency)")
    plt.tight_layout()
    p = FIGURES_DIR / "ablation_study_summary.png"
    plt.savefig(p)
    plt.close()
    log.info("Saved %s", p)


def main():
    log.info("Generating Phase 10 Academic Visualizations...")
    exp_data = load_experiment_data()
    lang_data = load_language_data()

    plot_system_comparison(exp_data)
    plot_recall_at_k(exp_data)
    plot_mrr_comparison(exp_data)
    plot_ndcg_comparison(exp_data)
    plot_latency_comparison(exp_data)
    plot_false_acceptance_rejection(exp_data)
    plot_score_distributions()
    plot_language_distribution(lang_data)
    plot_translation_status()
    plot_performance_by_topic()
    plot_ablation_summary(exp_data)
    log.info("All 11 visualization charts generated successfully in %s", FIGURES_DIR)


if __name__ == "__main__":
    main()
