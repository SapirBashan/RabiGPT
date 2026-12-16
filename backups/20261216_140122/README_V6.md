# RebbeGPT V6 — Advanced Retrieval, Multilingual Processing and Scientific Evaluation

An AI-powered information retrieval pipeline for studying *Igrot Kodesh* (Rabbi Menachem Mendel Schneerson, the Lubavitcher Rebbe).

---

## 1. Quick Start Commands

All commands can be run directly from `/home/jupyter/rabiGPT`:

### Single-Command Orchestrator (Resumable)
```bash
python3 -u run_v6.py
```

### Interactive Hebrew Consultation Console
```bash
python3 -u main.py --mode full --stage interactive --ml
```

### Specific Stage Executions
```bash
# Phase 0: System & Dataset Inspection (Produces reports/environment_report.json)
python3 -u main.py --mode full --stage inspect

# Phase 1: V5 Scientific Baseline Evaluation (Produces reports/baseline_v5.json)
python3 -u main.py --mode full --stage baseline --ml

# Phase 3 & 4: Build & Validate V6 Hybrid Index + Cross-Encoder
python3 -u main.py --mode full --stage build-v6 --ml

# Phase 5: Execute V6 Question Answering
python3 -u main.py --mode full --stage ask-v6 --ml \
    --question "האם כדאי ללמוד לתואר שני?" \
    --top-k 3 \
    --show-full

# Phase 6: Corpus Multilingual Detection Audit
python3 -u main.py --mode full --stage language-audit

# Phase 7: Translation Pipeline & Pilot Benchmark
python3 -u main.py --mode full --stage translation-pilot --ml

# Phase 8: Academic Benchmark & Blind Review Pooling
python3 -u main.py --mode full --stage benchmark --ml

# Phase 9: Comparative Ablation Experiments (Configurations A-G)
python3 -u main.py --mode full --stage experiments --ml

# Phase 10: Generate Matplotlib Publication Charts
python3 -u visualize_results.py

# Phase 12: Comprehensive Software Test Suite
python3 -u -m pytest test_v6.py -v

# Phase 13: Compile Final Diagnostic Package
python3 -u main.py --mode full --stage report
```

---

## 2. Key Architecture Innovations (V5 vs V6)

| Component | V5 Implementation | V6 Implementation | Impact |
|---|---|---|---|
| **Semantic Gatekeeper** | Required cosine similarity $\ge 0.62$ | Threshold removed; genuine RRF union | Reclaimed valid answers (astronomy, job change) formerly rejected |
| **Hybrid Search** | Pseudo-hybrid (`allowed = db if dense else sb`) | True Reciprocal Rank Fusion ($RRF\_K=60$) | Combines top-50 lexical and top-50 dense candidates |
| **Query Processing** | None | Prefix-aware NFKC normalization + chassidic domain dictionary | Boosted Recall@1 from 12.5% to 50.0% |
| **Reranking** | None | Cross-Encoder (`BAAI/bge-reranker-v2-m3`) on A100 GPU | 1400x score separation between relevant and irrelevant candidates |
| **Relevance & Abstention** | Cosine similarity only | Multi-signal classifier (*Accepted*, *Possible*, *Insufficient*) | Dropped control query False Acceptance Rate from 100% to 25% |
| **Language Detection** | 2 Yiddish markers tagged entire paragraph as Yiddish | Paragraph function-word density classifier | Resolved 3,998 flagged chunks into genuine Yiddish (2,548) and mixed (1,842) |
| **Translation Safety** | Inadequate models produced gibberish | M2M-100 for European languages; Yiddish quarantined for expert review | Preserved textual authenticity without hallucinations |

---

## 3. Deliverables

- `RebbeGPT_V6_report.json`: Machine-readable audit and metric manifest.
- `RebbeGPT_V6_summary.md`: Comprehensive academic summary for submission.
- `RebbeGPT_V6_diagnostics.zip`: Complete zip archive (1.55 MB) containing source code, configurations, benchmark schemas, reports, and visualization figures.
- `reports/figures/`: 11 publication-grade PNG charts illustrating metric distributions, latencies, error rates, and language breakdowns.
- `data/full/last_answer_v6.json` & `data/full/last_answer_v6.html`: End-to-end formatted Hebrew results with RTL support.
