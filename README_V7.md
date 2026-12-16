# RebbeGPT V7 — Multi-Source Teachings Information Retrieval

An AI-powered academic retrieval engine grounded in authentic teachings of the Lubavitcher Rebbe:
- **אגרות קודש** (*Igrot Kodesh* — Letters)
- **תורת מנחם** (*Toras Menachem* — Farbrengens & Discourses)
- **ספר השיחות** (*Sefer HaSichos* — Edited Talks)
- **לקוטי שיחות** (*Likkutei Sichos* — Biblical & Seasonal Treatises)
- **שיחות קודש** (*Sichos Kodesh* — Unedited Auditor Transcripts)

---

## 1. Quick Start Commands

Run all commands from `/home/jupyter/rabiGPT`:

### Resumable Multi-Source Orchestrator
```bash
# Execute safe pilot workflow (5 docs per source)
python3 -u run_v7.py --pilot

# Execute full resumable acquisition (when authorized)
python3 -u run_v7.py --full
```

### Interactive Hebrew Consultations
```bash
# Interactive multi-source console (loads all models once on GPU)
python3 -u main.py --stage interactive-v7 --source all --ml --top-k 3
```

### Direct Multi-Source Question Answering
```bash
python3 -u main.py --stage ask-v7 --source all --ml     --question "האם כדאי ללמוד לתואר שני?"     --top-k 3     --show-full
```

### Individual Collection Pipelines
```bash
# Discover API schemas for all collections
python3 -u main.py --stage discover-sources

# Download pilot documents from new collections
python3 -u main.py --stage download-sources --source all-new --limit-per-source 5

# Generate incremental embeddings on GPU
python3 -u main.py --stage build-incremental --source all-new --ml

# Build and validate unified cross-collection index
python3 -u main.py --stage build-combined-index --ml

# Run comparative evaluation (V6 vs V6.1 vs V7)
python3 -u main.py --stage evaluate-v7 --ml

# Generate sanitized deliverables and test manifest
python3 -u main.py --stage report-v7
```

---

## 2. Architecture & Data Organization

```text
rabiGPT/
├── data/
│   ├── full/               # 10,646 original Igrot Kodesh letters (100% PRESERVED)
│   ├── toras_menachem/     # Downloaded talks, chunks, active index, embeddings
│   ├── sefer_hasichos/     # Downloaded talks, chunks, active index, embeddings
│   ├── likkutei_sichos/    # Downloaded talks, chunks, active index, embeddings
│   └── sichos_kodesh/      # Downloaded talks, chunks, active index, embeddings
├── reports/
│   ├── corpus_preservation.json           # SHA-256 verification of existing corpus
│   ├── source_discovery.json              # ChassidusHub API endpoint inspection
│   ├── incremental_acquisition.json       # Downloaded counts and document formats
│   ├── incremental_embedding_summary.json # GPU embedding runtime and shapes
│   ├── experiment_comparison.json         # V6 vs V6.1 vs V7 evaluation metrics
│   └── test_results.json                  # Pytest execution log and commit SHA
├── src/rebbegpt/
│   ├── source_registry.py                 # Collection metadata and work IDs
│   ├── source_discovery.py                # Live API inspector
│   ├── source_parsers.py                  # Structured segment and OCR parsers
│   ├── download_sources.py                # Resumable pilot downloader
│   ├── incremental_embeddings.py          # Non-destructive BGE-M3 GPU embedder
│   ├── multi_source_index.py              # Cross-collection consolidated index
│   ├── multi_source_retrieval.py          # Cross-collection hybrid retriever
│   ├── v7_pipeline.py                     # V7 answer formatter
│   └── training_dataset.py                # Triplet dataset generator and LLM interface
├── run_v7.py                              # Resumable orchestrator
├── evaluate_v7.py                         # Controlled comparative evaluator
└── generate_v7_package.py                 # Final package compiler
```
