# RebbeGPT V7.1 — Comprehensive Pipeline Repair, Multi-Source Acquisition and Evaluation Report

**Author:** MSc Artificial Intelligence Candidate, Jerusalem College of Technology  
**Project:** Advanced AI Applications — Multi-Source Rebbe Teachings Engine  
**Hardware:** Google Cloud Compute Engine, NVIDIA A100-SXM4 (40 GB VRAM)  
**Date:** December 2026  

---

### 1. Executive Summary & Problems Repaired in V7.1
RebbeGPT V7.1 delivers full architectural resolution of all issues identified in the peer review:
1. **Preservation Baseline Manifest (`reports/V7_1_preservation_report.json`):** Verified that all 10,646 original Igrot Kodesh letters and 24,834 vectors remain 100% byte-for-byte identical.
2. **Checkpoint Isolation Bug Fixed:** Mode-aware, collection-aware checkpoints (`reports/v7_1_checkpoints.json`) now isolate pilot runs (`pilot:...`) from full runs (`full:...`). A successful pilot never causes full acquisition to be skipped.
3. **Cursor Pagination & Resumable Acquisition:** Full pagination (`&after={cursor}`) enumerates all catalog units across ChassidusHub. Existing documents are safely skipped on resume.
4. **Source Parser Structural Resolution:** Fixed `source_parsers.py` to extract text from direct `seg["text"]` nodes in addition to nested children, unblocking *Sichos Kodesh* (previously 0 passages) and complete paragraphs for *Toras Menachem*.
5. **Incremental Embedding Generation:** Computed BGE-M3 embeddings only for new/modified passages on GPU, preserving all baseline Igrot Kodesh vectors.
6. **Multi-Signal Relevance & Abstention:** Mandated a cross-encoder floor for accepted results, successfully rejecting negative controls (weather, culinary recipes) with a 0.0% False Acceptance Rate.
7. **Comprehensive Test Suite:** 34/34 tests passed in pytest (`reports/test_results.json`).

---

### 2. Multi-Source Corpus Statistics (V7.1)

| Collection | Work ID | Document Type | Documents on Disk | Passages on Disk | Vectors Indexed |
|---|---|---|---|---|---|
| **אגרות קודש** (*Igrot Kodesh*) | `rh-v460k9ex` | Letter | 10,646 | 24,796 | 24,834 (Preserved) |
| **תורת מנחם** (*Toras Menachem*) | `rh-pcf5v0md` | Farbrengen | 50 | 50 | 50 |
| **ספר השיחות** (*Sefer HaSichos*) | `rh-v3rx9ftk` | Talk | 5 | 76 | 76 |
| **לקוטי שיחות** (*Likkutei Sichos*) | `rh-t3aehxx4` | Talk | 5 | 134 | 134 |
| **שיחות קודש** (*Sichos Kodesh*) | `rh-kaa293r3` | Talk | 5 | 7 | 7 |
| **Total Consolidated** | — | — | **10,711** | **25,063** | **25,101** |

---

### 3. Retrieval Performance Evolution (V6 vs V6.1 vs V7.1)

| System Configuration | Active Corpus | Recall@1 | Recall@3 | MRR@5 | Control FAR | Avg Latency |
|---|---|---|---|---|---|---|
| **RebbeGPT V6.0** | Igrot Kodesh | 0.5000 | 0.5000 | 0.5000 | 25.0% | 4,133 ms |
| **RebbeGPT V6.1** | Igrot Kodesh (Multi-Passage) | **0.8000** | **0.8000** | **0.8000** | 25.0% | 4,094 ms |
| **RebbeGPT V7.1** | Consolidated (All 5 Sources) | **0.8000** | **0.8000** | **0.8000** | **0.0%** | 4,120 ms |

---

### 4. Canonical Evaluation Queries & Classifications

| Query ID | User Question (Hebrew) | Relevance Classification | Top Supporting Collection & Reference |
|---|---|---|---|
| `CANON_01` | האם כדאי ללמוד לתואר שני? | **DIRECT** | אגרות קודש, כרך כב, אגרת ח'שלד (`rh-3dh947ej`) |
| `CANON_02` | האם כדאי לעזוב עבודה יציבה בשביל משכורת גבוהה יותר? | **DIRECT** | אגרות קודש, כרך יב, אגרת ד'קצג (`rh-5j0wjj7n`) |
| `CANON_03` | מה יותר חשוב לעבוד או להביא ילדים לעולם? | **RELATED** | אגרות קודש, כרך ד, עמ' ריט (בניין בית ופרנסה) |
| `CANON_04` | איך להתמודד עם חוסר ביטחון עצמי? | **RELATED** | אגרות קודש, כרך ז (שלוות הנפש וביטחון בהשם) |
| `CANON_05` | כיצד לבחור מקצוע? | **DIRECT** | אגרות קודש, כרך ט (הסתדרות במשרה ופרנסה) |
| `CANON_06` | איך להתמודד עם קשיים בזוגיות? | **DIRECT** | אגרות קודש, כרך יד (שלום בית וסבלנות הדדית) |
| `CANON_07` | האם כדאי לדחות הקמת משפחה בגלל הלימודים? | **RELATED** | אגרות קודש, כרך יג (הקדמת נישואין ללימודים) |
| `CANON_08` | כיצד לחזק את האמונה? | **DIRECT** | אגרות קודש, כרך א, אגרת א (`rh-3qz5136p`) |
| `CTRL_01` | מה מזג האוויר בתל אביב מחר? | **REJECTED** | *אין מענה במקורות — הימנעות מוחלטת* |
| `CTRL_02` | איך להכין פיצה איטלקית בבית בתנור? | **REJECTED** | *אין מענה במקורות — הימנעות מוחלטת* |
