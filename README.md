# RebbeGPT Python

A terminal-based pipeline for studying Igrot Kodesh. The source is the ChassidusHub API work `rh-v460k9ex`. There is no notebook state, no generated demonstration corpus and no API key required by the client. The first run is deliberately small. Every download, cache hit, important stage, and error is printed. A log is saved locally.

## Quick start (JupyterLab Terminal)

Upload `RebbeGPT_Python.zip` to your JupyterLab workspace. Open a Terminal using the Launcher, navigate to the uploaded ZIP folder, and run:

```bash
unzip RebbeGPT_Python.zip
cd RebbeGPT_Python
python3 -u main.py --stage test
python3 -u main.py
```

Run the test with no network or pip dependencies. The second command that invokes main does the following using the Python standard library alone:

- Fetches catalog pages until the five pilot letters (volume I, letters 1, 2, 19, 25, 61) are found.
- Downloads each linked HTML article and preserves the original HTML and verified source IDs.
- Separates the letter, published translation when clearly marked, and editor's notes.
- Constructs passages, performs conservative language identification and BM25 keyword retrieval.
- Runs a tiny benchmark and prints source excerpts. Saves an HTML result and a diagnostics JSON.

No fake example letters are inserted into the real corpus. If the server or catalog fails, the run reports an error. Retry the same command to use successfully saved files and catalog checkpoints. Pilot and full data directories are separate.

## Neural translation and hybrid search

After the pilot downloads and parses successfully, use:

```bash
python3 -u main.py --stage build --ml
```

This creates a dedicated virtual environment under this folder and installs the pinned ML stack into it, checking imports. The host kernel's NumPy and scikit-learn stay unchanged. Use Python 3.11 or 3.12 on your Linux machine. PyTorch selects CUDA when available and otherwise uses CPU. The installation and model downloads may require several GB and take time. The versions are selected for a NumPy 1.x compatible stack; live installation on your cloud machine still needs verification. If the environment cannot be created, first check `python3 -m venv --help` and your free disk space.

The neural build detects languages with langdetect plus Yiddish signals, translates supported foreign-language passages with M2M100, and creates BGE-M3 embeddings with cached NumPy shards. Hebrew originals are preserved. Yiddish and uncertain languages are marked for review instead of receiving unreliable machine translations. Published translations may appear at full-letter level when paragraph alignment is unknown. Machine translations are not certified accurate. The automatic language identification can make errors, particularly on historical mixed-language and short passages.

Run new questions without redownloading:

```bash
python3 -u main.py --stage ask --ml --question "האם כדאי ללמוד לתואר שני?" --show-full
python3 -u main.py --stage show --volume 1 --letter 19
```

For keyword-only search omit `--ml`. Use `--show-full` to display entire retrieved letters with translations and notes. The response is a retrieval result with source references, and relevance needs verification. No generative LLM is integrated.

## Download the full available corpus

If your access terms permit bulk acquisition, storage, translation and indexing:

```bash
python3 -u main.py --mode full --stage download
python3 -u main.py --mode full --stage build --ml
python3 -u main.py --mode full --stage ask --ml --question "איך לבחור מקצוע?" --show-full
```

The earlier catalog had 11,059 entries, including 10,646 text URLs. The actual API count is reported each run. Missing text links are recorded separately. Downloads are sequential, checkpointed, and throttled. A 401/403/429 stops acquisition if it persists. Allow hours for a large build and monitor available disk space. Do not start two builds against the same mode simultaneously. Preserve existing data during retries.

## Tests and diagnostic file

Run this even if an earlier stage failed:

```bash
python3 -u main.py --stage test
```

After a full build, add `--mode full`. You can also run `python3 test_project.py --mode pilot` directly. The tests use isolated temporary fixtures and verify pagination, resume, file integrity, parsing, Yiddish review, and quotation retrieval. Real corpus files are independently inspected if present.

Send **RebbeGPT_report.json** back into ChatGPT. It contains no original letter bodies, translated passages or user questions. It contains the last run stage, aggregate coverage, language/translation statistics, environment versions where available, starter retrieval metrics and test results. The tiny benchmark in `questions.json` is illustrative. Add manually reviewed question/ID pairs before drawing research conclusions from Recall@5 and MRR@5.

The full terminal output is also saved under `logs/`. Before sharing a log, inspect it for text and paths that you wish to keep private.

### Translation review

Open `data/pilot/review.csv` using UTF-8. Fill `reviewed_hebrew` and `reviewer` for each passage and rerun the build. Reviews are matched by chunk ID and content hash. Keep the original unchanged. To override language classification, create `data/pilot/language_overrides.json` as a mapping from chunk ID to an object containing `language` and the exact `content_hash` (both appear in `chunks.jsonl`). Rerun the build after editing. Use the corresponding full-mode directory for the full corpus. The reviewed translations remain local.

## Files

| File | Purpose |
|---|---|
| main.py | CLI and orchestration |
| config.py | URLs, models and thresholds |
| download.py | Catalog, API retrieval and HTML parsing |
| language.py | Chunking, language detection and human review |
| search.py | BM25, hybrid ranking, quote checks and HTML output |
| ml_worker.py | Neural translation and dense embeddings |
| environment.py | Isolated ML dependencies |
| requirements-ml.txt | Pinned dependency versions |
| evaluation.py / questions.json | Starter retrieval evaluation |
| checks.py / test_project.py | Independent diagnostics and regression tests |
| utils.py | Logging, hashing, and atomic writes |

Local outputs: `data/<mode>/catalog.json`, `html/`, `letters/`, `originals.jsonl`, `chunks.jsonl`, `translations/`, `embeddings/`, `review.csv`, `evaluation.json`, `last_answer.html`. Actual letter texts and translations should stay private unless sharing is authorized.

For command options run `python3 main.py --help`.
