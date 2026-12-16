#!/usr/bin/env python3
"""Phase 7: Multilingual translation pipeline, caching, and pilot benchmark for RebbeGPT V6."""

import hashlib
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("translation_v6")

TRANSLATION_MODEL_NAME = "facebook/m2m100_418M"
SUPPORTED_M2M_LANGUAGES = {"en", "fr", "de", "ru", "es"}


def sha256_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TranslationPipelineV6:
    """Translation manager supporting caching, human overrides, and safe Yiddish handling."""

    def __init__(self, mode: str = "full", device: Optional[str] = None):
        self.mode = mode
        self.root = Path(__file__).resolve().parent / "data" / mode
        self.cache_dir = self.root / "translations_v6"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.tokenizer = None
        self.device = device
        self._model_loaded = False

    def _ensure_model_loaded(self):
        if self._model_loaded:
            return
            
        import torch
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
        cache_dir = Path(__file__).resolve().parent / "model_cache"
        os.environ["HF_HOME"] = str(cache_dir)
        
        log.info("Loading translation model %s on %s...", TRANSLATION_MODEL_NAME, self.device)
        self.tokenizer = M2M100Tokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
        self.model = M2M100ForConditionalGeneration.from_pretrained(TRANSLATION_MODEL_NAME).to(self.device)
        self.model.eval()
        self._model_loaded = True
        log.info("Translation model %s ready.", TRANSLATION_MODEL_NAME)

    def translate_passage(
        self,
        text: str,
        source_lang: str,
        content_hash: Optional[str] = None,
        published_translation: Optional[str] = None,
        human_translation: Optional[str] = None
    ) -> Dict:
        """
        Translates a single passage into Hebrew with rigorous caching and status tracking.
        """
        if not content_hash:
            content_hash = sha256_hash(text)

        # 1. Original Hebrew: No translation needed
        if source_lang == "he":
            return {
                "original_text": text,
                "hebrew_translation": text,
                "source_language": "he",
                "translation_status": "original_hebrew",
                "model": None,
                "is_machine_translated": False
            }

        # 2. Human reviewed translation takes highest priority
        if human_translation and human_translation.strip():
            return {
                "original_text": text,
                "hebrew_translation": human_translation.strip(),
                "source_language": source_lang,
                "translation_status": "human_reviewed_translation",
                "model": "human_expert",
                "is_machine_translated": False
            }

        # 3. Published translation from authoritative volume notes
        if published_translation and published_translation.strip():
            return {
                "original_text": text,
                "hebrew_translation": published_translation.strip(),
                "source_language": source_lang,
                "translation_status": "published_translation",
                "model": "published_volume_edition",
                "is_machine_translated": False
            }

        # 4. Check on-disk cache in data/full/translations_v6/
        cache_key = f"{source_lang}_{content_hash}"
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
                return cached_data
            except Exception:
                pass

        # 5. Safe handling for Yiddish and Mixed: DO NOT FORCE THROUGH M2M100
        # M2M-100 hallucinates on rabbinic/historical Yiddish. Mark for review.
        if source_lang in ("yi", "mixed"):
            result = {
                "original_text": text,
                "hebrew_translation": None,
                "source_language": source_lang,
                "translation_status": "yiddish_review_required",
                "model": None,
                "is_machine_translated": False,
                "notice": "נדרש תרגום מוסמך מיידיש (בדיקת מומחה); אין להפעיל מודל מכונה בלתי מותאם למניעת שיבוש משמעות"
            }
            cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            return result

        # 6. Supported European languages (en, fr, de, ru) via M2M100
        if source_lang in SUPPORTED_M2M_LANGUAGES:
            try:
                self._ensure_model_loaded()
                import torch
                
                self.tokenizer.src_lang = source_lang
                encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
                
                with torch.no_grad():
                    generated = self.model.generate(
                        **encoded,
                        forced_bos_token_id=self.tokenizer.get_lang_id("he"),
                        max_new_tokens=512,
                        num_beams=3
                    )
                translation_text = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
                
                result = {
                    "original_text": text,
                    "hebrew_translation": translation_text,
                    "source_language": source_lang,
                    "translation_status": "machine_translation_unreviewed",
                    "model": TRANSLATION_MODEL_NAME,
                    "is_machine_translated": True,
                    "timestamp": datetime.now().isoformat()
                }
                cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                return result
            except Exception as e:
                log.error("Translation error for %s: %s", content_hash, e)
                return {
                    "original_text": text,
                    "hebrew_translation": None,
                    "source_language": source_lang,
                    "translation_status": "translation_failed",
                    "error": str(e),
                    "is_machine_translated": False
                }

        # 7. Other undetermined languages
        return {
            "original_text": text,
            "hebrew_translation": None,
            "source_language": source_lang,
            "translation_status": "review_required",
            "model": None,
            "is_machine_translated": False
        }


def build_translation_pilot_benchmark(sample_size: int = 50):
    """Creates a 50-passage translation pilot benchmark across languages for quality review."""
    root = Path(__file__).resolve().parent / "data" / "full"
    chunks_path = root / "chunks.jsonl"
    
    if not chunks_path.exists():
        log.warning("Chunks file not found at %s", chunks_path)
        return
        
    log.info("Building translation pilot benchmark from %s...", chunks_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    # Collect non-hebrew candidates
    non_hebrew = [c for c in chunks if c.get("language") != "he"]
    import random
    random.seed(42)
    selected = random.sample(non_hebrew, min(sample_size, len(non_hebrew)))

    pipeline = TranslationPipelineV6(mode="full")
    benchmark_records = []
    
    for c in selected:
        res = pipeline.translate_passage(
            text=c["original"],
            source_lang=c.get("language", "und"),
            content_hash=c.get("source_hash"),
            published_translation=c.get("published_hebrew_translation")
        )
        benchmark_records.append({
            "chunk_id": c["chunk_id"],
            "letter_id": c["letter_id"],
            "source_language": c.get("language"),
            "original_text": c["original"][:300],
            "translation_status": res["translation_status"],
            "hebrew_translation": res.get("hebrew_translation"),
            "model_used": res.get("model"),
            "evaluation_checklist": {
                "meaning_preserved": None,
                "names_correct": None,
                "dates_numbers_correct": None,
                "negations_preserved": None,
                "religious_terminology_accurate": None,
                "no_hallucinations": None
            }
        })

    report_path = Path("reports/translation_pilot_benchmark.json")
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "benchmark_size": len(benchmark_records),
            "records": benchmark_records
        }, f, indent=2, ensure_ascii=False)
        
    log.info("Translation pilot benchmark written to %s (%d records)", report_path, len(benchmark_records))


if __name__ == "__main__":
    build_translation_pilot_benchmark()
