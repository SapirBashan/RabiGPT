#!/usr/bin/env python3
"""Phase 6: Advanced paragraph and density-based language identification for RebbeGPT V6."""

import logging
import re
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("language_v6")

# Distinctive grammatical Yiddish function words
YIDDISH_FUNCTION_WORDS = set(
    "איז וואס וואָס נישט ניט אויף זאל זאלן און דעם דער וואנעט ווייל אבער אזוי "
    "האט האטם האבן האבען קען קענען מוז דארף מענטשן אנדערע העלפן לערנען געדולד "
    "גוטן ווילן מיר איר זיי עפעס נאר פאר פון וועגן וועלכע ווי ווען צו נאך".split()
)

# Common Hebrew function words and religious/chassidic discourse markers
HEBREW_FUNCTION_WORDS = set(
    "של על את זה זו אלה אלו אם או כי לא כן מה מי מתי איפה כיצד איך בשביל עם יותר פחות "
    "היה יהיה היו כל הוא היא הם הנה שלום ברכה כבוד קודש תורה מצוות מכתבו בעניין מענה "
    "שיחיה שיהיה בעזרת השם יתברך עליהם לברכה תודה ובפרט ואשר כתב אודות".split()
)


def detect_language_v6(
    text: str,
    source_hint: str = "",
    detector_callable=None
) -> Tuple[str, str, bool]:
    """
    Identifies language supporting: he, yi, mixed, en, fr, ru, de, und.
    
    Returns:
        (language_code, reason, is_mixed)
    """
    if not text or not text.strip():
        return "und", "empty_text", False

    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "und", "no_alphabetical_chars", False

    total_chars = len(letters)
    heb_chars = sum(1 for c in letters if "א" <= c <= "ת" or c in "װױײ")
    heb_ratio = heb_chars / total_chars

    # 1. Non-Hebrew scripts
    if heb_ratio < 0.20:
        # Check Cyrillic (Russian)
        cyrillic_chars = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
        if cyrillic_chars / total_chars > 0.50:
            return "ru", "cyrillic_script", False

        # Latin-based languages
        latin_words = [w.lower() for w in re.findall(r"[a-zA-Z]+", text)]
        latin_word_set = set(latin_words)
        
        # English markers
        en_markers = {"the", "and", "is", "in", "to", "of", "that", "it", "with", "for", "as", "a", "this", "about", "are", "from", "by", "on", "be"}
        if len(latin_word_set & en_markers) >= 2 or source_hint in ("en", "eng"):
            return "en", "latin_english_vocabulary", False

        # French markers
        fr_markers = {"le", "la", "les", "et", "est", "dans", "pour", "avec", "sur", "une", "un", "des", "du", "de", "ce", "qui"}
        if len(latin_word_set & fr_markers) >= 2 or source_hint in ("fr", "fra"):
            return "fr", "latin_french_vocabulary", False

        # German markers
        de_markers = {"der", "die", "das", "und", "ist", "in", "zu", "den", "mit", "von", "ein", "eine", "nicht", "dem", "im"}
        if len(latin_word_set & de_markers) >= 2 or source_hint in ("de", "ger"):
            return "de", "latin_german_vocabulary", False

        if source_hint and source_hint not in ("he", "yi", "und"):
            return source_hint, "source_hint_latin", False

        return "und", "uncertain_non_hebrew", False

    # 2. Hebrew script texts (Hebrew vs Yiddish vs Mixed)
    words = [w for w in re.findall(r"[א-תװױײ]+", text)]
    if not words:
        return "und", "no_hebrew_words", False

    yi_matches = [w for w in words if w in YIDDISH_FUNCTION_WORDS]
    he_matches = [w for w in words if w in HEBREW_FUNCTION_WORDS]
    
    yi_count = len(yi_matches)
    he_count = len(he_matches)
    total_words = len(words)

    yi_ratio = yi_count / max(1, total_words)
    he_ratio = he_count / max(1, total_words)

    # Mixed check: contains significant distinct presence of both Hebrew markers and Yiddish syntax
    if (yi_count >= 2 and he_count >= 2) or (yi_count >= 3 and he_count >= 1 and he_ratio >= 0.10):
        return "mixed", f"mixed_discourse (he_markers={he_count}, yi_markers={yi_count})", True

    # Strong Yiddish check: high density of Yiddish function words
    if yi_count >= 4 or (yi_count >= 2 and he_count == 0 and yi_ratio >= 0.05):
        return "yi", f"predominant_yiddish (yi_markers={yi_count}, he_markers={he_count})", False

    # Predominant Hebrew: high Hebrew markers and low/zero Yiddish function words
    # Isolated ligature characters (like ײ in מיימון or בניינו) or single words do not override Hebrew
    if he_count >= 2 and yi_count <= 1:
        return "he", f"predominant_hebrew (he_markers={he_count}, yi_markers={yi_count})", False

    # Default to Hebrew if script is Hebrew and no Yiddish markers are found
    if yi_count == 0 and heb_ratio > 0.85:
        return "he", "hebrew_script_zero_yiddish_markers", False

    # Moderate ambiguity
    if yi_count >= 1 and he_count == 0:
        return "yi", "isolated_yiddish_markers_no_hebrew_markers", False

    return "und", f"low_marker_density (he={he_count}, yi={yi_count})", False


if __name__ == "__main__":
    tests = [
        ("שלום וברכה, בעניין לימוד התורה והמצוות ומכתבו מיום...", "he"),
        ("איז דאס א גרויסע זאך און מען דארף האבן געדולד מיט מענטשן", "yi"),
        ("ב״ה. שלום וברכה. עס איז אבער וויכטיק צו לערנען תורה ומצוות", "mixed"),
        ("This is a letter concerning the education of children.", "en"),
        ("Lettre concernant l'enseignement et les bénédictions.", "fr")
    ]
    for text, expected in tests:
        lang, reason, is_mixed = detect_language_v6(text)
        print(f"Expected: {expected} | Detected: {lang} ({reason}) | Mixed: {is_mixed}")
