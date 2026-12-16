#!/usr/bin/env python3
"""Phase 2: Hebrew query normalization and domain-specific historical vocabulary expansion."""

import logging
import re
import unicodedata
from typing import Dict, List, Optional, Set, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("query_expansion")

# Hebrew diacritics (nikkud and ta'amim) regex: \u0591 to \u05BD, \u05BF to \u05C2, \u05C4, \u05C5, \u05C7
HEBREW_DIACRITICS_RE = re.compile(r"[\u0591-\u05BD\u05BF-\u05C2\u05C4-\u05C5\u05C7]")

# Punctuation / quote normalization mappings
QUOTE_VARIANTS_RE = re.compile(r"[\u05F4\u201D\u201C\u201E\u00AB\u00BB]")  # Hebrew gershayim & curly quotes -> "
SINGLE_QUOTE_VARIANTS_RE = re.compile(r"[\u05F3\u2019\u2018\u0060]")  # Hebrew geresh & curly apostrophes -> '

# Common historical / rabbinic abbreviations in Igrot Kodesh
HISTORICAL_ABBREVIATIONS: Dict[str, str] = {
    'רמב"ם': 'רבי משה בן מימון',
    'רמב״ם': 'רבי משה בן מימון',
    'חבד': 'חסידות ליובאוויטש',
    'חב"ד': 'חסידות ליובאוויטש',
    'חב״ד': 'חסידות ליובאוויטש',
    'שליט"א': 'שיחיה לאורך ימים טובים אמן',
    'ע"י': 'על ידי',
    'ע״י': 'על ידי',
    'השי"ת': 'השם יתברך',
    'השי״ת': 'השם יתברך',
    'בעה"י': 'בעזרת השם יתברך',
    'ב"ה': 'ברוך השם',
    'ב״ה': 'ברוך השם',
    'וכיו"ב': 'וכיוצא בזה',
    'וכדו\'': 'וכדומה'
}

# Domain-specific historical vocabulary dictionary for Igrot Kodesh
# Maps modern dilemmas/concepts to authentic historical chassidic and rabbinic phrasing
HISTORICAL_VOCABULARY_EXPANSION: Dict[str, List[str]] = {
    "עבודה": [
        "פרנסה",
        "משרה",
        "מקום עבודה",
        "הסתדרות בעבודה",
        "עסק",
        "משא ומתן"
    ],
    "משכורת": [
        "שכר",
        "פרנסה",
        "הכנסה",
        "הטבה גשמית",
        "רווח"
    ],
    "תואר שני": [
        "מאסטער",
        "מוסמך",
        "לימודים גבוהים",
        "השכלה גבוהה"
    ],
    "אוניברסיטה": [
        "אוניברסיטא",
        "מוסד להשכלה גבוהה",
        "לימודים אקדמיים",
        "קולג"
    ],
    "מעבר עבודה": [
        "שינוי משרה",
        "עזיבת מקום העבודה",
        "הסתדרות במשרה",
        "הצעת עבודה"
    ],
    "החלפת עבודה": [
        "שינוי משרה",
        "עזיבת מקום העבודה",
        "הסתדרות במשרה",
        "הצעת עבודה"
    ],
    "לחץ נפשי": [
        "דאגות",
        "מנוחת הנפש",
        "בלבול המוחין",
        "שלוות הנפש"
    ],
    "דאגות": [
        "מנוחת הנפש",
        "שלוות הנפש",
        "ביטחון בהשם"
    ],
    "הבאת ילדים": [
        "הולדת ילדים",
        "פריה ורביה",
        "הקמת משפחה",
        "ילדים"
    ],
    "ילדים": [
        "הולדת ילדים",
        "חינוך ילדים",
        "בנים ובנות",
        "זרעא חייא וקיימא"
    ],
    "הקמת משפחה": [
        "בניין עדי עד",
        "הולדת ילדים",
        "נישואין",
        "בית בישראל"
    ],
    "דחיית ילודה": [
        "דחיית הקמת משפחה",
        "מניעת הריון",
        "תכנון המשפחה"
    ],
    "חוסר ביטחון עצמי": [
        "רגש נחיתות",
        "מרה שחורה",
        "שלוות הנפש",
        "ביטחון"
    ],
    "ביטחון עצמי": [
        "שלוות הנפש",
        "התחזקות",
        "ביטחון בהשם"
    ],
    "בחירת מקצוע": [
        "הסתדרות במשרה",
        "לימוד מקצוע",
        "פרנסה",
        "מקום עבודה"
    ],
    "זוגיות": [
        "שלום בית",
        "הבנה הדדית",
        "נישואין",
        "סבלנות"
    ],
    "קשיים בזוגיות": [
        "שלום בית",
        "מריבות",
        "הבנה הדדית",
        "סבלנות"
    ],
    "חיזוק האמונה": [
        "אמונה טהורה",
        "ביטחון בהשם",
        "לימוד חסידות",
        "התקשרות"
    ],
    "אמונה": [
        "ביטחון בהשם",
        "אמונה פשוטה",
        "אמונה טהורה",
        "יראת שמיים"
    ],
    "לימודים": [
        "לימוד",
        "השכלה",
        "בית ספר",
        "ישיבה"
    ],
    "כסף": [
        "ממון",
        "הכנסה",
        "פרנסה",
        "עניינים גשמיים"
    ],
    "בריאות": [
        "רפואה",
        "רפואה שלמה",
        "רופא",
        "בריאות הגוף"
    ],
    "חתונה": [
        "נישואין",
        "שידוך",
        "בניין עדי עד"
    ],
    "עצבות": [
        "מרה שחורה",
        "דאגה",
        "שברון לב",
        "שמחה"
    ]
}

# Stopwords that should not be expanded individually
HEBREW_STOPWORDS: Set[str] = {
    "האם", "כדאי", "של", "על", "את", "זה", "זו", "אלה", "אלו", "אם", "או",
    "כי", "לא", "כן", "מה", "מי", "מתי", "איפה", "כיצד", "איך", "בשביל",
    "עם", "יותר", "פחות", "היה", "יהיה", "היו", "כל", "הוא", "היא", "הם"
}


def normalize_text(
    text: str,
    strip_nikkud: bool = True,
    normalize_quotes: bool = True,
    form: str = "NFKC"
) -> str:
    """Normalize Hebrew Unicode text, strip vowels, and standardize quote marks."""
    if not text:
        return ""
    # Unicode decomposition/composition
    text = unicodedata.normalize(form, text)
    
    # Strip Hebrew vowels (nikkud) and cantillation marks
    if strip_nikkud:
        text = HEBREW_DIACRITICS_RE.sub("", text)
        
    # Standardize gershayim and quotes
    if normalize_quotes:
        text = QUOTE_VARIANTS_RE.sub('"', text)
        text = SINGLE_QUOTE_VARIANTS_RE.sub("'", text)
        
    # Collapse multiple whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_meaningful_terms(text: str) -> List[str]:
    """Tokenize and extract content words excluding stop words and single characters."""
    tokens = re.findall(r"[^\W_]+", text)
    return [t for t in tokens if len(t) > 1 and t not in HEBREW_STOPWORDS]


def strip_hebrew_prefixes(word: str) -> List[str]:
    """Generate candidate root lemmas by stripping common Hebrew proclitic prefixes (בכלמ'ש וה)."""
    candidates = [word]
    for p in ("ו", "ה", "ב", "ל", "מ", "כ", "ש"):
        if word.startswith(p) and len(word) > len(p) + 2:
            candidates.append(word[len(p):])
    for p in ("וה", "ול", "וב", "ומ", "וכ", "וש", "מה", "בה", "לה", "כש"):
        if word.startswith(p) and len(word) > len(p) + 2:
            candidates.append(word[len(p):])
    return candidates


def expand_query(
    query: str,
    enabled: bool = True,
    max_expansions_per_term: int = 3,
    max_total_variants: int = 4
) -> Dict:
    """Process, normalize, and optionally expand a Hebrew query with historical domain terms."""
    normalized_q = normalize_text(query)
    
    if not enabled:
        return {
            "original_query": query,
            "normalized_query": normalized_q,
            "expansion_terms": [],
            "reasons": {},
            "search_variants": [normalized_q],
            "enabled": False
        }
        
    expansion_terms = []
    reasons = {}
    
    # Check multi-word phrase matches first (e.g. "תואר שני", "מעבר עבודה")
    for phrase, expansions in HISTORICAL_VOCABULARY_EXPANSION.items():
        if " " in phrase and phrase in normalized_q:
            chosen = expansions[:max_expansions_per_term]
            for term in chosen:
                if term not in expansion_terms and term not in normalized_q:
                    expansion_terms.append(term)
                    reasons[term] = f"Matched historical phrase '{phrase}'"
                    
    # Check single-word matches with prefix awareness
    terms = extract_meaningful_terms(normalized_q)
    for term in terms:
        for candidate in strip_hebrew_prefixes(term):
            if candidate in HISTORICAL_VOCABULARY_EXPANSION:
                chosen = HISTORICAL_VOCABULARY_EXPANSION[candidate][:max_expansions_per_term]
                for exp in chosen:
                    if exp not in expansion_terms and exp not in normalized_q:
                        expansion_terms.append(exp)
                        reasons[exp] = f"Matched domain term '{candidate}'"
                break

    # Construct search variants
    # Variant 1: Pure normalized query
    search_variants = [normalized_q]
    
    # Variant 2: Query enriched with top expansion terms (softly appended)
    if expansion_terms:
        enriched = f"{normalized_q} {' '.join(expansion_terms[:max_total_variants])}"
        search_variants.append(enriched)
        
    result = {
        "original_query": query,
        "normalized_query": normalized_q,
        "expansion_terms": expansion_terms,
        "reasons": reasons,
        "search_variants": search_variants,
        "enabled": True
    }
    
    log.info("Query Processing:")
    log.info("  Original:   %s", query)
    log.info("  Normalized: %s", normalized_q)
    if expansion_terms:
        log.info("  Expansions: %s", ", ".join(f"{t} ({reasons[t]})" for t in expansion_terms))
        log.info("  Variants:   %s", search_variants)
    else:
        log.info("  Expansions: None (original terms preserved)")
        
    return result


if __name__ == "__main__":
    # Smoke test examples
    examples = [
        "הַאִם כְּדַאי לִלְמוֹד לְתוֹאַר שֵׁנִי?",
        "האם כדאי לעזוב עבודה יציבה בשביל עבודה עם יותר כסף?",
        'איגרת על חכמת התכונה אצל הרמב"ם',
        "מה יהיה מזג האוויר בתל אביב מחר?"
    ]
    print("=" * 60)
    print("DEMO: QUERY EXPANSION & NORMALIZATION")
    print("=" * 60)
    for eg in examples:
        res = expand_query(eg)
        print()
