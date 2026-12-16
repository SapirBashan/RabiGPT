"""RebbeGPT V7 Source Registry & Metadata Definitions."""

from typing import Dict, Any

SOURCES: Dict[str, Dict[str, Any]] = {
    "igrot_kodesh": {
        "work_id": "rh-v460k9ex",
        "name_he": "אגרות קודש",
        "document_type": "letter",
        "description_he": "מכתבי קודש של כ\"ק אדמו\"ר מליובאוויטש",
        "existing": True,
        "data_dir": "data/full"
    },
    "toras_menachem": {
        "work_id": "rh-pcf5v0md",
        "name_he": "תורת מנחם",
        "document_type": "farbrengen",
        "description_he": "התוועדויות ומאמרים כרונולוגיים של כ\"ק אדמו\"ר מליובאוויטש",
        "existing": False,
        "data_dir": "data/toras_menachem"
    },
    "sefer_hasichos": {
        "work_id": "rh-v3rx9ftk",
        "name_he": "ספר השיחות",
        "document_type": "talk",
        "description_he": "שיחות מוגהות של כ\"ק אדמו\"ר מליובאוויטש",
        "existing": False,
        "data_dir": "data/sefer_hasichos"
    },
    "likkutei_sichos": {
        "work_id": "rh-t3aehxx4",
        "name_he": "לקוטי שיחות",
        "document_type": "talk",
        "description_he": "ביאורים ושיחות מוגהות לפי סדר פרשיות השבוע ומועדי השנה",
        "existing": False,
        "data_dir": "data/likkutei_sichos"
    },
    "sichos_kodesh": {
        "work_id": "rh-kaa293r3",
        "name_he": "שיחות קודש",
        "document_type": "talk",
        "description_he": "שיחות בלתי מוגהות כפי שנרשמו ע\"י השומעים",
        "existing": False,
        "data_dir": "data/sichos_kodesh"
    }
}

PRIORITY_NEW_SOURCES = ["toras_menachem", "sefer_hasichos", "likkutei_sichos", "sichos_kodesh"]
